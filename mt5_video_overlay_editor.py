import json
import math
import os
import queue
import sys
import subprocess
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import asdict
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from audit import ExportAudit
from pricing import KeyframeIndex
from scan_job import run_scan, scan_batches
from tag_reader import read_marker, marker_center, green_line_y
from settings import *
from models import *
from vision import *
from export import *
from overlay import *
from playback import PlaybackMixin
from trajectory import zero_phase_smooth


def _tcl_init_version(tcl_dir):
    init_path = os.path.join(tcl_dir, "init.tcl") if tcl_dir else ""
    if not os.path.exists(init_path):
        return None
    try:
        with open(init_path, "r", encoding="utf-8", errors="ignore") as file:
            init_text = file.read()
    except Exception:
        return None
    marker = "package require -exact Tcl "
    index = init_text.find(marker)
    if index < 0:
        return None
    tail = init_text[index + len(marker):].strip()
    return tail.split()[0] if tail else None


def _valid_tcl_tk_dirs(tcl_dir, tk_dir, expected_version=None):
    if not (
        tcl_dir
        and tk_dir
        and os.path.exists(os.path.join(tcl_dir, "init.tcl"))
        and os.path.exists(os.path.join(tk_dir, "tk.tcl"))
        and os.path.exists(os.path.join(tk_dir, "button.tcl"))
        and os.path.exists(os.path.join(tk_dir, "ttk", "button.tcl"))
    ):
        return False
    candidate_version = _tcl_init_version(tcl_dir)
    if not candidate_version:
        return False
    if expected_version and candidate_version != expected_version:
        return False
    return True


def _usable_tcl_tk_runtime_dirs(tcl_dir, tk_dir, expected_version=None):
    if not _valid_tcl_tk_dirs(tcl_dir, tk_dir, expected_version):
        return False
    # Python/Tk can pass a shallow init.tcl/tk.tcl check but still fail later
    # while sourcing auto.tcl or ttk/cursors.tcl.  Use the stricter runtime
    # check only when selecting the actual environment, keeping the historical
    # validation helper semantics for tests and callers.
    return (
        os.path.exists(os.path.join(tcl_dir, "auto.tcl"))
        and os.path.exists(os.path.join(tk_dir, "ttk", "cursors.tcl"))
    )


def _normalize_tcl_path(path):
    return os.path.abspath(path).replace("\\", "/")


def ensure_tcl_tk_environment():
    candidates = []
    base_tcl_dir = os.path.join(sys.base_prefix, "tcl", "tcl8.6")
    base_tk_dir = os.path.join(sys.base_prefix, "tcl", "tk8.6")
    expected_version = _tcl_init_version(base_tcl_dir)
    bundled_dir = getattr(sys, "_MEIPASS", None)
    if not getattr(sys, "frozen", False) and not bundled_dir and _usable_tcl_tk_runtime_dirs(base_tcl_dir, base_tk_dir, expected_version):
        os.environ.pop("TCL_LIBRARY", None)
        os.environ.pop("TK_LIBRARY", None)
        return _normalize_tcl_path(base_tcl_dir), _normalize_tcl_path(base_tk_dir)
    if bundled_dir:
        candidates.append((os.path.join(bundled_dir, "_tcl_data"), os.path.join(bundled_dir, "_tk_data")))
    executable_dir = os.path.dirname(sys.executable)
    if executable_dir:
        candidates.append((os.path.join(executable_dir, "_internal", "_tcl_data"), os.path.join(executable_dir, "_internal", "_tk_data")))
        candidates.append((os.path.join(executable_dir, "_tcl_data"), os.path.join(executable_dir, "_tk_data")))
    candidates.append((base_tcl_dir, base_tk_dir))
    for tcl_dir, tk_dir in candidates:
        if _usable_tcl_tk_runtime_dirs(tcl_dir, tk_dir, expected_version):
            tcl_dir = _normalize_tcl_path(tcl_dir)
            tk_dir = _normalize_tcl_path(tk_dir)
            os.environ["TCL_LIBRARY"] = tcl_dir
            os.environ["TK_LIBRARY"] = tk_dir
            return tcl_dir, tk_dir
    return None, None

class VideoOverlayEditor(PlaybackMixin, tk.Tk):
    def __init__(self):
        ensure_tcl_tk_environment()
        load_private_mt5_fonts()   # register fonts BEFORE Tk window so tkfont can find them
        try:
            super().__init__()
        except tk.TclError as error:
            text = str(error)
            if "tcl_findLibrary" not in text and "Can't find a usable" not in text:
                raise
            os.environ.pop("TCL_LIBRARY", None)
            os.environ.pop("TK_LIBRARY", None)
            time.sleep(0.05)
            super().__init__()
        self.title(APP_TITLE)
        self.geometry("1440x900")
        self.minsize(1200, 760)
        self.configure(bg=DEFAULT_BG)
        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self._configure_style()

        self.video_path = ""
        self.capture = None
        self.frame_count = 0
        self.fps = 30.0
        self.duration_sec = 0.0
        self.current_frame_index = 0
        self.current_frame_bgr = None
        self.current_frame_tk = None
        self.display_rect = (0, 0, 1, 1)
        self.chart_bounds_norm = (CHART_LEFT_NORM, CHART_TOP_NORM, CHART_RIGHT_NORM, CHART_BOTTOM_NORM)
        self.video_width = 0
        self.video_height = 0
        self.playing = False
        self.after_job = None
        self.audio_process = None
        self.playback_started_at = None
        self.playback_start_frame = 0
        self._slider_seek_after_job = None
        self._pending_slider_frame = None
        self.export_cancel_requested = False
        self.is_exporting = False
        self.scan_cancel_requested = False
        self.is_scanning_quotes = False
        self._close_after_current_task = False
        self._last_market_sync_frame = None
        self._last_axis_sync_frame = None
        self._last_visual_sync_frame = None
        self._last_light_market_sync_frame = None
        self._last_axis_left_for_line = None
        self._last_axis_left_frame_width = None
        self._last_order_price_tag_axis_left = None
        self._last_order_price_tag_frame_width = None
        self._pending_order_price_tag_axis_left = None
        self._pending_order_price_tag_axis_count = 0
        self._last_order_price_tag_boxes = []
        self.export_video_encoder = None
        self._last_axis_fit = None
        self._export_locked_axis_fit = None
        self._last_stable_current_price = None
        self._last_stable_bid = None
        self._last_stable_ask = None
        self.export_ocr_provider = ""
        self.reset_smart_market_ocr()
        self._frame_vision_cache = {}
        self._vision_warmup_token = 0
        self._vision_warmup_queue = queue.Queue()
        self._vision_warmup_after_job = None

        self.items = []
        self.selected_id = None
        self.dragging_id = None
        self.next_item_id = 1
        self._syncing_form = False
        self._updating_slider = False
        self._drag_calc_check_counter = 0
        self.show_advanced_var = tk.BooleanVar(value=False)
        self.show_bottom_pnl_badge_var = tk.BooleanVar(value=BOTTOM_PNL_BADGE_DEFAULT_ENABLED)
        self.show_order_price_tag_var = tk.BooleanVar(value=ORDER_PRICE_TAG_DEFAULT_ENABLED)

        self.side_var = tk.StringVar(value="BUY")
        self.order_kind_var = tk.StringVar(value="现价成交")
        self.symbol_var = tk.StringVar(value="XAUUSD")
        self._last_symbol_key = canonical_symbol(self.symbol_var.get())
        self.lot_var = tk.StringVar(value="0.06")
        self.calc_mode_var = tk.StringVar(value="合约量")
        self.contract_size_var = tk.StringVar(value="100")
        self.tick_size_var = tk.StringVar(value="0.01")
        self.tick_value_var = tk.StringVar(value="1")
        self.chart_price_top_var = tk.StringVar(value="4101.85")
        self.chart_price_bottom_var = tk.StringVar(value="3954.60")
        self.order_price_var = tk.StringVar(value="")
        self.current_price_start_var = tk.StringVar(value="")
        self.current_price_end_var = tk.StringVar(value="")
        self.bid_price_start_var = tk.StringVar(value="")
        self.bid_price_end_var = tk.StringVar(value="")
        self.ask_price_start_var = tk.StringVar(value="")
        self.ask_price_end_var = tk.StringVar(value="")
        self.price_keyframes = []
        self.next_price_keyframe_id = 1
        self.price_keyframes_var = tk.StringVar(value="价格关键帧：0")
        self.auto_summary_var = tk.StringVar(value="当前还未自动识别。导入视频后点击“自动识别当前画面”。")
        self.scan_interval_var = tk.StringVar(value="0.5")
        self.preview_mode_var = tk.StringVar(value="低延迟同步")
        self.visual_style_var = tk.StringVar(value="MT5 原版")
        self.calc_check_var = tk.StringVar()
        self.export_font_cache = {}
        self.amount_var = tk.StringVar(value="-152.10")
        self.end_amount_var = tk.StringVar(value="-18.18")
        self.line_start_time_var = tk.StringVar(value="0")
        self.line_end_time_var = tk.StringVar(value="")
        self.reference_profit_var = tk.StringVar(value="")
        self.currency_var = tk.StringVar(value="USD")
        self.status_var = tk.StringVar(value="先导入视频，然后双击画面放置虚线。")
        self.symbol_note_var = tk.StringVar(value=SYMBOL_PRESETS["XAUUSD"]["note"])
        self.recognition_summary_var = tk.StringVar(value="识别结果：等待导入视频。")
        self.video_info_var = tk.StringVar(value="未导入视频")
        self.frame_var = tk.StringVar(value="00:00:00 / 00:00:00")
        self.export_start_var = tk.StringVar(value="00:00:00")
        self.export_end_var = tk.StringVar(value="")

        self._build_ui()
        self._bind_events()
        self.refresh_calc_check()
        self.redraw()

    def _configure_style(self):
        self.style.configure(".", background=DEFAULT_BG, foreground=DEFAULT_TEXT, font=("Segoe UI", 10))
        self.style.configure("TFrame", background=DEFAULT_BG)
        self.style.configure("Panel.TFrame", background=DEFAULT_PANEL)
        self.style.configure("TLabel", background=DEFAULT_BG, foreground=DEFAULT_TEXT)
        self.style.configure("Panel.TLabel", background=DEFAULT_PANEL, foreground=DEFAULT_TEXT)
        self.style.configure("TButton", padding=(10, 6))
        self.style.map("TButton", background=[("active", "#243041")])
        self.style.configure("TEntry", fieldbackground="#0f1722", foreground=DEFAULT_TEXT, insertcolor=DEFAULT_TEXT)
        self.style.configure("TCombobox", fieldbackground="#0f1722", foreground=DEFAULT_TEXT, arrowcolor=DEFAULT_TEXT)
        self.style.configure("TRadiobutton", background=DEFAULT_PANEL, foreground=DEFAULT_TEXT)
        self.style.configure("TLabelframe", background=DEFAULT_PANEL, foreground=DEFAULT_TEXT)
        self.style.configure("TLabelframe.Label", background=DEFAULT_PANEL, foreground=DEFAULT_TEXT)
        self.style.configure("LineList.Treeview", background="#0f1722", fieldbackground="#0f1722", foreground=DEFAULT_TEXT)
        self.style.map("LineList.Treeview", background=[("selected", "#243041")], foreground=[("selected", "#ffffff")])

    def _build_ui(self):
        top = ttk.Frame(self, style="Panel.TFrame", padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="导入视频", command=self.load_video).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="自动识别当前画面", command=self.auto_detect_current_frame).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="自动区间开平仓", command=self.auto_add_extreme_trade).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="播放 / 暂停", command=self.toggle_play).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="停止", command=lambda: self.stop_playback(reset=True)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(top, text="预览", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(
            top,
            textvariable=self.preview_mode_var,
            values=("低延迟同步", "平滑画面"),
            state="readonly",
            width=10,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(top, text="样式", style="Panel.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        style_combo = ttk.Combobox(
            top,
            textvariable=self.visual_style_var,
            values=tuple(VISUAL_STYLE_PRESETS.keys()),
            state="readonly",
            width=9,
        )
        style_combo.pack(side=tk.LEFT, padx=(0, 8))
        style_combo.bind("<<ComboboxSelected>>", lambda _e: self.redraw())
        ttk.Button(top, text="保存布局", command=self.save_layout).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="读取布局", command=self.load_layout).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="导出 MP4", command=self.export_video).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="取消导出", command=self.cancel_export).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="取消扫描", command=self.cancel_quote_scan).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Button(top, text="添加 BUY", command=lambda: self.add_item("BUY")).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="添加 SELL", command=lambda: self.add_item("SELL")).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="添加 BUY 限价", command=lambda: self.add_pending_item(ORDER_KIND_BUY_LIMIT)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="添加 SELL 限价", command=lambda: self.add_pending_item(ORDER_KIND_SELL_LIMIT)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="删除选中", command=self.delete_selected).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="同步当前参数到全部", command=self.sync_market_to_all).pack(side=tk.LEFT, padx=(0, 8))

        self.main = ttk.Frame(self, style="TFrame")
        self.main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(self.main, bg=DEFAULT_BG, highlightthickness=0, bd=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        panel_outer = ttk.Frame(self.main, style="Panel.TFrame", width=360)
        panel_outer.pack(side=tk.RIGHT, fill=tk.Y)
        panel_outer.pack_propagate(False)
        panel_canvas = tk.Canvas(panel_outer, bg=DEFAULT_PANEL, highlightthickness=0, bd=0)
        self.panel_canvas = panel_canvas
        panel_scroll = ttk.Scrollbar(panel_outer, orient=tk.VERTICAL, command=panel_canvas.yview)
        panel_canvas.configure(yscrollcommand=panel_scroll.set)
        panel_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        panel_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        panel = ttk.Frame(panel_canvas, style="Panel.TFrame", padding=14)
        self.panel_window = panel_canvas.create_window((0, 0), window=panel, anchor="nw")
        panel.bind(
            "<Configure>",
            lambda e: panel_canvas.configure(scrollregion=panel_canvas.bbox("all")),
        )
        panel_canvas.bind(
            "<Configure>",
            lambda e: panel_canvas.itemconfigure(self.panel_window, width=e.width),
        )
        panel_canvas.bind_all("<MouseWheel>", self._on_panel_mousewheel)

        ttk.Label(panel, text="快速识别", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(
            anchor="w", pady=(0, 10)
        )

        quick_box = ttk.Frame(panel, style="Panel.TFrame")
        quick_box.pack(fill=tk.X, pady=(0, 10))
        self._add_help_text(
            quick_box,
            "推荐流程：先导入视频，再添加 BUY/SELL 虚线，随后点“自动识别当前报价”和“一键识别开仓线”；长视频建议先扫描报价关键帧再导出。",
        )
        ttk.Label(quick_box, text="品种", style="Panel.TLabel").pack(anchor="w")
        self._add_symbol_field(quick_box)
        self._add_field(quick_box, "手数", self.lot_var)
        side_box = ttk.Frame(quick_box, style="Panel.TFrame")
        side_box.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(side_box, text="方向", style="Panel.TLabel").pack(anchor="w")
        side_row = ttk.Frame(side_box, style="Panel.TFrame")
        side_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Radiobutton(side_row, text="BUY", value="BUY", variable=self.side_var, command=self.apply_form).pack(
            side=tk.LEFT, padx=(0, 12)
        )
        ttk.Radiobutton(side_row, text="SELL", value="SELL", variable=self.side_var, command=self.apply_form).pack(
            side=tk.LEFT
        )
        order_kind_row = ttk.Frame(quick_box, style="Panel.TFrame")
        order_kind_row.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(order_kind_row, text="订单类型", style="Panel.TLabel").pack(anchor="w")
        order_kind_combo = ttk.Combobox(
            order_kind_row,
            textvariable=self.order_kind_var,
            values=("现价成交", "BUY 限价委托", "SELL 限价委托"),
            state="readonly",
            width=16,
        )
        order_kind_combo.pack(anchor="w", pady=(4, 0))
        order_kind_combo.bind("<<ComboboxSelected>>", self.on_order_kind_change)
        self._add_help_text(
            quick_box,
            "限价委托未触发时显示灰白虚线和灰色价格框；BUY LIMIT 按 Ask 到达限价触发，SELL LIMIT 按 Bid 到达限价触发，触发后自动变为正常开仓线并开始计算浮盈。",
        )
        self._add_field(quick_box, "选中线开始时间", self.line_start_time_var, help_text="当前选中的那一根虚线从第几秒开始显示；可填秒数或 HH:MM:SS。")
        self._add_field(quick_box, "选中线结束时间", self.line_end_time_var, help_text="当前选中的那一根虚线到第几秒隐藏；留空表示一直显示到视频结尾。")

        ttk.Label(quick_box, textvariable=self.auto_summary_var, style="Panel.TLabel", wraplength=300, justify=tk.LEFT).pack(
            anchor="w", pady=(0, 8)
        )
        ttk.Button(quick_box, text="自动识别当前报价", command=self.recognize_current_bid_ask).pack(anchor="w", pady=(0, 8))
        ttk.Button(quick_box, text="一键识别开仓线", command=self.auto_detect_current_frame).pack(anchor="w", pady=(0, 8))
        self._add_help_text(quick_box, "顶部“自动区间开平仓”会按当前方向扫描导出范围：BUY 最低点开仓、后续最高点平仓；SELL 最高点开仓、后续最低点平仓。自动生成线默认普通品种 1 手，BTC 3 手。")
        ttk.Checkbutton(
            quick_box,
            text="显示底部浮盈胶囊",
            variable=self.show_bottom_pnl_badge_var,
            command=self.redraw,
        ).pack(anchor="w", pady=(0, 6))
        ttk.Checkbutton(
            quick_box,
            text="显示右侧开仓价框",
            variable=self.show_order_price_tag_var,
            command=self.redraw,
        ).pack(anchor="w", pady=(0, 8))
        ttk.Checkbutton(
            quick_box,
            text="显示高级设置",
            variable=self.show_advanced_var,
            command=self.toggle_advanced_panel,
        ).pack(anchor="w", pady=(0, 8))

        self.advanced_frame = ttk.Frame(panel, style="Panel.TFrame")
        self.advanced_frame.pack(fill=tk.X, pady=(0, 0))
        if not self.show_advanced_var.get():
            self.advanced_frame.pack_forget()
        ttk.Label(self.advanced_frame, text="高级设置", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(
            anchor="w", pady=(8, 10)
        )
        self._add_calc_mode_field(self.advanced_frame)
        self._add_field(self.advanced_frame, "每手合约量", self.contract_size_var, help_text="合约量模式使用：浮盈 = 价差 x 手数 x 每手合约量。黄金常见为 100。")
        self._add_field(self.advanced_frame, "每跳价格", self.tick_size_var, help_text="跳动点值模式使用：每跳对应的价格变化，例如黄金常见 0.01。")
        self._add_field(self.advanced_frame, "每跳价值", self.tick_value_var, help_text="跳动点值模式使用：1手每跳对应金额；不确定时用 MT5参考浮盈校准。")
        self._add_field(self.advanced_frame, "图表上方价格", self.chart_price_top_var, help_text="价格轴上方参考价，自动识别失败时用于把虚线位置换算成下单价。")
        self._add_field(self.advanced_frame, "图表下方价格", self.chart_price_bottom_var, help_text="价格轴下方参考价，和上方价格一起确定图表价格范围。")
        self._add_field(self.advanced_frame, "下单价", self.order_price_var, help_text="这根虚线的开仓价；拖动虚线或自动识别后会刷新。")
        self._add_field(self.advanced_frame, "当前 Bid", self.bid_price_start_var, help_text="BUY 浮盈默认按 Bid 计算；来自右侧当前价或报价框。")
        self._add_field(self.advanced_frame, "导出末尾 Bid", self.bid_price_end_var, help_text="没有扫描关键帧时，导出会从当前 Bid 平滑过渡到这个值。")
        self._add_field(self.advanced_frame, "当前 Ask", self.ask_price_start_var, help_text="SELL 浮盈默认按 Ask 计算；不同券商点差会影响结果。")
        self._add_field(self.advanced_frame, "导出末尾 Ask", self.ask_price_end_var, help_text="没有扫描关键帧时，导出会从当前 Ask 平滑过渡到这个值。")
        scan_row = ttk.Frame(self.advanced_frame, style="Panel.TFrame")
        scan_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(scan_row, text="扫描间隔(秒)", style="Panel.TLabel").pack(side=tk.LEFT)
        ttk.Entry(scan_row, textvariable=self.scan_interval_var, width=8).pack(side=tk.LEFT, padx=(8, 8))
        ttk.Button(scan_row, text="扫描报价关键帧", command=self.scan_quote_keyframes).pack(side=tk.LEFT)
        self._add_help_text(self.advanced_frame, "长视频使用：按这个间隔读取右侧报价并生成关键帧，间隔越小越准但越慢。")
        keyframe_row = ttk.Frame(self.advanced_frame, style="Panel.TFrame")
        keyframe_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(keyframe_row, text="记录当前价格", command=self.add_price_keyframe).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(keyframe_row, text="删除最近", command=self.delete_last_price_keyframe).pack(side=tk.LEFT)
        keyframe_row2 = ttk.Frame(self.advanced_frame, style="Panel.TFrame")
        keyframe_row2.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(keyframe_row2, text="清空关键帧", command=self.clear_price_keyframes).pack(side=tk.LEFT)
        ttk.Label(self.advanced_frame, textvariable=self.price_keyframes_var, style="Panel.TLabel").pack(anchor="w", pady=(0, 8))
        self._add_help_text(self.advanced_frame, "关键帧用于让导出时的浮盈跟随视频里的实时报价变化。")
        self._add_field(self.advanced_frame, "手动开始浮盈", self.amount_var, help_text="只有无法计算下单价/现价时才作为备用显示。能自动计算时会被实时浮盈覆盖。")
        self._add_field(self.advanced_frame, "手动结束浮盈", self.end_amount_var, help_text="备用动画金额；正常视频建议优先用报价关键帧。")
        self._add_field(self.advanced_frame, "MT5参考浮盈", self.reference_profit_var, bind_form=False, help_text="填原版 MT5 这根线显示的金额，再点校准，可反推 BTC/NAS100 等品种规格。")
        ttk.Button(self.advanced_frame, text="按参考金额校准", command=self.calibrate_selected_from_reference).pack(
            anchor="w", pady=(0, 10)
        )
        self._add_field(self.advanced_frame, "币种", self.currency_var, help_text="只影响标签后缀，例如 USD；不改变计算公式。")
        ttk.Label(
            self.advanced_frame,
            textvariable=self.calc_check_var,
            style="Panel.TLabel",
            wraplength=300,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 8))
        ttk.Label(
            self.advanced_frame,
            textvariable=self.symbol_note_var,
            style="Panel.TLabel",
            wraplength=300,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(panel, text="导出范围", style="Panel.TLabel", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", pady=(8, 6)
        )
        self._add_field(panel, "导出开始", self.export_start_var, bind_form=False)
        self._add_field(panel, "导出结束", self.export_end_var, bind_form=False)
        self._add_help_text(panel, "时间可填秒数或 HH:MM:SS；导出结束留空表示一直到视频结尾。")
        self.export_start_var.trace_add("write", lambda *_: self.on_export_range_change())
        self.export_end_var.trace_add("write", lambda *_: self.on_export_range_change())

        ttk.Label(panel, text="虚线列表", style="Panel.TLabel", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", pady=(8, 6)
        )
        self.line_list = ttk.Treeview(
            panel,
            columns=("side", "symbol", "lot", "time", "amount", "y"),
            show="headings",
            height=7,
            style="LineList.Treeview",
            selectmode="browse",
        )
        self.line_list.heading("side", text="方向")
        self.line_list.heading("symbol", text="品种")
        self.line_list.heading("lot", text="手数")
        self.line_list.heading("time", text="时间")
        self.line_list.heading("amount", text="浮盈范围")
        self.line_list.heading("y", text="Y")
        self.line_list.column("side", width=54, stretch=False)
        self.line_list.column("symbol", width=72, stretch=False)
        self.line_list.column("lot", width=52, stretch=False)
        self.line_list.column("time", width=86, stretch=False)
        self.line_list.column("amount", width=116, stretch=True)
        self.line_list.column("y", width=52, stretch=False)
        self.line_list.pack(fill=tk.X, pady=(0, 6))
        self.line_list.bind("<<TreeviewSelect>>", self.on_line_list_select)

        ttk.Label(panel, text="当前视频", style="Panel.TLabel").pack(anchor="w", pady=(6, 4))
        ttk.Label(panel, textvariable=self.video_info_var, style="Panel.TLabel", wraplength=300, justify=tk.LEFT).pack(
            anchor="w"
        )
        ttk.Label(panel, textvariable=self.frame_var, style="Panel.TLabel").pack(anchor="w", pady=(4, 0))

        ttk.Label(
            panel,
            text="在视频画面中双击可放置虚线。拖动虚线可移动位置。点击虚线或列表项可编辑。",
            style="Panel.TLabel",
            wraplength=300,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(12, 8))

        self.selected_label = ttk.Label(panel, text="未选中", style="Panel.TLabel", wraplength=300, justify=tk.LEFT)
        ttk.Label(panel, text="当前选中", style="Panel.TLabel").pack(anchor="w", pady=(10, 4))
        self.selected_label.pack(anchor="w")

        ttk.Label(panel, text="状态", style="Panel.TLabel").pack(anchor="w", pady=(10, 4))
        ttk.Label(panel, textvariable=self.status_var, style="Panel.TLabel", wraplength=300, justify=tk.LEFT).pack(
            anchor="w"
        )
        ttk.Label(panel, text="本次识别结果", style="Panel.TLabel").pack(anchor="w", pady=(12, 4))
        ttk.Label(panel, textvariable=self.recognition_summary_var, style="Panel.TLabel", wraplength=300, justify=tk.LEFT).pack(
            anchor="w"
        )

        bottom = ttk.Frame(self, style="Panel.TFrame", padding=8)
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.slider = ttk.Scale(bottom, from_=0, to=1, orient=tk.HORIZONTAL, command=self.on_slider_move)
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        ttk.Label(bottom, textvariable=self.frame_var, style="Panel.TLabel").pack(side=tk.LEFT)

    def _add_help_text(self, parent, text, pady=(0, 8)):
        ttk.Label(
            parent,
            text=text,
            style="Panel.TLabel",
            wraplength=300,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=pady)

    def _add_field(self, parent, title, variable, bind_form=True, help_text=""):
        box = ttk.Frame(parent, style="Panel.TFrame")
        box.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(box, text=title, style="Panel.TLabel").pack(anchor="w")
        entry = ttk.Entry(box, textvariable=variable)
        entry.pack(fill=tk.X, pady=(4, 0))
        if help_text:
            ttk.Label(
                box,
                text=help_text,
                style="Panel.TLabel",
                wraplength=300,
                justify=tk.LEFT,
            ).pack(anchor="w", pady=(3, 0))
        if bind_form:
            variable.trace_add("write", lambda *_: self.on_form_change())
        return entry

    def _add_symbol_field(self, parent):
        box = ttk.Frame(parent, style="Panel.TFrame")
        box.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(box, text="品种", style="Panel.TLabel").pack(anchor="w")
        combo = ttk.Combobox(
            box,
            textvariable=self.symbol_var,
            values=tuple(SYMBOL_PRESETS.keys()),
        )
        combo.pack(fill=tk.X, pady=(4, 0))
        combo.bind("<<ComboboxSelected>>", self.on_symbol_change)
        self.symbol_var.trace_add("write", lambda *_: self.on_form_change())
        return combo

    def _add_calc_mode_field(self, parent):
        box = ttk.Frame(parent, style="Panel.TFrame")
        box.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(box, text="计算方式", style="Panel.TLabel").pack(anchor="w")
        combo = ttk.Combobox(
            box,
            textvariable=self.calc_mode_var,
            values=("合约量", "跳动点值"),
            state="readonly",
        )
        combo.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(
            box,
            text="合约量适合黄金等常见品种；跳动点值适合只知道每跳金额的品种。",
            style="Panel.TLabel",
            wraplength=300,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(3, 0))
        combo.bind("<<ComboboxSelected>>", lambda _e: self.apply_form())
        self.calc_mode_var.trace_add("write", lambda *_: self.on_form_change())
        return combo

    def _bind_events(self):
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<Double-Button-1>", self.on_canvas_double_click)
        self.canvas.bind("<Double-Button-3>", self.on_canvas_right_double_click)
        self.canvas.bind("<ButtonPress-1>", self.on_canvas_press)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _on_panel_mousewheel(self, event):
        if not hasattr(self, "panel_canvas"):
            return
        x = event.x_root
        y = event.y_root
        left = self.panel_canvas.winfo_rootx()
        top = self.panel_canvas.winfo_rooty()
        right = left + self.panel_canvas.winfo_width()
        bottom = top + self.panel_canvas.winfo_height()
        if left <= x <= right and top <= y <= bottom:
            self.panel_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def load_video(self):
        path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[
                ("视频文件", "*.mp4 *.mov *.mkv *.avi *.webm"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        self._open_video(path)

    def _open_video(self, path):
        self.stop_playback()
        self.stop_preview_audio()
        if self.capture is not None:
            self.capture.release()

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("视频错误", f"无法打开：\n{path}")
            return

        self.capture = cap
        self.video_path = path
        self._last_axis_left_for_line = None
        self._last_axis_left_frame_width = None
        self._reset_order_price_tag_axis_state()
        self._last_stable_current_price = None
        self._last_stable_bid = None
        self._last_stable_ask = None
        self.reset_smart_market_ocr()
        metadata = capture_metadata(cap, fallback_fps=self.fps)
        self.frame_count = metadata["frame_count"]
        self.fps = metadata["fps"]
        self.duration_sec = metadata["duration_sec"]
        self.video_width = metadata["width"]
        self.video_height = metadata["height"]
        self.current_frame_index = 0
        self._frame_vision_cache = {}
        self._last_axis_fit = None
        self._vision_warmup_token += 1
        self.export_start_var.set("00:00:00")
        self.export_end_var.set(self.format_time(self.duration_sec))
        self.video_info_var.set(
            f"{os.path.basename(path)}  |  {self.format_time(self.duration_sec)}  |  {self.frame_count} 帧  |  {self.fps:.2f} fps"
        )
        self._seek_and_read(0, run_ocr=False)
        if self.current_frame_bgr is not None:
            self.chart_bounds_norm = self._detect_chart_bounds(self.current_frame_bgr)
            self.sync_initial_market_state_from_frame()
        self._sync_slider()
        self.fit_window_to_video()
        self.redraw()
        self.status_var.set("视频已导入。已尝试同步品种、当前价和仓位价值；双击画面可放置虚线。")

    def sync_initial_market_state_from_frame(self):
        if self.current_frame_bgr is None:
            return False
        detected_symbol = self.apply_detected_symbol_from_frame(self.current_frame_bgr)
        current_price = recognize_current_market_price(self.current_frame_bgr)
        if current_price is None:
            bid, ask = recognize_effective_bid_ask_from_frame(self.current_frame_bgr)
        else:
            bid, ask = current_price, current_price
        if bid is not None and ask is not None:
            self.apply_current_market_prices(bid, ask)
            if self.items:
                self.recalculate_manual_lines_from_current_frame(sync_axis=True)
        self.refresh_calc_check()
        return bool(detected_symbol or bid is not None or ask is not None)

    def fit_window_to_video(self):
        if self.video_width <= 0 or self.video_height <= 0:
            return

        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        panel_w = 360
        chrome_w = 36
        chrome_h = 120
        max_video_w = max(360, screen_w - panel_w - chrome_w - 80)
        max_video_h = max(360, screen_h - chrome_h - 80)
        scale = min(max_video_w / self.video_width, max_video_h / self.video_height, 1.0)
        video_w = max(360, int(self.video_width * scale))
        video_h = max(360, int(self.video_height * scale))
        win_w = min(screen_w - 40, video_w + panel_w + chrome_w)
        win_h = min(screen_h - 40, video_h + chrome_h)
        x = max(0, (screen_w - win_w) // 2)
        y = max(0, (screen_h - win_h) // 2)
        self.geometry(f"{win_w}x{win_h}+{x}+{y}")

    def on_slider_move(self, value):
        if self._updating_slider or self.capture is None:
            return
        seconds = parse_float(value)
        if seconds is None:
            return
        fps = max(1.0, parse_float(self.fps, 1.0) or 1.0)
        frame_idx = int(round(seconds * fps))
        if frame_idx == self.current_frame_index:
            return
        self.stop_playback()
        self.stop_preview_audio()
        self._pending_slider_frame = frame_idx
        self.frame_var.set(f"{self.format_time(frame_idx / fps)} / {self.format_time(self.duration_sec)}")
        if self._slider_seek_after_job is not None:
            try:
                self.after_cancel(self._slider_seek_after_job)
            except Exception:
                pass
        self._slider_seek_after_job = self.after(18, self._perform_pending_slider_seek)

    def _perform_pending_slider_seek(self):
        self._slider_seek_after_job = None
        frame_idx = self._pending_slider_frame
        self._pending_slider_frame = None
        if frame_idx is None:
            return
        self._seek_and_read(frame_idx, run_ocr=False)
        self.refresh_calc_check()
        self.redraw()

    def _seek_and_read(self, frame_idx, run_ocr=False):
        if self.capture is None:
            return False
        self._last_axis_fit = None
        self._last_light_market_sync_frame = None
        self._last_axis_left_for_line = None
        self._last_axis_left_frame_width = None
        self._reset_order_price_tag_axis_state()
        self._last_stable_current_price = None
        self._last_stable_bid = None
        self._last_stable_ask = None
        self.reset_smart_market_ocr()
        frame_idx = max(0, min(frame_idx, max(0, self.frame_count - 1)))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.capture.read()
        if not ok or frame is None:
            return False
        self.current_frame_index = frame_idx
        self.current_frame_bgr = frame
        self.frame_var.set(f"{self.format_time(self.current_time_sec())} / {self.format_time(self.duration_sec)}")
        if run_ocr:
            self.sync_market_from_current_frame_realtime(force=True, sync_axis=True)
        self.refresh_selected_label()
        self.refresh_line_list()
        self.refresh_calc_check()
        if run_ocr and not self.items:
            self.start_current_frame_warmup()
        return True

    def _sync_slider(self):
        self._updating_slider = True
        try:
            if self.duration_sec > 0:
                self.slider.configure(to=self.duration_sec)
                self.slider.set(self.current_time_sec())
            else:
                self.slider.configure(to=1)
                self.slider.set(0)
        finally:
            self._updating_slider = False

    def current_time_sec(self):
        frame_index = safe_nonnegative_int(self.current_frame_index)
        fps = max(1.0, parse_float(self.fps, 1.0) or 1.0)
        return frame_index / fps

    def current_progress(self):
        duration = parse_positive_float(self.duration_sec)
        if duration is None:
            return 0.0
        return max(0.0, min(1.0, self.current_time_sec() / duration))

    def export_time_range(self, duration_sec=None):
        raw_duration = self.duration_sec if duration_sec is None else duration_sec
        duration = max(0.0, parse_float(raw_duration, 0.0) or 0.0)
        start_sec = min(self.parse_time(self.export_start_var.get(), 0.0), duration)
        end_default = duration if duration > 0 else 0.0
        end_sec = min(self.parse_time(self.export_end_var.get(), end_default), duration)
        return start_sec, end_sec

    def current_export_progress(self):
        duration = parse_positive_float(self.duration_sec)
        if duration is None:
            return self.current_progress()
        start_sec, end_sec = self.export_time_range(duration)
        if end_sec <= start_sec:
            return self.current_progress()
        return max(0.0, min(1.0, (self.current_time_sec() - start_sec) / (end_sec - start_sec)))

    def display_progress_for_item(self, item):
        return label_progress(item, self.current_progress(), self.current_export_progress())

    def format_time(self, seconds):
        seconds = max(0, int(round(parse_float(seconds, 0.0) or 0.0)))
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def parse_time(self, text, default=0.0):
        return parse_time_value(text, default)

    def refresh_line_list(self):
        if not hasattr(self, "line_list"):
            return
        current_selection = str(self.selected_id) if self.selected_id is not None else ""
        for iid in self.line_list.get_children():
            self.line_list.delete(iid)
        for item in self.items:
            open_price = item.order_price()
            amount_label = item.label(self.display_progress_for_item(item))
            if open_price is not None:
                amount_label = f"{open_price:.2f} | {amount_label}"
            start_text = str(getattr(item, "line_start_time", "") or "0").strip() or "0"
            end_text = str(getattr(item, "line_end_time", "") or "").strip() or "结尾"
            self.line_list.insert(
                "",
                "end",
                iid=str(item.item_id),
                values=(item.side, item.symbol, item.lot, f"{start_text}-{end_text}", amount_label, f"{item.y_norm:.3f}"),
            )
        if current_selection and current_selection in self.line_list.get_children():
            self.line_list.selection_set(current_selection)
            self.line_list.focus(current_selection)

    def item_profit_preview(self, item):
        return f"{item.side} {display_price_text(item.order_price())} → {item.current_amount_text(0)}"

    def _form_probe_item(self):
        return OverlayItem(
            item_id=0,
            side=safe_side(self.side_var.get()),
            symbol=canonical_symbol(self.symbol_var.get()),
            lot=self.lot_var.get().strip() or "0.01",
            calc_mode=self.calc_mode_var.get().strip() or "合约量",
            contract_size=self.contract_size_var.get().strip() or "1",
            tick_size=self.tick_size_var.get().strip() or "1",
            tick_value=self.tick_value_var.get().strip() or "1",
            chart_price_top=self.chart_price_top_var.get().strip(),
            chart_price_bottom=self.chart_price_bottom_var.get().strip(),
            order_price_text=self.order_price_var.get().strip(),
            current_price_start=self.current_price_start_var.get().strip(),
            current_price_end=self.current_price_end_var.get().strip(),
            bid_price_start=self.bid_price_start_var.get().strip(),
            bid_price_end=self.bid_price_end_var.get().strip(),
            ask_price_start=self.ask_price_start_var.get().strip(),
            ask_price_end=self.ask_price_end_var.get().strip(),
            line_start_time=self.line_start_time_var.get().strip(),
            line_end_time=self.line_end_time_var.get().strip(),
            price_keyframes=list(self.price_keyframes),
            amount=self.amount_var.get().strip() or "0.00",
            end_amount=self.end_amount_var.get().strip() or self.amount_var.get().strip() or "0.00",
            currency=self.currency_var.get().strip() or "USD",
            y_norm=0.5,
            order_kind=safe_order_kind(self.order_kind_var.get()),
        )

    def calc_check_text(self, item=None, progress=0.0):
        selected = item is not None
        item = item or self._form_probe_item()
        examples = []
        current_lot_value = item.value_per_price_move()
        current_position_value = item.position_notional_value(progress=progress)
        symbol_key = canonical_symbol(item.symbol)
        for lot in ("0.01", "0.05", "1"):
            value = item.value_per_price_move(lot)
            if value is not None:
                examples.append(f"{lot}手={format_money(value)} {item.currency}")
        if not examples:
            examples.append("请检查合约量或跳动点值参数")
        current_lot_text = (
            f"当前{item.lot}手={format_money(current_lot_value)} {item.currency}"
            if current_lot_value is not None
            else f"当前{item.lot}手=待计算"
        )
        breakdown = item.profit_breakdown(progress)
        price_source = "Ask" if safe_side(item.side) == "SELL" else "Bid"
        if item.calc_mode == "跳动点值":
            formula = "公式：价差 / 每跳价格 * 每跳价值 * 手数"
        else:
            formula = "公式：价差 * 手数 * 每手合约量"
        lines = [
            f"金额校验：{item.symbol}  价格移动1.00时，{current_lot_text}；{'；'.join(examples)}",
            formula,
        ]
        if current_position_value is not None:
            lines.append(f"当前名义仓位价值：{format_money(current_position_value)} {item.currency}（价格 x 手数 x 每手合约量，不是保证金）。")
        if symbol_key in ("SP500", "SP500_X100"):
            if symbol_key == "SP500":
                lines.append("当前 SP500 已默认使用 x100 规格：1手=100 contracts，价格动1.00约等于100 USD。")
            else:
                lines.append("当前使用 Exness US500_x100/SP500_X100：1手=100 contracts，价格动1.00约等于100 USD。")
        if not selected:
            lines.append("选中一根虚线后，会显示它的下单价、现价、价差和浮盈。")
            return "\n".join(lines)
        lines.append(f"当前{item.side}按 {price_source} 计算，手数 {item.lot}。")
        if breakdown and breakdown["profit"] is not None:
            lines.append(
                f"下单 {breakdown['open_price']:.2f}，现价{breakdown['price_source']} {breakdown['current_price']:.2f}，"
                f"计价差 {breakdown['profit_diff']:+.2f}，浮盈 {format_money(breakdown['profit'])} {item.currency}。"
            )
            if breakdown.get("open_notional") is not None and breakdown.get("current_notional") is not None:
                lines.append(
                    f"开仓价值 {format_money(breakdown['open_notional'])} {item.currency}，"
                    f"当前仓位价值 {format_money(breakdown['current_notional'])} {item.currency}。"
                )
        else:
            missing = []
            if item.order_price() is None:
                missing.append("下单价")
            if item.current_price_value(progress) is None:
                missing.append(price_source)
            if item.calc_mode == "跳动点值":
                if parse_positive_float(item.tick_size) is None or parse_positive_float(item.tick_value) is None:
                    missing.append("跳动点值参数")
            elif parse_positive_float(item.contract_size) is None:
                missing.append("每手合约量")
            if parse_positive_float(item.lot) is None:
                missing.append("手数")
            reason = "、".join(missing) if missing else "参数"
            lines.append(f"缺少{reason}，当前显示待计算；补齐后浮盈会按真实价差联动。")
        return "\n".join(lines)

    def refresh_calc_check(self):
        if not hasattr(self, "calc_check_var"):
            return
        item = self._get_item(self.selected_id)
        progress = self.display_progress_for_item(item) if item is not None else self.current_progress()
        self.calc_check_var.set(self.calc_check_text(item, progress))
        self.refresh_recognition_summary(item, progress)

    def refresh_recognition_summary(self, item=None, progress=0.0):
        if not hasattr(self, "recognition_summary_var"):
            return
        item = item or self._get_item(self.selected_id)
        if item is None:
            item = self._form_probe_item()
        breakdown = item.profit_breakdown(progress) if item is not None else None
        price_per_point = item.value_per_price_move() if item is not None else None
        notional = item.position_notional_value(progress=progress) if item is not None else None
        current_price = breakdown.get("current_price") if breakdown else item.current_price_value(progress)
        lines = [
            f"品种：{item.symbol}",
            f"手数：{item.lot}",
            f"开仓价：{display_price_text(item.order_price()) or '待识别'}",
            f"当前价：{display_price_text(current_price) or '待识别'}",
            f"合约量：{item.contract_size or '待识别'}",
            f"价格动1点金额：{format_money(price_per_point)} {item.currency}" if price_per_point is not None else "价格动1点金额：待计算",
            f"当前浮盈：{item.amount_with_currency_text(progress)}",
            f"当前仓位价值：{format_money(notional)} {item.currency}" if notional is not None else "当前仓位价值：待计算",
        ]
        self.recognition_summary_var.set("\n".join(lines))

    def on_line_list_select(self, _event=None):
        if self._syncing_form:
            return
        selected = self.line_list.selection()
        if not selected:
            return
        try:
            item_id = int(selected[0])
        except ValueError:
            return
        if item_id != self.selected_id:
            self.select_item(item_id)

    def add_item(self, side):
        if self.current_frame_bgr is not None:
            self.apply_detected_symbol_from_frame(self.current_frame_bgr)
        return self._create_item(side, 0.5, use_form_order_price=False, order_kind=ORDER_KIND_MARKET)

    def add_pending_item(self, order_kind):
        order_kind = safe_order_kind(order_kind)
        side = "BUY" if order_kind == ORDER_KIND_BUY_LIMIT else "SELL"
        if self.current_frame_bgr is not None:
            self.apply_detected_symbol_from_frame(self.current_frame_bgr)
        return self._create_item(side, 0.5, use_form_order_price=False, order_kind=order_kind)

    def _create_item(self, side, y_norm, use_form_order_price=True, order_kind=ORDER_KIND_MARKET):
        order_kind = safe_order_kind(order_kind)
        if order_kind == ORDER_KIND_BUY_LIMIT:
            side = "BUY"
        elif order_kind == ORDER_KIND_SELL_LIMIT:
            side = "SELL"
        axis_fit = None
        cached = self._frame_vision_cache.get(safe_nonnegative_int(self.current_frame_index))
        if cached and cached.get("axis_fit"):
            axis_fit = cached.get("axis_fit")
        elif self.current_frame_bgr is not None:
            try:
                axis_fit = fit_price_axis_from_ocr(self.current_frame_bgr)
            except Exception:
                axis_fit = None
        item = OverlayItem(
            item_id=self.next_item_id,
            side=safe_side(side),
            symbol=canonical_symbol(self.symbol_var.get()),
            lot=self.lot_var.get().strip() or "0.01",
            calc_mode=self.calc_mode_var.get().strip() or "合约量",
            contract_size=self.contract_size_var.get().strip() or "1",
            tick_size=self.tick_size_var.get().strip() or "1",
            tick_value=self.tick_value_var.get().strip() or "1",
            chart_price_top=self.chart_price_top_var.get().strip(),
            chart_price_bottom=self.chart_price_bottom_var.get().strip(),
            order_price_text=self.order_price_var.get().strip() if use_form_order_price else "",
            current_price_start=self.current_price_start_var.get().strip(),
            current_price_end=self.current_price_end_var.get().strip(),
            bid_price_start=self.bid_price_start_var.get().strip(),
            bid_price_end=self.bid_price_end_var.get().strip(),
            ask_price_start=self.ask_price_start_var.get().strip(),
            ask_price_end=self.ask_price_end_var.get().strip(),
            line_start_time=self.line_start_time_var.get().strip() or "0",
            line_end_time=self.line_end_time_var.get().strip(),
            price_keyframes=list(self.price_keyframes),
            amount=self.amount_var.get().strip() or "0.00",
            end_amount=self.end_amount_var.get().strip() or self.amount_var.get().strip() or "0.00",
            currency=self.currency_var.get().strip() or "USD",
            y_norm=safe_y_norm(y_norm),
            order_kind=order_kind,
        )
        in_range = item.sync_y_from_order_price()
        if in_range is None:
            axis_price = self.price_from_current_frame_y_norm(item.y_norm, axis_fit) if axis_fit is not None else None
            if axis_price is not None:
                item.order_price_text = format_visible_price(axis_price)
                item._visual_order_price_preferred = True
                item._visual_order_price_internal = format_internal_price(axis_price)
                item._locked_order_price = item.order_price_text
                item._locked_order_price_internal = item._visual_order_price_internal
                item._visual_order_price_preferred = False
            elif use_form_order_price:
                item.sync_order_price_from_y()
            else:
                item.sync_order_price_from_y()
                item._visual_order_price_preferred = True
                item._visual_order_price_internal = format_internal_price(item.order_price())
                item._visual_order_price_pending = True
        self.next_item_id += 1
        self.items.append(item)
        self.select_item(item.item_id)
        if in_range is False:
            self.status_var.set("下单价超出当前图表价格轴，虚线已贴到最近边界；浮盈仍按填写的下单价计算。")
        self.refresh_line_list()
        self.redraw()
        return item

    def delete_selected(self):
        if self.selected_id is None:
            return
        self.items = [item for item in self.items if item.item_id != self.selected_id]
        self.selected_id = None
        self.selected_label.configure(text="未选中")
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()

    def select_item(self, item_id):
        item = self._get_item(item_id)
        if item is None:
            return
        self.selected_id = item_id
        self._syncing_form = True
        try:
            item.side = safe_side(item.side)
            self.side_var.set(item.side)
            self.order_kind_var.set(order_kind_display_name(getattr(item, "order_kind", ORDER_KIND_MARKET)))
            self.symbol_var.set(item.symbol)
            self._last_symbol_key = canonical_symbol(item.symbol)
            self.lot_var.set(item.lot)
            self.calc_mode_var.set(item.calc_mode)
            self.contract_size_var.set(item.contract_size)
            self.tick_size_var.set(item.tick_size)
            self.tick_value_var.set(item.tick_value)
            self.chart_price_top_var.set(item.chart_price_top)
            self.chart_price_bottom_var.set(item.chart_price_bottom)
            self.order_price_var.set(item.order_price_text)
            self.current_price_start_var.set(item.current_price_start)
            self.current_price_end_var.set(item.current_price_end)
            self.bid_price_start_var.set(item.bid_price_start)
            self.bid_price_end_var.set(item.bid_price_end)
            self.ask_price_start_var.set(item.ask_price_start)
            self.ask_price_end_var.set(item.ask_price_end)
            self.amount_var.set(item.amount)
            self.end_amount_var.set(item.end_amount)
            self.line_start_time_var.set(str(getattr(item, "line_start_time", "") or "0"))
            self.line_end_time_var.set(str(getattr(item, "line_end_time", "") or ""))
            self.currency_var.set(item.currency)
            self.sync_symbol_note()
        finally:
            self._syncing_form = False
        self.selected_label.configure(text=item.label(self.display_progress_for_item(item)))
        self.refresh_calc_check()
        self.status_var.set(f"已选中第 {item.item_id} 根虚线")
        self.refresh_line_list()
        self.redraw()

    def apply_form(self):
        if self._syncing_form:
            return
        item = self._get_item(self.selected_id)
        if item is None:
            return
        item.order_kind = safe_order_kind(self.order_kind_var.get())
        item.side = safe_side(self.side_var.get())
        if item.order_kind == ORDER_KIND_BUY_LIMIT:
            item.side = "BUY"
        elif item.order_kind == ORDER_KIND_SELL_LIMIT:
            item.side = "SELL"
        self._syncing_form = True
        try:
            self.side_var.set(item.side)
            self.order_kind_var.set(order_kind_display_name(item.order_kind))
        finally:
            self._syncing_form = False
        item.symbol = canonical_symbol(self.symbol_var.get())
        item.lot = self.lot_var.get().strip()
        item.calc_mode = self.calc_mode_var.get().strip() or "合约量"
        item.contract_size = self.contract_size_var.get().strip()
        item.tick_size = self.tick_size_var.get().strip()
        item.tick_value = self.tick_value_var.get().strip()
        item.chart_price_top = self.chart_price_top_var.get().strip()
        item.chart_price_bottom = self.chart_price_bottom_var.get().strip()
        new_order_price_text = self.order_price_var.get().strip()
        order_price_changed = new_order_price_text != str(getattr(item, "order_price_text", "") or "").strip()
        item.order_price_text = new_order_price_text
        if order_price_changed:
            item._visual_order_price_preferred = False
            for attr in (
                "_visual_order_price_internal",
                "_locked_order_price",
                "_locked_order_price_internal",
                "_visual_order_price_pending",
                "_screen_y_locked",
            ):
                if hasattr(item, attr):
                    delattr(item, attr)
        in_range = item.sync_y_from_order_price()
        item.current_price_start = self.current_price_start_var.get().strip()
        item.current_price_end = self.current_price_end_var.get().strip()
        item.bid_price_start = self.bid_price_start_var.get().strip()
        item.bid_price_end = self.bid_price_end_var.get().strip()
        item.ask_price_start = self.ask_price_start_var.get().strip()
        item.ask_price_end = self.ask_price_end_var.get().strip()
        item.amount = self.amount_var.get().strip()
        item.end_amount = self.end_amount_var.get().strip()
        item.line_start_time = self.line_start_time_var.get().strip() or "0"
        item.line_end_time = self.line_end_time_var.get().strip()
        item.currency = self.currency_var.get().strip() or "USD"
        self.selected_label.configure(text=item.label(self.display_progress_for_item(item)))
        self.refresh_calc_check()
        axis_message = self.price_axis_status_message(item)
        if axis_message:
            self.status_var.set(axis_message)
        elif in_range is False:
            self.status_var.set("下单价超出当前图表价格轴，虚线已贴到最近边界；浮盈仍按填写的下单价计算。")
        self.refresh_line_list()
        self.redraw()

    def price_axis_status_message(self, item):
        top = parse_float(item.chart_price_top)
        bottom = parse_float(item.chart_price_bottom)
        if top is None or bottom is None:
            return ""
        if top == bottom:
            return "图表上方价格和下方价格不能相同，请检查价格轴。"
        if top < bottom:
            return "提示：图表上方价格低于下方价格，请确认是否为反向价格轴。"
        return ""

    def on_form_change(self):
        if self._syncing_form:
            return
        if self.apply_symbol_preset_if_changed():
            return
        self.refresh_calc_check()
        self.apply_form()

    def on_export_range_change(self):
        if self._syncing_form:
            return
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()

    def toggle_advanced_panel(self):
        if not hasattr(self, "advanced_frame"):
            return
        if self.show_advanced_var.get():
            self.advanced_frame.pack(fill=tk.X, pady=(0, 0))
        else:
            self.advanced_frame.pack_forget()

    def apply_symbol_preset_if_changed(self, force=False):
        symbol = canonical_symbol(self.symbol_var.get())
        if not force and symbol == getattr(self, "_last_symbol_key", ""):
            return False
        preset = SYMBOL_PRESETS.get(symbol)
        self._last_symbol_key = symbol
        if not preset:
            return False
        self._syncing_form = True
        try:
            self.symbol_var.set(symbol)
            self.calc_mode_var.set(preset["calc_mode"])
            self.contract_size_var.set(preset["contract_size"])
            self.tick_size_var.set(preset["tick_size"])
            self.tick_value_var.set(preset["tick_value"])
            self.currency_var.set(preset["currency"])
            self.symbol_note_var.set(preset["note"])
        finally:
            self._syncing_form = False
        self.apply_form()
        self.refresh_calc_check()
        return True

    def on_symbol_change(self, _event=None):
        if not self.apply_symbol_preset_if_changed(force=True):
            self.apply_form()

    def sync_symbol_note(self):
        preset = symbol_preset(self.symbol_var.get())
        if preset:
            self.symbol_note_var.set(preset["note"])
        else:
            self.symbol_note_var.set("自定义品种：请按你的账户规格填写合约量或跳动点值参数。")

    def apply_detected_symbol_from_frame(self, frame):
        detected = recognize_chart_symbol(frame, chart_bounds=self.chart_bounds_norm)
        if not detected:
            return None
        symbol = canonical_symbol(detected.get("symbol"))
        if not symbol_preset(symbol):
            return None
        old_symbol = canonical_symbol(self.symbol_var.get())
        preserved_order_prices = {item.item_id: item.order_price_text for item in self.items}
        self.symbol_var.set(symbol)
        self.apply_symbol_preset_if_changed(force=True)
        for item in self.items:
            if item.item_id in preserved_order_prices:
                item.order_price_text = preserved_order_prices[item.item_id]
        preset = symbol_preset(symbol)
        if preset and self.items and symbol != old_symbol:
            for item in self.items:
                item.symbol = symbol
                item.calc_mode = preset["calc_mode"]
                item.contract_size = preset["contract_size"]
                item.tick_size = preset["tick_size"]
                item.tick_value = preset["tick_value"]
                item.currency = preset["currency"]
        selected = self._get_item(self.selected_id)
        if selected is not None:
            self._syncing_form = True
            try:
                self.order_price_var.set(selected.order_price_text)
            finally:
                self._syncing_form = False
        self.refresh_calc_check()
        self.refresh_line_list()
        self.refresh_selected_label()
        return detected

    def sync_market_to_all(self):
        if not self.items:
            self.status_var.set("当前还没有虚线。")
            return
        for item in self.items:
            item.symbol = canonical_symbol(self.symbol_var.get()) or item.symbol
            item.calc_mode = self.calc_mode_var.get().strip() or item.calc_mode
            item.contract_size = self.contract_size_var.get().strip()
            item.tick_size = self.tick_size_var.get().strip()
            item.tick_value = self.tick_value_var.get().strip()
            item.chart_price_top = self.chart_price_top_var.get().strip()
            item.chart_price_bottom = self.chart_price_bottom_var.get().strip()
            item.current_price_start = self.current_price_start_var.get().strip()
            item.current_price_end = self.current_price_end_var.get().strip()
            item.bid_price_start = self.bid_price_start_var.get().strip()
            item.bid_price_end = self.bid_price_end_var.get().strip()
            item.ask_price_start = self.ask_price_start_var.get().strip()
            item.ask_price_end = self.ask_price_end_var.get().strip()
            item.line_start_time = self.line_start_time_var.get().strip() or getattr(item, "line_start_time", "0")
            item.line_end_time = self.line_end_time_var.get().strip()
            item.price_keyframes = list(self.price_keyframes)
            item.currency = self.currency_var.get().strip() or item.currency
            if not item.order_price_text.strip():
                item.sync_order_price_from_y()
        self.status_var.set(f"已同步当前表单参数到 {len(self.items)} 根虚线，包含品种、手数、合约量、Bid/Ask、显示时间和关键帧。")
        self.refresh_selected_label()
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()

    def sync_chart_axis_from_current_frame(self):
        if self.current_frame_bgr is None:
            return None
        vision = self._cached_frame_vision(
            self.current_frame_bgr,
            safe_nonnegative_int(self.current_frame_index),
            need_axis=True,
        )
        axis_fit = vision.get("axis_fit")
        if not axis_fit:
            return None
        _left, top, _right, bottom = self._chart_frame_rect(self.current_frame_bgr)
        top_price = price_from_axis_fit(axis_fit, top)
        bottom_price = price_from_axis_fit(axis_fit, bottom)
        if top_price is None or bottom_price is None:
            return axis_fit
        self._syncing_form = True
        try:
            self.chart_price_top_var.set(f"{top_price:.2f}")
            self.chart_price_bottom_var.set(f"{bottom_price:.2f}")
        finally:
            self._syncing_form = False
        for item in self.items:
            item.chart_price_top = f"{top_price:.2f}"
            item.chart_price_bottom = f"{bottom_price:.2f}"
            anchored_y_norm = y_norm_from_axis_price(axis_fit, item.order_price_text, top, bottom)
            if anchored_y_norm is not None:
                item.y_norm = anchored_y_norm
            else:
                price = self.price_from_current_frame_y_norm(item.y_norm, axis_fit)
                if price is not None:
                    item.order_price_text = format_visible_price(price)
        selected = self._get_item(self.selected_id)
        if selected is not None:
            self._syncing_form = True
            try:
                self.chart_price_top_var.set(selected.chart_price_top)
                self.chart_price_bottom_var.set(selected.chart_price_bottom)
                self.order_price_var.set(selected.order_price_text)
            finally:
                self._syncing_form = False
            self.refresh_selected_label()
            self.refresh_line_list()
        return axis_fit

    def sync_current_price_from_current_frame(self):
        if self.current_frame_bgr is None:
            return False
        vision = self._cached_frame_vision(
            self.current_frame_bgr,
            safe_nonnegative_int(self.current_frame_index),
            need_axis=False,
        )
        bid, ask = vision.get("bid"), vision.get("ask")
        if bid is None or ask is None:
            return False
        self.apply_current_market_prices(bid, ask)
        return True

    def recalculate_manual_lines_from_current_frame(self, sync_axis=True):
        if self.current_frame_bgr is None or not self.items:
            return False
        if sync_axis is None:
            sync_axis = any(item.order_price() is None for item in self.items)
        changed = self.sync_items_from_current_frame_quiet(force=True, sync_axis=bool(sync_axis))
        selected = self._get_item(self.selected_id)
        if selected is not None:
            self._sync_selected_form_from_item_prices(selected)
        return changed

    def sync_market_from_current_frame_realtime(self, force=False, sync_axis=False):
        if self.current_frame_bgr is None:
            return False
        frame_idx = safe_nonnegative_int(self.current_frame_index)
        fps = max(1.0, parse_float(self.fps, 1.0) or 1.0)
        price_interval = max(1, int(round(fps / max(1.0, parse_float(FULL_MARKET_SYNC_FPS, 12.0) or 12.0))))
        axis_interval = 1
        should_sync_axis = sync_axis or self._last_axis_sync_frame is None or abs(frame_idx - self._last_axis_sync_frame) >= axis_interval
        should_sync_market = force or self._last_market_sync_frame is None or abs(frame_idx - self._last_market_sync_frame) >= price_interval
        if not should_sync_axis and not should_sync_market:
            return False
        changed = self.sync_items_from_current_frame_quiet(
            force=True,
            sync_axis=should_sync_axis,
            sync_market=should_sync_market,
        )
        if should_sync_axis:
            self._last_axis_sync_frame = frame_idx
        if should_sync_market:
            self._last_market_sync_frame = frame_idx
        return changed

    def sync_market_from_current_frame_lightweight(self, force=False):
        if self.current_frame_bgr is None:
            return False
        frame_idx = safe_nonnegative_int(self.current_frame_index)
        market_interval = 1
        should_sync_market = (
            force
            or self._last_light_market_sync_frame is None
            or abs(frame_idx - self._last_light_market_sync_frame) >= market_interval
        )
        if not should_sync_market:
            return False

        current_price = recognize_current_price_tag_template_only(self.current_frame_bgr)
        if current_price is None:
            current_price = recognize_current_market_price(self.current_frame_bgr)
        if current_price is None:
            bid, ask = recognize_effective_bid_ask_from_frame(self.current_frame_bgr)
        else:
            bid, ask = current_price, current_price
        bid, ask, current_price = self._stabilize_market_values(bid, ask, current_price)
        if bid is None and ask is None:
            return False

        self.apply_current_market_prices(bid, ask)
        self._last_light_market_sync_frame = frame_idx
        self._last_market_sync_frame = frame_idx
        return True

    def _stabilize_market_values(self, bid, ask, current_price=None, authoritative=False):
        if authoritative:
            return self._accept_authoritative_market_values(bid, ask, current_price)
        symbol = canonical_symbol(self.symbol_var.get())
        current_candidate = current_price
        if current_candidate is None:
            current_candidate = bid if bid is not None else ask
        current_candidate = normalize_price_to_symbol_scale(
            current_candidate,
            symbol,
            previous=self._last_stable_current_price,
        )
        bid = normalize_price_to_symbol_scale(
            bid,
            symbol,
            previous=self._last_stable_bid if self._last_stable_bid is not None else current_candidate,
        )
        ask = normalize_price_to_symbol_scale(
            ask,
            symbol,
            previous=self._last_stable_ask if self._last_stable_ask is not None else current_candidate,
        )
        stable_current = stable_market_price(self._last_stable_current_price, current_candidate)
        stable_bid = stable_market_price(self._last_stable_bid, bid)
        stable_ask = stable_market_price(self._last_stable_ask, ask)
        if bid is None and stable_current is not None:
            stable_bid = stable_current
        if ask is None and stable_current is not None:
            stable_ask = stable_current
        if stable_bid is not None:
            self._last_stable_bid = stable_bid
        if stable_ask is not None:
            self._last_stable_ask = stable_ask
        if stable_current is None:
            stable_current = stable_bid if stable_bid is not None else stable_ask
        if stable_current is not None:
            self._last_stable_current_price = stable_current
        return stable_bid, stable_ask, stable_current

    def _accept_authoritative_market_values(self, bid, ask, current_price=None):
        current_candidate = parse_float(current_price)
        bid = parse_float(bid)
        ask = parse_float(ask)
        if current_candidate is None:
            current_candidate = bid if bid is not None else ask
        if current_candidate is None:
            return bid, ask, current_candidate
        if bid is None:
            bid = current_candidate
        if ask is None:
            ask = current_candidate
        self._last_stable_current_price = current_candidate
        self._last_stable_bid = bid
        self._last_stable_ask = ask
        return bid, ask, current_candidate

    def _reject_market_digit_glitch(self, bid, ask, current_price=None):
        current_candidate = current_price
        if current_candidate is None:
            current_candidate = bid if bid is not None else ask
        symbol = canonical_symbol(self.symbol_var.get())
        axis_expected = None
        if self.current_frame_bgr is not None:
            try:
                axis_fit = fit_price_axis_from_ocr(self.current_frame_bgr)
                if axis_fit:
                    _left, top, _right, bottom = self._chart_frame_rect(self.current_frame_bgr)
                    axis_expected = price_from_axis_fit(axis_fit, (top + bottom) / 2.0)
            except Exception:
                axis_expected = None

        def guard(previous, candidate):
            previous = parse_float(previous)
            candidate = parse_float(candidate)
            if candidate is None:
                return None
            candidate = normalize_price_to_symbol_scale(candidate, symbol, previous=previous, axis_expected=axis_expected)
            if previous is None or previous <= 0:
                return candidate
            scale_candidates = [candidate]
            for multiplier in (10, 100, 1000):
                scale_candidates.append(candidate * multiplier)
            for divisor in (10, 100, 1000):
                scale_candidates.append(candidate / divisor)
            best_scaled = min(scale_candidates, key=lambda value: abs(value - previous))
            if abs(best_scaled - previous) < abs(candidate - previous):
                candidate = best_scaled
            candidate = normalize_price_to_symbol_scale(candidate, symbol, previous=previous, axis_expected=axis_expected)
            ratio = candidate / previous
            if ratio < 0.5 or ratio > 1.5:
                return previous
            return candidate

        guarded_current = guard(self._last_stable_current_price, current_candidate)
        guarded_bid = guard(self._last_stable_bid, bid)
        guarded_ask = guard(self._last_stable_ask, ask)
        if guarded_current is not None and (guarded_bid is None or abs((parse_float(guarded_bid) or guarded_current) - guarded_current) > max(8.0, abs(guarded_current) * 0.0025)):
            guarded_bid = guarded_current
        if guarded_current is not None and (guarded_ask is None or abs((parse_float(guarded_ask) or guarded_current) - guarded_current) > max(8.0, abs(guarded_current) * 0.0025)):
            guarded_ask = guarded_current
        if guarded_bid is not None:
            self._last_stable_bid = guarded_bid
        if guarded_ask is not None:
            self._last_stable_ask = guarded_ask
        if guarded_current is None:
            guarded_current = guarded_bid if guarded_bid is not None else guarded_ask
        if guarded_current is not None:
            self._last_stable_current_price = guarded_current
        return guarded_bid, guarded_ask, guarded_current

    def _guard_market_values_against_axis(self, frame, axis_fit, bid, ask, current_price=None):
        if frame is None or frame.size == 0 or not axis_fit:
            return bid, ask, current_price
        symbol = canonical_symbol(self.symbol_var.get())
        _left, chart_top, _right, chart_bottom = self._chart_frame_rect(frame)
        axis_expected = price_from_axis_fit(axis_fit, (chart_top + chart_bottom) / 2.0)

        def guard(value, previous):
            candidate = parse_float(value)
            if candidate is None:
                return None
            candidate = normalize_price_to_symbol_scale(
                candidate,
                symbol,
                previous=previous,
                axis_expected=axis_expected,
            )
            if self.price_inside_axis_view(frame, axis_fit, candidate):
                return candidate
            return None

        guarded_current = guard(current_price, self._last_stable_current_price)
        guarded_bid = guard(bid, self._last_stable_bid if self._last_stable_bid is not None else guarded_current)
        guarded_ask = guard(ask, self._last_stable_ask if self._last_stable_ask is not None else guarded_current)
        if guarded_current is None:
            guarded_current = guarded_bid if guarded_bid is not None else guarded_ask
        if guarded_bid is None and guarded_current is not None:
            guarded_bid = guarded_current
        if guarded_ask is None and guarded_current is not None:
            guarded_ask = guarded_current
        return guarded_bid, guarded_ask, guarded_current

    def market_line_tolerance(self, price=None):
        symbol = canonical_symbol(self.symbol_var.get())
        preset = SYMBOL_PRESETS.get(symbol, {})
        step = parse_positive_float(preset.get("price_step_hint"), 0.1) or 0.1
        price = abs(parse_float(price, 0.0) or 0.0)
        return max(step * 6.0, 0.35, price * 0.00008)

    def reconcile_market_with_line_hint(self, frame, axis_fit, bid, ask, current_price):
        if frame is None or frame.size == 0 or not axis_fit:
            return bid, ask, current_price
        try:
            line_price = recognize_current_price_from_line(frame, axis_fit=axis_fit)
        except Exception:
            line_price = None
        line_price = parse_float(line_price)
        if line_price is None:
            return bid, ask, current_price
        reference = parse_float(current_price)
        if reference is None:
            reference = parse_float(bid)
        if reference is None:
            reference = parse_float(ask)
        tolerance = self.market_line_tolerance(line_price)
        if reference is None or abs(reference - line_price) > tolerance:
            return line_price, line_price, line_price
        return bid, ask, current_price

    def authoritative_current_line_price(self, frame, axis_fit):
        if frame is None or frame.size == 0 or not axis_fit:
            return None
        try:
            line_price = recognize_current_price_from_line(frame, axis_fit=axis_fit)
        except Exception:
            return None
        line_price = parse_float(line_price)
        if line_price is None:
            return None
        if not self.price_inside_axis_view(frame, axis_fit, line_price):
            return None
        return line_price

    def last_reliable_market_values(self):
        current = parse_float(getattr(self, "_last_stable_current_price", None))
        bid = parse_float(getattr(self, "_last_stable_bid", None))
        ask = parse_float(getattr(self, "_last_stable_ask", None))
        if current is not None:
            if bid is None:
                bid = current
            if ask is None:
                ask = current
        elif bid is not None or ask is not None:
            current = bid if bid is not None else ask
            if bid is None:
                bid = current
            if ask is None:
                ask = current
        return bid, ask, current

    def repair_order_price_when_visual_profit_conflicts(self, item, axis_fit, chart_top, chart_bottom, live_price):
        if not axis_fit or getattr(item, "_locked_order_price", None):
            return False
        if not getattr(item, "_visual_order_price_preferred", False):
            return False
        live_price = parse_float(live_price)
        open_price = item.order_price()
        if live_price is None or open_price is None:
            return False
        diff = live_price - open_price
        if safe_side(item.side) == "SELL":
            diff = -diff
        if abs(diff) < 1e-9:
            return False
        chart_h = max(1, chart_bottom - chart_top)
        order_y = chart_top + safe_y_norm(item.y_norm) * chart_h
        current_y = y_from_axis_price(axis_fit, live_price)
        if current_y is None:
            return False
        tolerance = max(2.0, chart_h * 0.002)
        if abs(current_y - order_y) <= tolerance:
            return False
        side = safe_side(item.side)
        visual_profit_positive = current_y < order_y if side == "BUY" else current_y > order_y
        calculated_profit_positive = diff > 0
        if visual_profit_positive == calculated_profit_positive:
            return False
        visual_open_price = price_from_axis_fit(axis_fit, order_y)
        if visual_open_price is None:
            return False
        item.order_price_text = format_visible_price(visual_open_price)
        item._visual_order_price_internal = format_internal_price(visual_open_price)
        return True

    def refresh_visual_order_price_from_axis(self, item, axis_fit, chart_top, chart_bottom):
        if not axis_fit or getattr(item, "_locked_order_price", None):
            return False
        if not getattr(item, "_visual_order_price_preferred", False):
            return False
        internal_order_price = parse_float(getattr(item, "_visual_order_price_internal", None))
        visible_order_text = str(getattr(item, "order_price_text", "") or "").strip()
        if internal_order_price is not None and visible_order_text and format_visible_price(internal_order_price) != visible_order_text:
            item._visual_order_price_preferred = False
            if hasattr(item, "_visual_order_price_internal"):
                delattr(item, "_visual_order_price_internal")
            return False
        chart_h = max(1, chart_bottom - chart_top)
        order_y = chart_top + safe_y_norm(item.y_norm) * chart_h
        visual_open_price = price_from_axis_fit(axis_fit, order_y)
        if visual_open_price is None:
            return False
        visible = format_visible_price(visual_open_price)
        internal = format_internal_price(visual_open_price)
        changed = item.order_price_text != visible or getattr(item, "_visual_order_price_internal", None) != internal
        item.order_price_text = visible
        item._visual_order_price_internal = internal
        item._locked_order_price = visible
        item._locked_order_price_internal = internal
        item._visual_order_price_preferred = False
        if hasattr(item, "_visual_order_price_pending"):
            delattr(item, "_visual_order_price_pending")
        return changed

    def valid_locked_order_price(self, item):
        locked_order_price = str(getattr(item, "_locked_order_price", "") or "").strip()
        locked_order_price_internal = getattr(item, "_locked_order_price_internal", None)
        if not locked_order_price and not locked_order_price_internal:
            return None, None
        current_text = str(getattr(item, "order_price_text", "") or "").strip()
        internal_price = parse_float(locked_order_price_internal)
        internal_visible = format_visible_price(internal_price) if internal_price is not None else ""
        if current_text and current_text not in (locked_order_price, internal_visible):
            for attr in ("_locked_order_price", "_locked_order_price_internal"):
                if hasattr(item, attr):
                    delattr(item, attr)
            return None, None
        return locked_order_price, locked_order_price_internal

    def price_from_current_frame_y_norm(self, y_norm, axis_fit=None):
        if self.current_frame_bgr is None:
            return None
        if axis_fit is None:
            axis_fit = fit_price_axis_from_ocr(self.current_frame_bgr)
        if not axis_fit:
            return None
        _left, top, _right, bottom = self._chart_frame_rect(self.current_frame_bgr)
        frame_y = top + safe_y_norm(y_norm) * (bottom - top)
        return price_from_axis_fit(axis_fit, frame_y)

    def price_from_frame_y_norm(self, frame, y_norm, axis_fit=None):
        if frame is None or frame.size == 0:
            return None
        if axis_fit is None:
            axis_fit = fit_price_axis_from_ocr(frame)
        if not axis_fit:
            return None
        _left, top, _right, bottom = self._chart_frame_rect(frame)
        frame_y = top + safe_y_norm(y_norm) * (bottom - top)
        return price_from_axis_fit(axis_fit, frame_y)

    def _sync_selected_form_from_item_prices(self, item):
        if item is None:
            return
        self._syncing_form = True
        try:
            self.chart_price_top_var.set(item.chart_price_top)
            self.chart_price_bottom_var.set(item.chart_price_bottom)
            self.order_price_var.set(item.order_price_text)
            self.current_price_start_var.set(item.current_price_start)
            self.current_price_end_var.set(item.current_price_end)
            self.bid_price_start_var.set(item.bid_price_start)
            self.bid_price_end_var.set(item.bid_price_end)
            self.ask_price_start_var.set(item.ask_price_start)
            self.ask_price_end_var.set(item.ask_price_end)
        finally:
            self._syncing_form = False

    def start_current_frame_warmup(self):
        if self.current_frame_bgr is None:
            return
        self._vision_warmup_token += 1
        token = self._vision_warmup_token
        frame_key = safe_nonnegative_int(self.current_frame_index)
        frame = self.current_frame_bgr.copy()

        def worker():
            axis_fit = fit_price_axis_from_ocr(frame)
            current_price = call_current_market_price(frame, axis_fit=axis_fit)
            if current_price is not None:
                bid, ask = current_price, current_price
            else:
                bid, ask = call_effective_bid_ask(frame, current_price=current_price, axis_fit=axis_fit)
            result = {
                "axis_fit": axis_fit,
                "axis_ready": True,
                "market_ready": True,
                "current_price": current_price,
                "bid": bid,
                "ask": ask,
            }
            self._vision_warmup_queue.put((token, frame_key, result))

        threading.Thread(target=worker, daemon=True).start()
        try:
            self._vision_warmup_after_job = self.after(80, self.poll_frame_warmup_result)
        except tk.TclError:
            pass

    def poll_frame_warmup_result(self):
        applied = False
        while True:
            try:
                token, frame_key, result = self._vision_warmup_queue.get_nowait()
            except queue.Empty:
                break
            self.apply_frame_warmup_result(token, frame_key, result)
            applied = True
        if not applied:
            try:
                self._vision_warmup_after_job = self.after(80, self.poll_frame_warmup_result)
            except tk.TclError:
                pass
        else:
            self._vision_warmup_after_job = None

    def apply_frame_warmup_result(self, token, frame_key, result):
        if token != self._vision_warmup_token:
            return
        if frame_key != safe_nonnegative_int(self.current_frame_index):
            return
        cache = getattr(self, "_frame_vision_cache", None)
        if cache is None:
            cache = {}
            self._frame_vision_cache = cache
        cache[frame_key] = result
        axis_fit = result.get("axis_fit")
        if axis_fit and self.current_frame_bgr is not None:
            _left, top, _right, bottom = self._chart_frame_rect(self.current_frame_bgr)
            top_price = price_from_axis_fit(axis_fit, top)
            bottom_price = price_from_axis_fit(axis_fit, bottom)
            if top_price is not None and bottom_price is not None:
                self._syncing_form = True
                try:
                    self.chart_price_top_var.set(f"{top_price:.2f}")
                    self.chart_price_bottom_var.set(f"{bottom_price:.2f}")
                finally:
                    self._syncing_form = False
        bid, ask = result.get("bid"), result.get("ask")
        if bid is not None and ask is not None and not self.items:
            bid_text = format_visible_price(bid)
            ask_text = format_visible_price(ask)
            self._syncing_form = True
            try:
                self.current_price_start_var.set(bid_text)
                self.current_price_end_var.set(bid_text)
                self.bid_price_start_var.set(bid_text)
                self.bid_price_end_var.set(bid_text)
                self.ask_price_start_var.set(ask_text)
                self.ask_price_end_var.set(ask_text)
            finally:
                self._syncing_form = False
            self.auto_summary_var.set(f"已准备当前价：{bid_text}。添加虚线后会直接计算浮盈。")

    def reset_smart_market_ocr(self):
        self._smart_market_probe = None
        self._smart_market_last_ocr_seq = None
        self._smart_market_seq = 0

    def smart_market_probe(self, frame):
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        x1 = int(round(w * 0.58))
        x2 = min(w, int(round(w * 0.98)))
        y1 = int(round(h * 0.10))
        y2 = int(round(h * 0.88))
        if x2 <= x1 or y2 <= y1:
            return None
        roi = frame[y1:y2, x1:x2]
        small = cv2.resize(roi, (96, 160), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH)
        return gray, green

    def should_run_market_ocr(self, frame):
        if not SMART_MARKET_OCR_ENABLED:
            return True
        probe = self.smart_market_probe(frame)
        if probe is None:
            return True
        self._smart_market_seq += 1
        previous = self._smart_market_probe
        self._smart_market_probe = probe
        if previous is None or self._smart_market_last_ocr_seq is None:
            self._smart_market_last_ocr_seq = self._smart_market_seq
            return True
        frames_since_ocr = self._smart_market_seq - self._smart_market_last_ocr_seq
        if frames_since_ocr >= max(1, safe_nonnegative_int(SMART_MARKET_OCR_FORCE_INTERVAL_FRAMES, 12)):
            self._smart_market_last_ocr_seq = self._smart_market_seq
            return True
        if frames_since_ocr < max(0, safe_nonnegative_int(SMART_MARKET_OCR_MIN_INTERVAL_FRAMES, 2)):
            return False
        gray, green = probe
        prev_gray, prev_green = previous
        diff_score = float(np.mean(cv2.absdiff(gray, prev_gray)))
        green_score = float(np.count_nonzero(cv2.absdiff(green, prev_green))) / max(1, green.size)
        if diff_score >= SMART_MARKET_OCR_DIFF_THRESHOLD or green_score >= SMART_MARKET_OCR_GREEN_DIFF_THRESHOLD:
            self._smart_market_last_ocr_seq = self._smart_market_seq
            return True
        return False

    def _cached_frame_vision(self, frame, frame_key, need_axis=True, need_market=True):
        cache_key = frame_key if frame_key is not None else id(frame)
        cache = getattr(self, "_frame_vision_cache", None)
        if cache is None:
            cache = {}
            self._frame_vision_cache = cache
        cached = cache.get(cache_key)
        axis_ok = not need_axis or (cached is not None and cached.get("axis_ready") and cached.get("axis_fit"))
        market_ok = not need_market or (cached is not None and cached.get("market_ready"))
        if cached is not None and axis_ok and market_ok:
            return cached

        axis_fit = cached.get("axis_fit") if cached is not None else None
        axis_ready = bool(cached.get("axis_ready")) if cached is not None else False
        if need_axis and not axis_ok:
            axis_fit = fit_price_axis_from_ocr(frame)
            axis_ready = True
        current_price = cached.get("current_price") if cached is not None else None
        bid = cached.get("bid") if cached is not None else None
        ask = cached.get("ask") if cached is not None else None
        market_ready = bool(cached.get("market_ready")) if cached is not None else False
        if need_market and not market_ok:
            current_price = call_current_market_price(frame, axis_fit=axis_fit)
            if current_price is not None:
                bid, ask = current_price, current_price
            else:
                bid, ask = call_effective_bid_ask(frame, current_price=current_price, axis_fit=axis_fit)
            market_ready = True
        else:
            current_price = None if current_price is None else current_price

        cached = {
            "axis_fit": axis_fit,
            "axis_ready": axis_ready,
            "market_ready": market_ready,
            "current_price": current_price,
            "bid": bid,
            "ask": ask,
        }
        cache[cache_key] = cached
        if len(cache) > 8:
            for old_key in list(cache.keys())[:-8]:
                cache.pop(old_key, None)
        return cached

    def sync_items_from_frame_quiet(
        self,
        frame,
        force=False,
        frame_key=None,
        sync_axis=True,
        sync_market=True,
        stabilize_market=True,
        active_seconds=None,
        duration_sec=None,
    ):
        if frame is None or frame.size == 0 or not self.items:
            return False
        if active_seconds is not None:
            sync_items = [
                item for item in self.items
                if item.active_at_time(active_seconds, self.duration_sec if duration_sec is None else duration_sec)
            ]
            if not sync_items:
                if sync_axis and getattr(self, "is_exporting", False):
                    try:
                        axis_fit = fit_price_axis_from_ocr(frame)
                    except Exception:
                        axis_fit = None
                    if axis_fit:
                        try:
                            _left, chart_top, _right, chart_bottom = self._chart_frame_rect(frame)
                            axis_fit = self.guard_axis_fit_against_large_jump(
                                self._last_axis_fit,
                                axis_fit,
                                chart_top,
                                chart_bottom,
                            )
                            axis_fit = stabilize_axis_fit(self._last_axis_fit, axis_fit, chart_top, chart_bottom)
                        except Exception:
                            pass
                        self._last_axis_fit = axis_fit
                return False
        else:
            sync_items = list(self.items)
        if frame_key is None:
            frame_key = id(frame)
        if not force and self._last_visual_sync_frame == frame_key:
            return False

        changed = False
        dark_frame = self.frame_looks_like_dark_mt5(frame)
        market_ocr_due = bool(sync_market and (force or self.should_run_market_ocr(frame)))
        need_axis_for_cache = bool(sync_axis)
        vision = self._cached_frame_vision(
            frame,
            frame_key,
            need_axis=need_axis_for_cache,
            need_market=market_ocr_due and not dark_frame,
        )
        detected_axis_fit = vision.get("axis_fit") if sync_axis else None
        if detected_axis_fit is not None and detected_axis_fit.get("points") is not None:
            _left, confidence_chart_top, _right, confidence_chart_bottom = self._chart_frame_rect(frame)
            if (
                axis_fit_confidence(detected_axis_fit) < ORDER_LINE_AXIS_MIN_CONFIDENCE
                or not axis_fit_matches_symbol_price_range(
                    detected_axis_fit,
                    self.symbol_var.get(),
                    confidence_chart_top,
                    confidence_chart_bottom,
                )
            ):
                detected_axis_fit = None
        axis_fit = detected_axis_fit
        if axis_fit is None and sync_axis:
            axis_fit = getattr(self, "_last_axis_fit", None)
        top_price = None
        bottom_price = None
        chart_top = None
        chart_bottom = None
        if axis_fit:
            _left, chart_top, _right, chart_bottom = self._chart_frame_rect(frame)
            # Zero-latency order lines must use this frame's axis fit. The
            # legacy guard/blend both keep an older coordinate and create a
            # visible one-or-more-frame lag during chart movement.
            if not (ORDER_LINE_FOLLOW_AXIS_CONTINUOUS and ORDER_LINE_FOLLOW_ZERO_LATENCY):
                axis_fit = self.guard_axis_fit_against_large_jump(self._last_axis_fit, axis_fit, chart_top, chart_bottom)
                axis_fit = stabilize_axis_fit(self._last_axis_fit, axis_fit, chart_top, chart_bottom)
            self._last_axis_fit = axis_fit
            top_price = price_from_axis_fit(axis_fit, chart_top)
            bottom_price = price_from_axis_fit(axis_fit, chart_bottom)

        current_price = vision.get("current_price") if market_ocr_due and not dark_frame else None
        bid, ask = (vision.get("bid"), vision.get("ask")) if market_ocr_due and not dark_frame else (None, None)
        authoritative_market = False
        frame_progress_for_anchor = None
        if active_seconds is not None:
            duration_for_anchor = parse_float(duration_sec, None)
            if duration_for_anchor is None:
                duration_for_anchor = parse_float(self.duration_sec, None)
            if duration_for_anchor and duration_for_anchor > 0:
                frame_progress_for_anchor = clamp_progress((parse_float(active_seconds, 0.0) or 0.0) / duration_for_anchor)

        # The colored MT5 current-price label is the primary source for PnL.
        # Its displayed decimal value must not be replaced by a nearby
        # price-axis interpolation, which can differ by a fraction of a tick.
        green_tag_current = None
        # The physical green/red current-price tag is also the best same-frame
        # y anchor for order lines. Detect its box even when the caller has
        # disabled full market OCR and is using pre-scanned keyframes for PnL.
        green_tag_box = current_price_tag_box(frame) if (sync_market or sync_axis) else None
        try:
            green_tag_candidate = recognize_current_price_tag_template_only(frame)
        except Exception:
            green_tag_candidate = None
        green_tag_candidate = self.normalize_current_tag_price(green_tag_candidate, axis_fit, green_tag_box)
        candidate_in_view = self.current_tag_price_is_valid(frame, axis_fit, green_tag_candidate)
        # The fast template misses tags during rapid cuts, dark-theme
        # transitions, and partial label overlap. Use the complete tag OCR
        # only on those uncertain frames so normal playback stays light.
        if market_ocr_due and not candidate_in_view:
            try:
                green_tag_candidate = recognize_current_price_tag(frame, axis_fit=axis_fit)
            except Exception:
                green_tag_candidate = None
            green_tag_candidate = self.normalize_current_tag_price(green_tag_candidate, axis_fit, green_tag_box)
            candidate_in_view = self.current_tag_price_is_valid(frame, axis_fit, green_tag_candidate)
        if green_tag_candidate is not None and candidate_in_view:
            green_tag_is_consistent = True
            if green_tag_box is not None and axis_fit:
                _tag_x, tag_y, _tag_w, tag_h, _tag_area = green_tag_box
                expected_tag_price = price_from_axis_fit(axis_fit, tag_y + tag_h * 0.50)
                if expected_tag_price is not None:
                    allowed_error = max(
                        GREEN_TAG_AXIS_PRICE_MAX_ABS_ERROR,
                        abs(expected_tag_price) * GREEN_TAG_AXIS_PRICE_MAX_RATIO_ERROR,
                    )
                    green_tag_is_consistent = abs(green_tag_candidate - expected_tag_price) <= allowed_error
            if green_tag_is_consistent:
                green_tag_current = green_tag_candidate
                current_price = green_tag_candidate
                bid, ask = green_tag_candidate, green_tag_candidate
                authoritative_market = True

        if sync_market and dark_frame and market_ocr_due and green_tag_current is None:
            robust_current = self.recognize_trade_price_from_frame(frame, axis_fit=axis_fit)
            if robust_current is not None:
                current_price = robust_current
                bid, ask = robust_current, robust_current
                authoritative_market = True
        line_current_price = self.authoritative_current_line_price(frame, axis_fit) if sync_market and axis_fit else None
        if sync_market and green_tag_current is not None and line_current_price is not None:
            # Preserve the native two-decimal tag for display while retaining
            # the sub-cent price implied by the same physical price line for
            # PnL. This avoids artificial .00-heavy X100 / gold profits.
            precise_current = align_line_price_to_visible_tag(green_tag_current, line_current_price)
            if precise_current is not None:
                current_price = precise_current
                bid, ask = precise_current, precise_current
                authoritative_market = True
        if sync_market and green_tag_current is None and line_current_price is not None:
            reference = parse_float(current_price)
            if reference is None:
                reference = parse_float(bid)
            if reference is None:
                reference = parse_float(ask)
            tolerance = self.market_line_tolerance(line_current_price)
            if reference is None or abs(reference - line_current_price) > tolerance:
                current_price = line_current_price
                bid, ask = line_current_price, line_current_price
            authoritative_market = True
        if sync_market and market_ocr_due and green_tag_current is None:
            bid, ask, current_price = self.reconcile_market_with_line_hint(frame, axis_fit, bid, ask, current_price)
        if sync_market and axis_fit and not authoritative_market:
            bid, ask, current_price = self._guard_market_values_against_axis(frame, axis_fit, bid, ask, current_price)
        if sync_market and not market_ocr_due and line_current_price is None:
            current_price = self._last_stable_current_price
            bid = self._last_stable_bid if self._last_stable_bid is not None else current_price
            ask = self._last_stable_ask if self._last_stable_ask is not None else current_price
        if sync_market and stabilize_market:
            bid, ask, current_price = self._stabilize_market_values(bid, ask, current_price, authoritative=authoritative_market)
        elif sync_market:
            bid, ask, current_price = self._reject_market_digit_glitch(bid, ask, current_price)
        if sync_market and bid is None and ask is None and current_price is None:
            bid, ask, current_price = self.last_reliable_market_values()

        bid_text = format_visible_price(bid)
        ask_text = format_visible_price(ask)
        current_text = bid_text or ask_text

        for item in sync_items:
            if top_price is not None and bottom_price is not None:
                item.chart_price_top = f"{top_price:.2f}"
                item.chart_price_bottom = f"{bottom_price:.2f}"
                changed = True
            if axis_fit and chart_top is not None and chart_bottom is not None:
                if self.refresh_visual_order_price_from_axis(item, axis_fit, chart_top, chart_bottom):
                    changed = True
            if current_text and axis_fit and chart_top is not None and chart_bottom is not None:
                pre_live_price = ask if safe_side(item.side) == "SELL" and ask is not None else bid
                if pre_live_price is None:
                    pre_live_price = current_price
                if self.repair_order_price_when_visual_profit_conflicts(item, axis_fit, chart_top, chart_bottom, pre_live_price):
                    changed = True
            if axis_fit and chart_top is not None and chart_bottom is not None:
                locked_order_price, locked_order_price_internal = self.valid_locked_order_price(item)
                if locked_order_price:
                    item.order_price_text = locked_order_price
                anchor_price_text = locked_order_price_internal or item.order_price_text
                anchored_y_norm = self.visible_y_norm_from_axis_price(axis_fit, anchor_price_text, chart_top, chart_bottom)
                bridged_y_norm = self._export_axis_gap_bridged_y_norm(
                    item,
                    anchor_price_text,
                    chart_top,
                    chart_bottom,
                    detected_axis_fit is None,
                )
                if bridged_y_norm is not None:
                    anchored_y_norm = bridged_y_norm
                # Anchor the fixed order price to the physical current-price
                # tag when it is available. This shares the chart's real
                # screen movement with the order line and avoids using a
                # noisy OCR-derived axis intercept as the sole y reference.
                axis_scale = parse_float(axis_fit.get("scale"))
                anchor_price = parse_float(anchor_price_text)
                axis_anchored_y = chart_top + anchored_y_norm * max(1, chart_bottom - chart_top) if anchored_y_norm is not None else None
                green_anchor_current = parse_float(green_tag_current)
                green_anchor_source = "ocr"
                if green_anchor_current is None and frame_progress_for_anchor is not None:
                    green_anchor_current = item.keyframe_price(frame_progress_for_anchor)
                    green_anchor_source = "keyframes"
                if (
                    anchored_y_norm is not None
                    and green_tag_box is not None
                    and green_anchor_current is not None
                    and axis_scale is not None
                    and abs(axis_scale) > 1e-12
                    and anchor_price is not None
                ):
                    _tag_x, tag_y, _tag_w, tag_h, _tag_area = green_tag_box
                    green_price_y = tag_y + tag_h * 0.50
                    green_anchored_y = green_price_y + (anchor_price - green_anchor_current) / axis_scale
                    green_norm = (green_anchored_y - chart_top) / max(1, chart_bottom - chart_top)
                    max_axis_delta = ORDER_LINE_GREEN_ANCHOR_MAX_AXIS_DELTA_PX
                    if green_anchor_source == "keyframes":
                        # Keyframes are already symbol-sanitized but may be
                        # interpolated between visible labels.  Allow a little
                        # more disagreement with OCR-axis intercepts while still
                        # rejecting obvious mismatches.
                        max_axis_delta = max(max_axis_delta, ORDER_LINE_SINGLE_FRAME_JUMP_PX)
                    if (
                        -AXIS_PRICE_VISIBLE_MARGIN_NORM <= green_norm <= 1.0 + AXIS_PRICE_VISIBLE_MARGIN_NORM
                        and (
                            axis_anchored_y is None
                            or abs(green_anchored_y - axis_anchored_y) <= max_axis_delta
                        )
                    ):
                        anchored_y_norm = safe_y_norm(green_norm)
                if anchored_y_norm is not None:
                    item._axis_visible = True
                    if not (ORDER_LINE_SCREEN_POSITION_LOCKED and getattr(item, "_screen_y_locked", False)):
                        chart_h = max(1, chart_bottom - chart_top)
                        anchored_y_norm = self._stabilize_order_line_y_norm(
                            item,
                            anchored_y_norm,
                            chart_h,
                            active_seconds,
                        )
                        deadband = 0.0 if (ORDER_LINE_FOLLOW_AXIS_CONTINUOUS and ORDER_LINE_FOLLOW_ZERO_LATENCY) else (
                            AXIS_LOCKED_LINE_UPDATE_DEADBAND_PX if locked_order_price else AXIS_LINE_UPDATE_DEADBAND_PX
                        )
                        if should_update_line_y_norm(item.y_norm, anchored_y_norm, chart_h, deadband):
                            item.y_norm = anchored_y_norm
                            changed = True
                        if ORDER_LINE_SCREEN_POSITION_LOCKED:
                            item._screen_y_locked = True
                else:
                    item._axis_visible = False
                    if parse_float(anchor_price_text) is not None:
                        raw_y = y_norm_from_axis_price(axis_fit, anchor_price_text, chart_top, chart_bottom)
                        if raw_y is not None:
                            item.y_norm = safe_y_norm(raw_y)
                            changed = True
                    elif not getattr(item, "_locked_order_price", None):
                        open_price = self.price_from_frame_y_norm(frame, item.y_norm, axis_fit)
                        if open_price is not None:
                            item.order_price_text = format_visible_price(open_price)
                            changed = True
            if current_text:
                item.current_price_start = current_text
                item.current_price_end = current_text
                item.bid_price_start = bid_text
                item.bid_price_end = bid_text
                item.ask_price_start = ask_text
                item.ask_price_end = ask_text
                live_price = ask if safe_side(item.side) == "SELL" and ask is not None else bid
                if live_price is None:
                    live_price = current_price
                item._live_current_price = format_internal_price(live_price)
                item._live_bid = format_internal_price(bid)
                item._live_ask = format_internal_price(ask)
                if not (getattr(self, "is_exporting", False) and getattr(self, "_export_live_price_trajectory", None) is not None):
                    item._live_current_price_authoritative = False
                if axis_fit and chart_top is not None and chart_bottom is not None:
                    if self.repair_order_price_when_visual_profit_conflicts(item, axis_fit, chart_top, chart_bottom, live_price):
                        changed = True
                changed = True
            elif hasattr(item, "_live_current_price"):
                delattr(item, "_live_current_price")
                for attr in ("_live_bid", "_live_ask"):
                    if hasattr(item, attr):
                        delattr(item, attr)
                if hasattr(item, "_live_current_price_authoritative"):
                    delattr(item, "_live_current_price_authoritative")
                changed = True

        selected = self._get_item(self.selected_id)
        if selected is not None:
            self._sync_selected_form_from_item_prices(selected)
        self._last_visual_sync_frame = frame_key
        return changed

    def _export_axis_gap_bridged_y_norm(self, item, price_text, chart_top, chart_bottom, axis_missing):
        if not (
            ORDER_LINE_AXIS_GAP_BRIDGE_ENABLED
            and getattr(self, "is_exporting", False)
            and getattr(self, "video_path", "")
        ):
            return None
        frame_index = safe_nonnegative_int(getattr(self, "_export_frame_index", None))
        plans = getattr(self, "_export_axis_gap_plans", None)
        if plans is None:
            plans = {}
            self._export_axis_gap_plans = plans
        plan = plans.get(item.item_id)
        if plan is not None:
            if frame_index <= plan["end_frame"]:
                chart_h = max(1, chart_bottom - chart_top)
                y = axis_gap_bridge_y(
                    plan["start_frame"],
                    plan["end_frame"],
                    frame_index,
                    plan["start_y"],
                    plan["target_y"],
                )
                if frame_index >= plan["end_frame"]:
                    plans.pop(item.item_id, None)
                return safe_y_norm((y - chart_top) / chart_h)
            plans.pop(item.item_id, None)
        if not axis_missing:
            return None
        price = parse_float(price_text)
        if price is None:
            return None
        chart_h = max(1, chart_bottom - chart_top)
        current_y = chart_top + safe_y_norm(item.y_norm) * chart_h
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index + 1)
            for offset in range(1, max(1, int(ORDER_LINE_AXIS_GAP_BRIDGE_MAX_FRAMES)) + 1):
                ok, future_frame = cap.read()
                if not ok or future_frame is None:
                    break
                future_axis = fit_price_axis_from_ocr(future_frame)
                if future_axis is not None and future_axis.get("points") is not None:
                    if (
                        axis_fit_confidence(future_axis) < ORDER_LINE_AXIS_MIN_CONFIDENCE
                        or not axis_fit_matches_symbol_price_range(
                            future_axis,
                            self.symbol_var.get(),
                            chart_top,
                            chart_bottom,
                        )
                    ):
                        future_axis = None
                target_norm = self.visible_y_norm_from_axis_price(future_axis, price, chart_top, chart_bottom)
                if target_norm is None:
                    continue
                target_y = chart_top + target_norm * chart_h
                if abs(target_y - current_y) < ORDER_LINE_AXIS_GAP_BRIDGE_MIN_DELTA_PX:
                    return None
                plans[item.item_id] = {
                    "start_frame": frame_index,
                    "end_frame": frame_index + offset,
                    "start_y": current_y,
                    "target_y": target_y,
                }
                y = axis_gap_bridge_y(frame_index, frame_index + offset, frame_index, current_y, target_y)
                return safe_y_norm((y - chart_top) / chart_h)
        finally:
            cap.release()
        return None

    def _order_line_axis_remap_due(self, item, axis_fit, chart_top, chart_bottom, active_seconds=None):
        """Only remap a fixed order price after a real, sustained axis rescale."""
        axis_prices = axis_fit_chart_prices(axis_fit, chart_top, chart_bottom)
        if axis_prices is None:
            return False
        top_price, bottom_price = axis_prices
        center = (top_price + bottom_price) / 2.0
        price_range = max(1e-6, abs(top_price - bottom_price))
        baseline = getattr(item, "_order_line_axis_baseline", None)
        if not baseline:
            item._order_line_axis_baseline = (center, price_range)
            item._order_line_axis_pending = None
            item._order_line_axis_pending_count = 0
            item._order_line_last_remap_seconds = parse_float(active_seconds)
            return True

        last_remap_seconds = parse_float(getattr(item, "_order_line_last_remap_seconds", None))
        current_seconds = parse_float(active_seconds)
        if (
            last_remap_seconds is not None
            and current_seconds is not None
            and current_seconds - last_remap_seconds < ORDER_LINE_REMAP_COOLDOWN_SEC
        ):
            return False

        base_center, base_range = baseline
        center_limit = max(ORDER_LINE_AXIS_REMAP_MIN_PRICE, abs(base_range) * ORDER_LINE_AXIS_REMAP_RATIO)
        range_limit = max(ORDER_LINE_AXIS_REMAP_MIN_PRICE, abs(base_range) * ORDER_LINE_AXIS_REMAP_RATIO)
        center_changed = abs(center - base_center) > center_limit
        range_changed = abs(price_range - base_range) > range_limit
        if not center_changed and not range_changed:
            item._order_line_axis_pending = None
            item._order_line_axis_pending_count = 0
            return False

        # Direct editing/one-shot UI recalculation has no sequential frame
        # clock. In that case immediately honour the current right price axis.
        if current_seconds is None:
            item._order_line_axis_baseline = (center, price_range)
            item._order_line_axis_pending = None
            item._order_line_axis_pending_count = 0
            return True

        pending = getattr(item, "_order_line_axis_pending", None)
        if pending is None:
            item._order_line_axis_pending = (center, price_range)
            item._order_line_axis_pending_count = 1
            return False
        pending_center, pending_range = pending
        if abs(center - pending_center) > center_limit or abs(price_range - pending_range) > range_limit:
            item._order_line_axis_pending = (center, price_range)
            item._order_line_axis_pending_count = 1
            return False

        item._order_line_axis_pending_count = int(getattr(item, "_order_line_axis_pending_count", 0) or 0) + 1
        if item._order_line_axis_pending_count < ORDER_LINE_AXIS_REMAP_CONFIRM_FRAMES:
            return False
        item._order_line_axis_baseline = (center, price_range)
        item._order_line_axis_pending = None
        item._order_line_axis_pending_count = 0
        item._order_line_last_remap_seconds = current_seconds
        return True

    def _stabilize_order_line_y_norm(self, item, candidate_y_norm, chart_h, active_seconds=None):
        """Reject one-frame axis OCR spikes without delaying real chart movement."""
        candidate_y_norm = safe_y_norm(candidate_y_norm)
        chart_h = max(1, int(round(chart_h)))
        candidate_y = candidate_y_norm * chart_h
        previous_y = parse_float(getattr(item, "_axis_line_stable_y_px", None))
        previous_time = parse_float(getattr(item, "_axis_line_stable_time", None))
        current_time = parse_float(active_seconds)

        # Timeline seeks and item reactivation are not consecutive video frames.
        if previous_time is not None and current_time is not None and abs(current_time - previous_time) > 0.35:
            previous_y = None
            for attr in ("_axis_line_y_history", "_axis_line_pending_y_px"):
                if hasattr(item, attr):
                    delattr(item, attr)

        if previous_y is None:
            stable_y = candidate_y
            history = [candidate_y] * max(3, int(ORDER_LINE_HISTORY_SIZE))
            if hasattr(item, "_axis_line_pending_y_px"):
                delattr(item, "_axis_line_pending_y_px")
        else:
            if ORDER_LINE_FOLLOW_AXIS_CONTINUOUS:
                if ORDER_LINE_FOLLOW_ZERO_LATENCY:
                    # The order line is a price-axis marker, not an animated
                    # object. It must occupy the exact coordinate calculated
                    # from this decoded frame with no temporal smoothing.
                    # Suppress only sub-two-pixel OCR fit noise: it is below
                    # visible price-axis resolution but otherwise makes a
                    # 3px chroma-stable dash appear to flicker vertically.
                    if previous_y is not None and abs(candidate_y - previous_y) <= ORDER_LINE_ZERO_LATENCY_MICRO_JITTER_PX:
                        candidate_y = previous_y
                    item._axis_line_y_history = [candidate_y]
                    item._axis_line_stable_y_px = candidate_y
                    item._axis_line_stable_time = current_time
                    if hasattr(item, "_axis_line_pending_y_px"):
                        delattr(item, "_axis_line_pending_y_px")
                    return safe_y_norm(candidate_y / chart_h)
                history = list(getattr(item, "_axis_line_y_history", []) or [])
                previous_at_edge = previous_y <= 2.0 or previous_y >= chart_h - 2.0
                candidate_inside_chart = 2.0 < candidate_y < chart_h - 2.0
                if previous_at_edge and candidate_inside_chart:
                    stable_y = candidate_y
                else:
                    # A valid price-axis fit normally drifts by only a few pixels
                    # per video frame. Follow that value immediately so the order
                    # line stays visually locked to its price. Only hold a large
                    # one-frame discontinuity until the next sample confirms it;
                    # this filters OCR glitches without the old time cooldown.
                    reference_y = float(np.median(history)) if history else previous_y
                    large_jump = abs(candidate_y - reference_y) > ORDER_LINE_SINGLE_FRAME_JUMP_PX
                    pending_y = parse_float(getattr(item, "_axis_line_pending_y_px", None))
                    if large_jump:
                        same_direction = (
                            pending_y is not None
                            and (candidate_y - reference_y) * (pending_y - reference_y) > 0.0
                            and abs(candidate_y - pending_y) <= ORDER_LINE_OUTLIER_CONFIRM_DISTANCE_PX
                        )
                        if same_direction:
                            # The next matching axis sample confirms a true
                            # chart re-map. Snap to this frame's coordinate;
                            # easing here is what made the line trail the
                            # moving chart for several frames.
                            target_y = candidate_y
                            delattr(item, "_axis_line_pending_y_px")
                        else:
                            item._axis_line_pending_y_px = candidate_y
                            target_y = previous_y
                    else:
                        if hasattr(item, "_axis_line_pending_y_px"):
                            delattr(item, "_axis_line_pending_y_px")
                        target_y = candidate_y
                    delta = target_y - previous_y
                    if abs(delta) <= ORDER_LINE_JITTER_DEADBAND_PX:
                        stable_y = previous_y
                    else:
                        # Use the exact coordinate for ordinary per-frame
                        # movement. A larger genuine scale change begins on
                        # this frame too, but is critically softened over the
                        # following 2-4 frames so a 15fps source does not show
                        # a 30-100px order-line snap.
                        magnitude = abs(delta)
                        if magnitude <= ORDER_LINE_FOLLOW_SMALL_MOVE_PX:
                            alpha = 1.0
                        elif magnitude <= ORDER_LINE_FOLLOW_MEDIUM_MOVE_PX:
                            alpha = ORDER_LINE_FOLLOW_MEDIUM_ALPHA
                        else:
                            alpha = ORDER_LINE_FOLLOW_LARGE_ALPHA
                        stable_y = previous_y + delta * alpha
                history.append(candidate_y)
                history = history[-max(3, int(ORDER_LINE_HISTORY_SIZE)):]
                item._axis_line_y_history = history
                item._axis_line_stable_y_px = stable_y
                item._axis_line_stable_time = current_time
                return safe_y_norm(stable_y / chart_h)

            delta = candidate_y - previous_y
            pending_y = parse_float(getattr(item, "_axis_line_pending_y_px", None))
            previous_at_edge = previous_y <= 2.0 or previous_y >= chart_h - 2.0
            candidate_inside_chart = 2.0 < candidate_y < chart_h - 2.0

            def remap_toward(target_y):
                delta_to_target = target_y - previous_y
                if abs(delta_to_target) <= ORDER_LINE_REMAP_DEADBAND_PX:
                    return previous_y
                return previous_y + max(
                    -ORDER_LINE_MAX_STEP_PX,
                    min(ORDER_LINE_MAX_STEP_PX, delta_to_target),
                )

            if previous_at_edge and candidate_inside_chart:
                # A line that was genuinely outside the visible chart returns
                # immediately when MT5 rescales the price axis.
                stable_y = candidate_y
                history = [candidate_y]
                if hasattr(item, "_axis_line_pending_y_px"):
                    delattr(item, "_axis_line_pending_y_px")
            elif abs(delta) >= ORDER_LINE_SINGLE_FRAME_JUMP_PX:
                # A genuine resize/scroll stays in the new neighborhood on the
                # next frame; a broken OCR sample returns immediately.
                if pending_y is None or abs(candidate_y - pending_y) > ORDER_LINE_OUTLIER_CONFIRM_DISTANCE_PX:
                    item._axis_line_pending_y_px = candidate_y
                    stable_y = previous_y
                    history = list(getattr(item, "_axis_line_y_history", []) or [])[-(ORDER_LINE_HISTORY_SIZE - 1):]
                else:
                    stable_y = remap_toward(candidate_y)
                    history = [candidate_y]
                    if hasattr(item, "_axis_line_pending_y_px"):
                        delattr(item, "_axis_line_pending_y_px")
            else:
                history = list(getattr(item, "_axis_line_y_history", []) or [])
                history.append(candidate_y)
                history = history[-max(1, int(ORDER_LINE_HISTORY_SIZE)):]
                if abs(delta) <= ORDER_LINE_JITTER_DEADBAND_PX:
                    stable_y = previous_y
                else:
                    target_y = float(np.median(history))
                    stable_y = remap_toward(target_y)
                if hasattr(item, "_axis_line_pending_y_px"):
                    delattr(item, "_axis_line_pending_y_px")

        item._axis_line_y_history = history
        item._axis_line_stable_y_px = stable_y
        item._axis_line_stable_time = current_time
        return safe_y_norm(stable_y / chart_h)

    def guard_axis_fit_against_large_jump(self, previous_axis_fit, current_axis_fit, chart_top, chart_bottom):
        if not previous_axis_fit or not current_axis_fit:
            return current_axis_fit
        previous_prices = axis_fit_chart_prices(previous_axis_fit, chart_top, chart_bottom)
        current_prices = axis_fit_chart_prices(current_axis_fit, chart_top, chart_bottom)
        if previous_prices is None or current_prices is None:
            return current_axis_fit
        prev_top, prev_bottom = previous_prices
        cur_top, cur_bottom = current_prices
        prev_center = (prev_top + prev_bottom) / 2.0
        cur_center = (cur_top + cur_bottom) / 2.0
        prev_range = max(1.0, abs(prev_top - prev_bottom))
        cur_range = max(1.0, abs(cur_top - cur_bottom))
        center_jump_limit = max(MARKET_PRICE_MAX_JUMP_MIN_ABS, abs(prev_center) * MARKET_PRICE_MAX_JUMP_RATIO, prev_range * 2.0)
        range_jump_limit = max(4.0, prev_range * 1.5)
        if abs(cur_center - prev_center) > center_jump_limit:
            return previous_axis_fit
        if abs(cur_range - prev_range) > range_jump_limit:
            return previous_axis_fit
        return current_axis_fit

    def visible_y_norm_from_axis_price(self, axis_fit, price, chart_top, chart_bottom):
        y = y_from_axis_price(axis_fit, price)
        if y is None:
            return None
        chart_h = chart_bottom - chart_top
        if chart_h <= 0:
            return None
        raw = (y - chart_top) / chart_h
        margin = max(0.0, parse_float(AXIS_PRICE_VISIBLE_MARGIN_NORM, 0.0) or 0.0)
        if raw < -margin or raw > 1.0 + margin:
            return None
        return max(0.0, min(1.0, raw))

    def sync_items_from_current_frame_quiet(self, force=False, sync_axis=True, sync_market=True):
        if self.current_frame_bgr is None:
            return False
        return self.sync_items_from_frame_quiet(
            self.current_frame_bgr,
            force=force,
            frame_key=safe_nonnegative_int(self.current_frame_index),
            sync_axis=sync_axis,
            sync_market=sync_market,
            stabilize_market=True,
        )

    def fill_item_prices_from_current_frame_quiet(self, only_if_pending=True):
        if self.current_frame_bgr is None or not self.items:
            return False
        if not only_if_pending:
            return self.sync_items_from_current_frame_quiet(force=True, sync_axis=True)
        pending_items = [item for item in self.items if (not only_if_pending) or not item.can_calculate_profit(0)]
        if not pending_items:
            return False
        changed = False
        axis_fit = fit_price_axis_from_ocr(self.current_frame_bgr)
        if axis_fit:
            _left, top, _right, bottom = self._chart_frame_rect(self.current_frame_bgr)
            top_price = price_from_axis_fit(axis_fit, top)
            bottom_price = price_from_axis_fit(axis_fit, bottom)
            for item in pending_items:
                if top_price is not None and bottom_price is not None:
                    item.chart_price_top = f"{top_price:.2f}"
                    item.chart_price_bottom = f"{bottom_price:.2f}"
                price = self.price_from_current_frame_y_norm(item.y_norm, axis_fit)
                if price is not None:
                    item.order_price_text = format_visible_price(price)
                    changed = True
        current_price = recognize_current_market_price(self.current_frame_bgr)
        if current_price is not None:
            price_text = format_visible_price(current_price)
            live_price_text = format_internal_price(current_price)
            for item in pending_items:
                item.current_price_start = price_text
                item.current_price_end = price_text
                item.bid_price_start = price_text
                item.bid_price_end = price_text
                item.ask_price_start = price_text
                item.ask_price_end = price_text
                item._live_current_price = live_price_text
            changed = True
        return changed

    def apply_current_market_prices(self, bid, ask):
        bid, ask, _current_price = self._stabilize_market_values(bid, ask)
        bid_text = format_visible_price(bid)
        ask_text = format_visible_price(ask)
        current_text = bid_text or ask_text
        self._syncing_form = True
        try:
            self.current_price_start_var.set(current_text)
            self.current_price_end_var.set(current_text)
            self.bid_price_start_var.set(bid_text)
            self.ask_price_start_var.set(ask_text)
            self.bid_price_end_var.set(bid_text)
            self.ask_price_end_var.set(ask_text)
        finally:
            self._syncing_form = False
        for item in self.items:
            item.current_price_start = current_text
            item.current_price_end = current_text
            item.bid_price_start = bid_text
            item.bid_price_end = bid_text
            item.ask_price_start = ask_text
            item.ask_price_end = ask_text
            live_price = ask if safe_side(item.side) == "SELL" and ask is not None else bid
            if live_price is None:
                live_price = parse_float(current_text)
            item._live_current_price = format_internal_price(live_price)
            item._live_bid = format_internal_price(bid)
            item._live_ask = format_internal_price(ask)
        self.refresh_selected_label()
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()

    def calibrate_selected_from_reference(self):
        item = self._get_item(self.selected_id)
        if item is None:
            self.status_var.set("请先选中一根虚线，再校准金额。")
            return False
        self.apply_form()
        item = self._get_item(self.selected_id)
        progress = self.display_progress_for_item(item)
        result, error = item.calibrate_spec_from_profit(self.reference_profit_var.get(), progress)
        if result is None:
            self.status_var.set(error)
            self.refresh_calc_check()
            return False
        value_text = f"{result['value']:.8g}"
        self._syncing_form = True
        try:
            if result["field"] == "tick_value":
                item.tick_value = value_text
                self.tick_value_var.set(value_text)
                field_name = "每跳价值"
            else:
                item.contract_size = value_text
                self.contract_size_var.set(value_text)
                field_name = "每手合约量"
        finally:
            self._syncing_form = False
        self.refresh_selected_label()
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()
        self.status_var.set(f"已按 MT5 参考浮盈校准{field_name}：{value_text}。")
        return True

    def recognize_current_bid_ask(self):
        if self.current_frame_bgr is None:
            self.status_var.set("请先导入视频，并停在有右侧标价的画面。")
            return False
        detected_symbol = self.apply_detected_symbol_from_frame(self.current_frame_bgr)
        current_price = recognize_current_market_price(self.current_frame_bgr)
        if current_price is not None:
            bid, ask = current_price, current_price
        else:
            bid, ask = recognize_effective_bid_ask_from_frame(self.current_frame_bgr)
        if bid is None or ask is None:
            self.status_var.set("没有识别到右侧标价，请把画面停在更完整的 MT5 画面上。")
            return False
        self.apply_current_market_prices(bid, ask)
        self.recalculate_manual_lines_from_current_frame(sync_axis=None)
        self.refresh_line_list()
        self.refresh_selected_label()
        self.refresh_calc_check()
        bid_text = format_visible_price(bid)
        ask_text = format_visible_price(ask)
        if self.items:
            preview = "；".join(self.item_profit_preview(item) for item in self.items[:3])
            prefix = f"已识别品种 {detected_symbol['symbol']}；" if detected_symbol else ""
            self.auto_summary_var.set(f"{prefix}已识别当前报价并更新现有虚线：{preview}")
        else:
            prefix = f"已识别品种 {detected_symbol['symbol']}；" if detected_symbol else ""
            self.auto_summary_var.set(f"{prefix}已识别右侧标价：Bid {bid_text} / Ask {ask_text}，请添加下单虚线。")
        symbol_text = f"，品种 {detected_symbol['symbol']}" if detected_symbol else ""
        self.status_var.set(f"已识别当前报价：Bid {bid_text}，Ask {ask_text}{symbol_text}。")
        return True

    def auto_detect_current_frame(self):
        if self.current_frame_bgr is None:
            self.status_var.set("请先导入视频，并停在包含虚线和右侧标价的画面。")
            return False
        detected_symbol = self.apply_detected_symbol_from_frame(self.current_frame_bgr)
        current_price = recognize_current_market_price(self.current_frame_bgr)
        if current_price is not None:
            bid, ask = current_price, current_price
        else:
            bid, ask = recognize_effective_bid_ask_from_frame(self.current_frame_bgr)
        if bid is not None and ask is not None:
            self.apply_current_market_prices(bid, ask)
            if self.items:
                self.recalculate_manual_lines_from_current_frame(sync_axis=True)
                self.refresh_line_list()
                self.refresh_selected_label()
                self.refresh_calc_check()
                self.redraw()
                preview = "；".join(self.item_profit_preview(item) for item in self.items[:3])
                prefix = f"已识别品种 {detected_symbol['symbol']}；" if detected_symbol else ""
                self.auto_summary_var.set(f"{prefix}已识别当前报价并更新现有虚线：{preview}")
                self.status_var.set(f"{prefix}已识别当前报价；已按现有虚线位置重算浮盈。")
                return True
        result = auto_detect_trade_state(
            self.current_frame_bgr,
            side_hint=self.side_var.get(),
            lot=self.lot_var.get(),
            symbol=self.symbol_var.get(),
            chart_bounds=self.chart_bounds_norm,
        )
        bid = bid if bid is not None else result.get("bid")
        ask = ask if ask is not None else result.get("ask")
        items = result.get("items") or []
        if bid is None or ask is None:
            if self.items:
                self.refresh_selected_label()
                self.refresh_calc_check()
                self.refresh_line_list()
                self.redraw()
                self.status_var.set("没有识别到当前价；已保留现有虚线，请暂停在绿色游标完整的画面再试。")
            else:
                self.status_var.set("没能自动识别右侧标价，请把画面停在更完整的 MT5 画面上。")
            return False
        self.apply_current_market_prices(bid, ask)
        self._syncing_form = True
        try:
            if items:
                first = items[0]["item"]
                self.side_var.set(first.side)
                self.symbol_var.set(first.symbol)
                self._last_symbol_key = canonical_symbol(first.symbol)
                self.lot_var.set(first.lot)
                self.calc_mode_var.set(first.calc_mode)
                self.contract_size_var.set(first.contract_size)
                self.tick_size_var.set(first.tick_size)
                self.tick_value_var.set(first.tick_value)
                self.order_price_var.set(first.order_price_text)
                self.currency_var.set(first.currency)
                self.sync_symbol_note()
        finally:
            self._syncing_form = False
        if self.items:
            current_items = list(self.items)
        else:
            current_items = []
        if items:
            self.items = []
            self.next_item_id = 1
            for row in items:
                item = row["item"]
                item.item_id = self.next_item_id
                item.line_start_time = self.line_start_time_var.get().strip() or "0"
                item.line_end_time = self.line_end_time_var.get().strip()
                self.next_item_id += 1
                self.items.append(item)
            self.selected_id = self.items[0].item_id if self.items else None
        elif current_items:
            self.items = current_items
        if self.items:
            self.recalculate_manual_lines_from_current_frame(sync_axis=True)
            self.refresh_line_list()
            self.refresh_selected_label()
        self.refresh_calc_check()
        self.redraw()
        if self.items:
            preview = "；".join(self.item_profit_preview(item) for item in self.items[:3])
            if items:
                self.auto_summary_var.set(f"已自动识别 {len(self.items)} 根虚线：{preview}")
                self.status_var.set("已自动识别开仓线、当前报价和浮盈。")
            else:
                self.auto_summary_var.set(f"已识别当前报价并更新现有虚线：{preview}")
                self.status_var.set("已识别当前报价；开仓线未自动识别，已按现有虚线位置重算浮盈。")
        else:
            self.auto_summary_var.set(f"已识别右侧标价：Bid {format_visible_price(bid)} / Ask {format_visible_price(ask)}，但还没找到开仓线。")
            self.status_var.set("已识别当前报价，但开仓线还需要更完整的画面。")
        return True

    def recognize_trade_price_from_frame(self, frame, axis_fit=None):
        if axis_fit is None:
            axis_fit = fit_price_axis_from_ocr(frame)
        direct = read_marker(frame, current_price_tag_box(frame))
        if direct is not None and self.price_inside_axis_view(frame, axis_fit, direct):
            return direct
        candidates = price_candidates_from_right_ocr(frame, axis_fit=axis_fit)
        for candidate in candidates:
            value = parse_float(candidate.get("value"))
            axis_distance = parse_float(candidate.get("axis_distance"), 0.0) or 0.0
            color_score = parse_float(candidate.get("color_score"), 0.0) or 0.0
            max_axis_distance = max(8.0, abs(value or 0.0) * 0.0025)
            if candidate.get("green_bonus") and color_score >= 0.06 and value is not None and axis_distance <= max_axis_distance:
                return value
        current_price = recognize_current_market_price(frame, axis_fit=axis_fit)
        if current_price is None:
            bid, ask = recognize_effective_bid_ask_from_frame(frame, current_price=current_price, axis_fit=axis_fit)
            current_price = bid if bid is not None else ask
        current_price = parse_float(current_price)
        if current_price is not None and self.price_inside_axis_view(frame, axis_fit, current_price):
            return current_price
        fast_price = recognize_current_price_tag_template_only(frame)
        if fast_price is not None:
            fast_price = parse_float(fast_price)
            if fast_price is not None and self.price_inside_axis_view(frame, axis_fit, fast_price):
                return fast_price
        return None

    def price_inside_axis_view(self, frame, axis_fit, price):
        price = parse_float(price)
        if price is None:
            return False
        if not axis_fit or frame is None or frame.size == 0:
            return False
        h = frame.shape[0]
        chart_top = int(round(h * CHART_TOP_NORM))
        chart_bottom = int(round(h * CHART_BOTTOM_NORM))
        top_price = price_from_axis_fit(axis_fit, chart_top)
        bottom_price = price_from_axis_fit(axis_fit, chart_bottom)
        if top_price is None or bottom_price is None:
            return True
        low = min(top_price, bottom_price)
        high = max(top_price, bottom_price)
        span = max(1.0, high - low)
        margin = max(8.0, span * 0.30)
        return (low - margin) <= price <= (high + margin)

    def current_tag_price_is_valid(self, frame, axis_fit, price):
        price = parse_float(price)
        if price is None:
            return False
        if axis_fit:
            return self.price_inside_axis_view(frame, axis_fit, price)
        preset = symbol_preset(self.symbol_var.get()) or {}
        low = parse_float(preset.get("price_min"))
        high = parse_float(preset.get("price_max"))
        if low is None or high is None or high <= low:
            return True
        margin = max(25.0, (high - low) * 0.08)
        return low - margin <= price <= high + margin

    def normalize_current_tag_price(self, price, axis_fit, tag_box=None):
        price = parse_float(price)
        if price is None:
            return None
        axis_expected = None
        if axis_fit and tag_box is not None:
            try:
                _x, y, _w, height, _area = tag_box
                axis_expected = price_from_axis_fit(axis_fit, y + height * 0.25)
            except Exception:
                axis_expected = None
        previous = parse_float(getattr(self, "_last_stable_current_price", None))
        return normalize_price_to_symbol_scale(
            price,
            self.symbol_var.get(),
            previous=previous,
            axis_expected=axis_expected,
        )

    def find_direction_extremes(self, samples, side):
        samples = [sample for sample in samples if parse_float(sample.get("price")) is not None]
        if not samples:
            return None, None
        side = safe_side(side)
        if side == "SELL":
            open_sample = max(samples, key=lambda sample: sample["price"])
            later = [sample for sample in samples if sample["frame"] >= open_sample["frame"]]
            close_sample = min(later, key=lambda sample: sample["price"]) if later else open_sample
        else:
            open_sample = min(samples, key=lambda sample: sample["price"])
            later = [sample for sample in samples if sample["frame"] >= open_sample["frame"]]
            close_sample = max(later, key=lambda sample: sample["price"]) if later else open_sample
        return open_sample, close_sample

    def auto_add_extreme_trade(self):
        if self.is_scanning_quotes:
            self.status_var.set("正在扫描，请等待或点击取消扫描。")
            return False
        if self.capture is None or not self.video_path:
            self.status_var.set("请先导入视频。")
            return False
        if self.current_frame_bgr is not None:
            self.apply_detected_symbol_from_frame(self.current_frame_bgr)
        side = safe_side(self.side_var.get())
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.status_var.set("无法重新打开视频，不能扫描极值。")
            return False
        self.stop_playback()
        self.is_scanning_quotes = True
        self.scan_cancel_requested = False
        samples = []
        attempts = 0
        cancelled = False
        last_stable_price = None
        try:
            metadata = capture_metadata(cap, fallback_fps=self.fps, fallback_frame_count=self.frame_count)
            fps = metadata["fps"]
            frame_count = metadata["frame_count"]
            duration_sec = metadata["duration_sec"] or self.duration_sec
            start_sec, end_sec = self.export_time_range(duration_sec)
            if end_sec <= start_sec:
                self.status_var.set("请先设置有效的导出开始/结束范围。")
                return False
            start_frame = max(0, int(round(start_sec * fps)))
            end_frame = min(max(0, frame_count - 1), int(round(end_sec * fps)))
            total = max(0, end_frame - start_frame + 1)
            if total <= 0:
                self.status_var.set("扫描范围内没有可读取的视频帧。")
                return False
            self.status_var.set(
                f"正在每帧扫描极值：{self.format_time(start_sec)} 到 {self.format_time(end_sec)}，共 {total} 帧..."
            )
            if not self.pump_ui_events():
                self.scan_cancel_requested = True
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for offset in range(total):
                if self.scan_cancel_requested:
                    cancelled = True
                    break
                frame_idx = start_frame + offset
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                attempts += 1
                raw_price = self.recognize_trade_price_from_frame(frame)
                price = stable_market_price(last_stable_price, raw_price)
                if price is not None:
                    last_stable_price = price
                    samples.append({"frame": frame_idx, "sec": frame_idx / fps if fps > 0 else 0.0, "price": price})
                if attempts == 1 or attempts == total or attempts % 30 == 0:
                    percent = attempts / total * 100.0 if total else 0.0
                    self.status_var.set(f"正在每帧扫描极值 {attempts}/{total}（{percent:.1f}%），已识别 {len(samples)} 帧价格。")
                    if not self.pump_ui_events():
                        self.scan_cancel_requested = True
        finally:
            cap.release()
            self.is_scanning_quotes = False
        if cancelled:
            self.scan_cancel_requested = False
            self.status_var.set(f"极值扫描已取消，已读取 {attempts} 帧。")
            self._close_after_task_if_requested()
            return False
        if not samples:
            self.status_var.set(f"已读取 {attempts} 帧，但没有识别到价格。请确认右侧当前价标签完整可见。")
            self._close_after_task_if_requested()
            return False
        open_sample, close_sample = self.find_direction_extremes(samples, side)
        if open_sample is None or close_sample is None:
            self.status_var.set("没有找到可用的极值开平仓点。")
            self._close_after_task_if_requested()
            return False
        item = self.create_extreme_trade_item(side, open_sample, close_sample, samples=samples, frame_count=frame_count)
        if item is None:
            self._close_after_task_if_requested()
            return False
        self.items.append(item)
        self.next_item_id += 1
        self.select_item(item.item_id)
        self.refresh_line_list()
        self.refresh_selected_label()
        self.refresh_calc_check()
        self.redraw()
        action = "做多" if side == "BUY" else "做空"
        open_name = "最低点" if side == "BUY" else "最高点"
        close_name = "最高点" if side == "BUY" else "最低点"
        self.auto_summary_var.set(
            f"{action}已生成：{open_name} {open_sample['price']:.2f} 开仓，{close_name} {close_sample['price']:.2f} 平仓。"
        )
        self.status_var.set(
            f"{action}极值线已添加：{self.format_time(open_sample['sec'])} {open_sample['price']:.2f} -> "
            f"{self.format_time(close_sample['sec'])} {close_sample['price']:.2f}。"
        )
        self._close_after_task_if_requested()
        return True

    def create_extreme_trade_item(self, side, open_sample, close_sample, samples=None, frame_count=None):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.status_var.set("无法重新打开视频，不能定位开仓线。")
            return None
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, safe_nonnegative_int(open_sample["frame"]))
            ok, frame = cap.read()
        finally:
            cap.release()
        axis_fit = fit_price_axis_from_ocr(frame) if ok and frame is not None else None
        y_norm = 0.5
        chart_top_price = self.chart_price_top_var.get().strip()
        chart_bottom_price = self.chart_price_bottom_var.get().strip()
        if axis_fit and frame is not None:
            _left, top, _right, bottom = self._chart_frame_rect(frame)
            top_price = price_from_axis_fit(axis_fit, top)
            bottom_price = price_from_axis_fit(axis_fit, bottom)
            if top_price is not None and bottom_price is not None:
                chart_top_price = f"{top_price:.2f}"
                chart_bottom_price = f"{bottom_price:.2f}"
            mapped_y = y_norm_from_axis_price(axis_fit, open_sample["price"], top, bottom)
            if mapped_y is not None:
                y_norm = mapped_y
        progress_open = clamp_progress(open_sample["sec"] / self.duration_sec if self.duration_sec > 0 else 0.0)
        progress_close = clamp_progress(close_sample["sec"] / self.duration_sec if self.duration_sec > 0 else progress_open)
        frame_count = max(1, safe_nonnegative_int(frame_count, self.frame_count))
        start_frame = safe_nonnegative_int(open_sample.get("frame"))
        end_frame = safe_nonnegative_int(close_sample.get("frame"), start_frame)
        if end_frame < start_frame:
            start_frame, end_frame = end_frame, start_frame
        dense_keyframes = []
        created = 1
        for sample in samples or []:
            frame_idx = safe_nonnegative_int(sample.get("frame"))
            price = parse_float(sample.get("price"))
            if price is None or frame_idx < start_frame or frame_idx > end_frame:
                continue
            progress = clamp_progress(frame_idx / max(1, frame_count - 1))
            dense_keyframes.append({"progress": progress, "bid": price, "ask": price, "created": created})
            created += 1
        if not dense_keyframes:
            dense_keyframes = [
                {"progress": progress_open, "bid": open_sample["price"], "ask": open_sample["price"], "created": 1},
                {"progress": progress_close, "bid": close_sample["price"], "ask": close_sample["price"], "created": 2},
            ]
        keyframes = normalize_price_keyframes(dense_keyframes)
        symbol = canonical_symbol(self.symbol_var.get())
        auto_lot = AUTO_EXTREME_BTC_LOT if symbol == "BTCUSD" else AUTO_EXTREME_DEFAULT_LOT
        item = OverlayItem(
            item_id=self.next_item_id,
            side=safe_side(side),
            symbol=symbol,
            lot=auto_lot,
            calc_mode=self.calc_mode_var.get().strip() or "合约量",
            contract_size=self.contract_size_var.get().strip() or "1",
            tick_size=self.tick_size_var.get().strip() or "1",
            tick_value=self.tick_value_var.get().strip() or "1",
            chart_price_top=chart_top_price,
            chart_price_bottom=chart_bottom_price,
            order_price_text=format_visible_price(open_sample["price"]),
            current_price_start=format_visible_price(open_sample["price"]),
            current_price_end=format_visible_price(close_sample["price"]),
            bid_price_start=format_visible_price(open_sample["price"]),
            bid_price_end=format_visible_price(close_sample["price"]),
            ask_price_start=format_visible_price(open_sample["price"]),
            ask_price_end=format_visible_price(close_sample["price"]),
            line_start_time=f"{open_sample['sec']:.6f}",
            line_end_time=f"{close_sample['sec']:.6f}",
            price_keyframes=keyframes,
            amount=self.amount_var.get().strip() or "0.00",
            end_amount=self.end_amount_var.get().strip() or self.amount_var.get().strip() or "0.00",
            currency=self.currency_var.get().strip() or "USD",
            y_norm=safe_y_norm(y_norm),
        )
        item._locked_order_price = format_visible_price(open_sample["price"])
        item._locked_order_price_internal = format_internal_price(open_sample["price"])
        return item

    def scan_quote_keyframes(self):
        if self.is_scanning_quotes:
            self.status_var.set("正在扫描报价，请等待或点击取消扫描。")
            return False
        if not self.video_path:
            self.status_var.set("请先导入视频。")
            return False
        interval = parse_positive_float(self.scan_interval_var.get())
        if interval is None:
            self.status_var.set("扫描间隔必须是正数，例如 0.5。")
            return False
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.status_var.set("无法重新打开视频，不能扫描报价。")
            return False
        self.stop_playback()
        self.is_scanning_quotes = True
        self.scan_cancel_requested = False

        def on_progress(done, total, attempts, found):
            if done == 1 or done == total or done % 20 == 0:
                percent = (done / total * 100.0) if total else 0.0
                self.status_var.set(f"正在扫描报价 {done}/{total}（{percent:.1f}%），已识别 {found} 个关键帧。")
                if not self.pump_ui_events():
                    self.scan_cancel_requested = True

        keyframes = []
        attempts = 0
        cancelled = False
        blocked_before_scan = False
        try:
            metadata = capture_metadata(cap, fallback_fps=self.fps, fallback_frame_count=self.frame_count)
            fps = metadata["fps"]
            frame_count = metadata["frame_count"]
            duration_sec = metadata["duration_sec"] or self.duration_sec
            start_sec, end_sec = self.export_time_range(duration_sec)
            target_count = scan_target_frame_count(start_sec, end_sec, interval, fps, frame_count)
            estimated_reads = estimated_quote_scan_reads(target_count, frame_count)
            if target_count > MAX_QUOTE_SCAN_TARGETS:
                min_interval = max(interval, (end_sec - start_sec) / max(1, MAX_QUOTE_SCAN_TARGETS - 1))
                self.status_var.set(
                    f"预计要扫描 {target_count} 个时间点，最多读取约 {estimated_reads} 帧，太多了；"
                    f"请把扫描间隔调到 {min_interval:.2f} 秒以上，或缩短导出范围。"
                )
                blocked_before_scan = True
            else:
                self.status_var.set(f"预计扫描 {target_count} 个时间点，最多读取约 {estimated_reads} 帧，开始识别报价...")
                if not self.pump_ui_events():
                    self.scan_cancel_requested = True
                keyframes, attempts, cancelled = scan_quote_keyframes_from_capture(
                    cap,
                    frame_count,
                    fps,
                    start_sec,
                    end_sec,
                    interval,
                    duration_sec,
                    should_cancel=lambda: self.scan_cancel_requested,
                    on_progress=on_progress,
                )
        finally:
            cap.release()
            self.is_scanning_quotes = False
        if blocked_before_scan:
            self._close_after_task_if_requested()
            return False
        if cancelled:
            self.scan_cancel_requested = False
            self.status_var.set(f"扫描已取消，已扫描 {attempts} 帧，未覆盖原有关键帧。")
            self._close_after_task_if_requested()
            return False
        if not keyframes:
            self.status_var.set(f"已扫描 {attempts} 帧，但没有识别到可用报价；请调小间隔或手动记录关键帧。")
            self._close_after_task_if_requested()
            return False
        base_created = self.next_price_keyframe_id
        adjusted = []
        for idx, keyframe in enumerate(keyframes):
            item = dict(keyframe)
            item["created"] = base_created + idx
            adjusted.append(item)
        self.next_price_keyframe_id = base_created + len(adjusted)
        self.price_keyframes = self.sanitize_price_keyframes_for_symbol(adjusted)
        if not self.price_keyframes:
            self.status_var.set("扫描到的报价都没有通过稳定性检查；请调小扫描间隔或手动记录关键帧。")
            self._close_after_task_if_requested()
            return False
        self.refresh_price_keyframes_label()
        self.sync_keyframes_to_all()
        first = self.price_keyframes[0]
        last = self.price_keyframes[-1]
        self.bid_price_start_var.set(f"{first['bid']:.2f}")
        self.ask_price_start_var.set(f"{first['ask']:.2f}")
        self.bid_price_end_var.set(f"{last['bid']:.2f}")
        self.ask_price_end_var.set(f"{last['ask']:.2f}")
        self.apply_form()
        self.status_var.set(f"已扫描 {attempts} 帧，生成 {len(self.price_keyframes)} 个报价关键帧。")
        self._close_after_task_if_requested()
        return True

    def cancel_quote_scan(self):
        if not self.is_scanning_quotes:
            self.status_var.set("当前没有正在扫描的任务。")
            return
        self.scan_cancel_requested = True
        self.status_var.set("正在请求取消扫描...")

    def sync_keyframes_to_all(self):
        for item in self.items:
            item.price_keyframes = list(self.price_keyframes)
        self.refresh_selected_label()
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()

    def on_order_kind_change(self, _event=None):
        if self._syncing_form:
            return
        order_kind = safe_order_kind(self.order_kind_var.get())
        if order_kind == ORDER_KIND_BUY_LIMIT:
            self.side_var.set("BUY")
        elif order_kind == ORDER_KIND_SELL_LIMIT:
            self.side_var.set("SELL")
        self.apply_form()

    def sanitize_price_keyframes_for_symbol(self, keyframes):
        symbol = canonical_symbol(self.symbol_var.get())
        sanitized = []
        last_bid = None
        last_ask = None
        for keyframe in normalize_price_keyframes(keyframes):
            bid = normalize_price_to_symbol_scale(keyframe.get("bid"), symbol, previous=last_bid)
            ask = normalize_price_to_symbol_scale(keyframe.get("ask"), symbol, previous=last_ask)
            if last_bid is not None and bid is not None and stable_market_price(last_bid, bid) != bid:
                bid = None
            if last_ask is not None and ask is not None and stable_market_price(last_ask, ask) != ask:
                ask = None
            if bid is None and ask is not None:
                bid = ask
            if ask is None and bid is not None:
                ask = bid
            if bid is None and ask is None:
                continue
            sanitized.append(
                {
                    "progress": keyframe["progress"],
                    "bid": bid,
                    "ask": ask,
                    "created": keyframe.get("created", len(sanitized) + 1),
                }
            )
            last_bid = bid if bid is not None else last_bid
            last_ask = ask if ask is not None else last_ask
        return normalize_price_keyframes(sanitized)

    def fill_missing_item_keyframes_from_global(self, refresh=True):
        keyframes = normalize_price_keyframes(self.price_keyframes)
        if not keyframes or not self.items:
            return 0
        changed = 0
        for item in self.items:
            if not normalize_price_keyframes(getattr(item, "price_keyframes", [])):
                item.price_keyframes = [dict(keyframe) for keyframe in keyframes]
                changed += 1
        if changed and refresh:
            self.refresh_selected_label()
            self.refresh_calc_check()
            self.refresh_line_list()
        return changed

    def refresh_selected_label(self):
        if not hasattr(self, "selected_label"):
            return
        item = self._get_item(self.selected_id)
        if item is None:
            self.selected_label.configure(text="未选中")
            return
        self.selected_label.configure(text=item.label(self.display_progress_for_item(item)))

    def refresh_price_keyframes_label(self):
        if not hasattr(self, "price_keyframes_var"):
            return
        count = len(self.price_keyframes)
        if count == 0:
            self.price_keyframes_var.set("价格关键帧：0")
            return
        last = max(self.price_keyframes, key=lambda item: item.get("created", 0))
        last_time = self.format_time(last["progress"] * self.duration_sec) if self.duration_sec > 0 else f"{last['progress']:.3f}"
        parts = []
        if last.get("bid") is not None:
            parts.append(f"Bid {last['bid']:.2f}")
        if last.get("ask") is not None:
            parts.append(f"Ask {last['ask']:.2f}")
        self.price_keyframes_var.set(f"价格关键帧：{count}  最近 {last_time}  {' / '.join(parts)}")

    def add_price_keyframe(self):
        progress = self.current_progress()
        bid = parse_float(self.bid_price_start_var.get())
        ask = parse_float(self.ask_price_start_var.get())
        if bid is None and ask is None:
            self.status_var.set("请先填写当前 Bid 或当前 Ask。")
            return
        self.price_keyframes = [
            item for item in self.price_keyframes if abs(item["progress"] - progress) > 0.0005
        ]
        created = self.next_price_keyframe_id
        self.next_price_keyframe_id += 1
        self.price_keyframes.append({"progress": progress, "bid": bid, "ask": ask, "created": created})
        self.price_keyframes = normalize_price_keyframes(self.price_keyframes)
        self.refresh_price_keyframes_label()
        self.sync_keyframes_to_all()
        parts = []
        if bid is not None:
            parts.append(f"Bid {bid:.2f}")
        if ask is not None:
            parts.append(f"Ask {ask:.2f}")
        self.status_var.set(f"已记录当前价格：{self.format_time(self.current_time_sec())}  {' / '.join(parts)}")

    def clear_price_keyframes(self):
        self.price_keyframes = []
        self.refresh_price_keyframes_label()
        self.sync_keyframes_to_all()
        self.status_var.set("价格关键帧已清空。")

    def delete_last_price_keyframe(self):
        if not self.price_keyframes:
            self.status_var.set("当前没有价格关键帧。")
            return
        newest_created = max(item.get("created", 0) for item in self.price_keyframes)
        remove_index = next(
            (idx for idx, item in enumerate(self.price_keyframes) if item.get("created", 0) == newest_created),
            len(self.price_keyframes) - 1,
        )
        removed = self.price_keyframes.pop(remove_index)
        self.refresh_price_keyframes_label()
        self.sync_keyframes_to_all()
        removed_time = self.format_time(removed["progress"] * self.duration_sec) if self.duration_sec > 0 else f"{removed['progress']:.3f}"
        self.status_var.set(f"已删除最近价格关键帧：{removed_time}")

    def on_canvas_double_click(self, event):
        if self.current_frame_bgr is None:
            return
        rect = self._chart_display_rect()
        if not self._point_in_rect(event.x, event.y, rect):
            return
        y_norm = self._event_to_norm_y(event.y)
        order_kind = safe_order_kind(self.order_kind_var.get())
        side = safe_side(self.side_var.get())
        if order_kind == ORDER_KIND_BUY_LIMIT:
            side = "BUY"
        elif order_kind == ORDER_KIND_SELL_LIMIT:
            side = "SELL"
        self._create_item(side, y_norm, use_form_order_price=False, order_kind=order_kind)

    def on_canvas_right_double_click(self, event):
        item = self._pick_item(event.x, event.y)
        if item is None:
            return
        removed_id = item.item_id
        self.items = [line for line in self.items if line.item_id != removed_id]
        if self.selected_id == removed_id:
            self.selected_id = None
            self.selected_label.configure(text="未选中")
        self.dragging_id = None
        self.refresh_selected_label()
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()
        self.status_var.set(f"已删除第 {removed_id} 根虚线。")

    def on_canvas_press(self, event):
        item = self._pick_item(event.x, event.y)
        if item is None:
            self.selected_id = None
            self.selected_label.configure(text="未选中")
            self.refresh_calc_check()
            self.redraw()
            return
        self.dragging_id = item.item_id
        self.select_item(item.item_id)

    def on_canvas_drag(self, event):
        if self.dragging_id is None:
            return
        item = self._get_item(self.dragging_id)
        if item is None:
            return
        item.y_norm = safe_y_norm(self._event_to_norm_y(event.y))
        item.sync_order_price_from_y()
        item._screen_y_locked = True
        item._visual_order_price_preferred = True
        item._visual_order_price_pending = True
        for attr in ("_visual_order_price_internal", "_locked_order_price", "_locked_order_price_internal"):
            if hasattr(item, attr):
                delattr(item, attr)
        item = self._get_item(self.dragging_id)
        if item is None:
            return
        if item.item_id == self.selected_id:
            self._syncing_form = True
            try:
                self.order_price_var.set(item.order_price_text)
            finally:
                self._syncing_form = False
            self.refresh_selected_label()
        self._drag_calc_check_counter += 1
        self.refresh_calc_check()
        self.refresh_line_list()
        self.redraw()

    def on_canvas_release(self, _event):
        self._drag_calc_check_counter = 0
        self.refresh_selected_label()
        self.refresh_calc_check()
        self.refresh_line_list()
        self.dragging_id = None

    def _pick_item(self, x, y):
        if self.current_frame_bgr is None:
            return None
        left, top, width, height = self._chart_display_rect()
        if height <= 0 or not self._point_in_rect(x, y, (left, top, width, height)):
            return None
        best = None
        best_dist = 20
        for item in self.items:
            if not item.active_at_time(self.current_time_sec(), self.duration_sec):
                continue
            iy = top + safe_y_norm(item.y_norm) * height
            dist = abs(y - iy)
            if dist < best_dist:
                best = item
                best_dist = dist
        return best

    def _event_to_norm_y(self, y):
        left, top, width, height = self._chart_display_rect()
        if height <= 1:
            return 0.5
        return max(0.0, min(1.0, (y - top) / height))

    def _point_in_rect(self, x, y, rect):
        left, top, width, height = rect
        return left <= x <= left + width and top <= y <= top + height

    def _chart_display_rect(self):
        left, top, width, height = self.display_rect
        cl, ct, cr, cb = self.chart_bounds_norm
        raw_left = left + int(round(width * cl))
        raw_top = top + int(round(height * ct))
        raw_right = left + int(round(width * cr))
        raw_bottom = top + int(round(height * cb))
        chart_left, chart_right = sorted((raw_left, raw_right))
        chart_top, chart_bottom = sorted((raw_top, raw_bottom))
        chart_left = max(left, min(left + width - 1, chart_left))
        chart_right = max(chart_left + 1, min(left + width, chart_right))
        chart_top = max(top, min(top + height - 1, chart_top))
        chart_bottom = max(chart_top + 1, min(top + height, chart_bottom))
        return (
            chart_left,
            chart_top,
            max(1, chart_right - chart_left),
            max(1, chart_bottom - chart_top),
        )

    def _chart_frame_rect(self, frame):
        h, w = frame.shape[:2]
        cl, ct, cr, cb = self.chart_bounds_norm
        raw_x1 = int(round(w * cl))
        raw_y1 = int(round(h * ct))
        raw_x2 = int(round(w * cr))
        raw_y2 = int(round(h * cb))
        x1, x2 = sorted((raw_x1, raw_x2))
        y1, y2 = sorted((raw_y1, raw_y2))
        left = max(0, min(w - 2, x1))
        top = max(0, min(h - 2, y1))
        right = max(left + 1, min(w - 1, x2))
        bottom = max(top + 1, min(h - 1, y2))
        return (
            left,
            top,
            right,
            bottom,
        )

    def _detect_chart_bounds(self, frame):
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return (CHART_LEFT_NORM, CHART_TOP_NORM, CHART_RIGHT_NORM, CHART_BOTTOM_NORM)
        right = CHART_RIGHT_NORM
        max_right = CHART_RIGHT_NORM
        axis_left = price_axis_left_for_line(frame)
        # A chart-internal candle/grid edge is occasionally returned as a
        # separator on dark SP500 clips.  The MT5 price axis lives in the
        # right-side band; accepting an interior x makes all lines too short
        # and pulls the right price box back into the chart.
        if axis_left is not None and not int(round(w * 0.78)) <= int(axis_left) <= int(round(w * 0.90)):
            axis_left = None
        if axis_left is not None:
            max_right = axis_left / w
            right = max_right
        if axis_left is None:
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                y1 = int(h * 0.12)
                y2 = int(h * 0.92)
                x1 = int(w * 0.72)
                x2 = int(w * 0.90)
                roi = gray[y1:y2, x1:x2]
                if roi.size:
                    sobel = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
                    strength = np.mean(np.abs(sobel), axis=0)
                    best_x = int(np.argmax(strength)) + x1
                    best_strength = float(np.max(strength))
                    if best_strength > 40 and int(w * 0.78) <= best_x <= int(w * 0.88):
                        right = min(best_x / w, max_right)
            except Exception:
                pass
        lower_bound = 0.60 if axis_left is not None else 0.70
        upper_bound = 0.98 if axis_left is not None else 0.88
        right = max(lower_bound, min(upper_bound, right))
        top = CHART_TOP_NORM
        bottom = CHART_BOTTOM_NORM
        vertical_bounds = self._detect_chart_vertical_frame_bounds(frame, int(round(right * w)))
        if vertical_bounds is not None:
            top_px, bottom_px = vertical_bounds
            top = top_px / max(1, h)
            bottom = bottom_px / max(1, h)
        return (CHART_LEFT_NORM, top, right, bottom)

    @staticmethod
    def _detect_chart_vertical_frame_bounds(frame, chart_right):
        """Find the source chart's horizontal white frame without using candles.

        The MT5 chart and bottom time-axis are separated by a full-width frame
        edge.  Fixed 0.90-height bounds include the time axis on 1080x2400
        emulator recordings, so order/TP labels can leak into that lower panel.
        Require an edge spanning almost the entire chart and use the last one
        near the expected lower frame; live-price lines are above it.
        """
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        x2 = max(32, min(w, int(chart_right)))
        if h < 100 or x2 < 32:
            return None
        try:
            gray = cv2.cvtColor(frame[:, :x2], cv2.COLOR_BGR2GRAY)
            delta = np.abs(np.diff(gray.astype(np.int16), axis=0))
            coverage = np.mean(delta > 20, axis=1)
            median_delta = np.median(delta, axis=1)
        except Exception:
            return None

        def candidates(start_norm, end_norm, min_coverage, min_median):
            start = max(0, int(round(h * start_norm)))
            end = min(h - 2, int(round(h * end_norm)))
            return [
                y for y in range(start, end + 1)
                if coverage[y] >= min_coverage and median_delta[y] >= min_median
            ]

        top_edges = candidates(0.07, 0.18, 0.90, 30)
        bottom_edges = candidates(0.80, 0.89, 0.90, 30)
        if not top_edges or not bottom_edges:
            return None
        # Preserve the inner drawable area; never let overlay pixels land on
        # the source's white border itself.
        top = min(top_edges) + 5
        bottom = max(bottom_edges) - 2
        if bottom - top < max(80, int(round(h * 0.25))):
            return None
        return (top, bottom)

    def _get_item(self, item_id):
        for item in self.items:
            if item.item_id == item_id:
                return item
        return None

    def redraw(self):
        self.canvas.delete("all")
        width = max(1, self.canvas.winfo_width())
        height = max(1, self.canvas.winfo_height())
        self._draw_background_grid(width, height)

        if self.current_frame_bgr is None:
            self.display_rect = (18, 18, width - 36, height - 36)
            self.canvas.create_rectangle(
                18, 18, width - 18, height - 18, outline="#314055", width=1
            )
            self.canvas.create_text(
                width // 2,
                height // 2 - 12,
                text="请先导入视频。",
                fill="#94a3b8",
                font=("Segoe UI", 15),
            )
            self.canvas.create_text(
                width // 2,
                height // 2 + 18,
                text="导入后，在画面中双击即可放置 BUY / SELL 虚线。",
                fill="#64748b",
                font=("Segoe UI", 10),
            )
            return

        frame_rgb = cv2.cvtColor(self.current_frame_bgr, cv2.COLOR_BGR2RGB)
        frame = Image.fromarray(frame_rgb)
        frame_w, frame_h = frame.size
        scale = min(width / frame_w, height / frame_h)
        disp_w = max(1, int(frame_w * scale))
        disp_h = max(1, int(frame_h * scale))
        left = (width - disp_w) // 2
        top = (height - disp_h) // 2
        self.display_rect = (left, top, disp_w, disp_h)

        resized = frame.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        self.current_frame_tk = ImageTk.PhotoImage(resized)
        self.canvas.create_image(left, top, image=self.current_frame_tk, anchor="nw")
        self.canvas.create_rectangle(left, top, left + disp_w, top + disp_h, outline="#314055", width=1)

        self._draw_all_canvas_overlays()

    def _draw_background_grid(self, width, height):
        step = 48
        for x in range(0, width, step):
            self.canvas.create_line(x, 0, x, height, fill=DEFAULT_GRID, width=1)
        for y in range(0, height, step):
            self.canvas.create_line(0, y, width, y, fill=DEFAULT_GRID, width=1)

    def _draw_all_canvas_overlays(self):
        left, top, width, height = self._chart_display_rect()
        if width <= 0 or height <= 0:
            return
        font_size = self.preview_font_size()
        label_height = font_size + 5
        visible_items = [
            item
            for item in self.items
            if item.active_at_time(self.current_time_sec(), self.duration_sec)
            and getattr(item, "_axis_visible", True)
        ]
        style = self.visual_style()
        preview_margin = max(1, style["line_thickness"])
        line_ys = [
            max(top + preview_margin, min(top + height - preview_margin, int(round(top + safe_y_norm(item.y_norm) * height))))
            for item in visible_items
        ]
        label_tops = mt5_label_tops(line_ys, top, top + height, label_height, PREVIEW_LABEL_VERTICAL_MARGIN, MT5_LABEL_LINE_GAP)
        for item, y, label_y in zip(visible_items, line_ys, label_tops):
            if self.show_order_price_tag() and order_price_tag_text(item):
                tag_h = max(12, int(round(self.display_rect[3] * ORDER_PRICE_TAG_HEIGHT_NORM)))
                if not fits_order_group(y, top, top+height, tag_h, label_height):
                    continue
            progress = self.display_progress_for_item(item)
            self._draw_overlay_on_canvas(item, y, int(label_y), progress, font_size)
        self._draw_total_pnl_badge_on_canvas(self.active_items_for_time(self.current_time_sec(), self.duration_sec))

    def show_bottom_pnl_badge(self):
        var = getattr(self, "show_bottom_pnl_badge_var", None)
        if var is None:
            return bool(BOTTOM_PNL_BADGE_DEFAULT_ENABLED)
        try:
            return bool(var.get())
        except Exception:
            return bool(BOTTOM_PNL_BADGE_DEFAULT_ENABLED)

    def show_order_price_tag(self):
        var = getattr(self, "show_order_price_tag_var", None)
        if var is None:
            return bool(ORDER_PRICE_TAG_DEFAULT_ENABLED)
        try:
            return bool(var.get())
        except Exception:
            return bool(ORDER_PRICE_TAG_DEFAULT_ENABLED)

    def _layout_bool(self, value, default):
        if value is None:
            return bool(default)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on", "y", "开启", "打开", "显示"):
            return True
        if text in ("0", "false", "no", "off", "n", "关闭", "隐藏", "不显示"):
            return False
        return bool(default)

    def visual_style(self):
        return VISUAL_STYLE_PRESETS.get(self.visual_style_var.get(), VISUAL_STYLE_PRESETS["MT5 原版"])

    def item_side_color(self, item):
        style = self.visual_style()
        return style["buy_color"] if safe_side(item.side) == "BUY" else style["sell_color"]

    def is_pending_order_at_progress(self, item, progress=0.0):
        try:
            return bool(item.is_pending_at_progress(progress))
        except Exception:
            return False

    def item_line_color(self, item, progress=0.0):
        if self.is_pending_order_at_progress(item, progress):
            return PENDING_ORDER_COLOR
        return self.item_side_color(item)

    def item_label_color(self, item, progress=0.0):
        if self.is_pending_order_at_progress(item, progress):
            return PENDING_ORDER_TEXT_COLOR
        return self.item_side_color(item)

    def item_amount_color(self, item, progress=0.0):
        style = self.visual_style()
        if not item.can_calculate_profit(progress):
            return "#f59e0b"
        value = item.current_amount_value(progress)
        if value < 0:
            return style["loss_color"]
        return style["profit_color"]

    def visible_items_for_time(self, seconds, duration_sec=None):
        duration_sec = self.duration_sec if duration_sec is None else duration_sec
        return [
            item
            for item in self.items
            if item.active_at_time(seconds, duration_sec)
            and getattr(item, "_axis_visible", True)
        ]

    def active_items_for_time(self, seconds, duration_sec=None):
        duration_sec = self.duration_sec if duration_sec is None else duration_sec
        return [
            item
            for item in self.items
            if item.active_at_time(seconds, duration_sec)
        ]

    def active_items_have_price_keyframes(self, seconds, duration_sec=None):
        active_items = self.active_items_for_time(seconds, duration_sec)
        if not active_items:
            return True
        return all(normalize_price_keyframes(getattr(item, "price_keyframes", [])) for item in active_items)

    def total_profit_value(self, items, progress_lookup):
        total = 0.0
        found = False
        for item in items:
            progress = progress_lookup(item)
            if not item.can_calculate_profit(progress):
                continue
            value = item.current_amount_value(progress)
            if value is None or not math.isfinite(value):
                continue
            total += value
            found = True
        return total if found else None

    def bottom_pnl_badge_style(self, total_value):
        value = parse_float(total_value, 0.0) or 0.0
        if value < 0:
            return BOTTOM_PNL_BADGE_NEG_BG, BOTTOM_PNL_BADGE_NEG_TEXT
        return BOTTOM_PNL_BADGE_POS_BG, BOTTOM_PNL_BADGE_POS_TEXT

    def _draw_total_pnl_badge_on_canvas(self, visible_items):
        if not self.show_bottom_pnl_badge():
            return
        if not visible_items:
            return
        total_value = self.total_profit_value(visible_items, self.display_progress_for_item)
        if total_value is None:
            return
        text = format_compact_money(total_value)
        left, top, width, height = self.display_rect
        if width <= 1 or height <= 1:
            return
        chart_left, chart_top, chart_width, chart_height = self._chart_display_rect()
        font_size = max(
            BOTTOM_PNL_BADGE_MIN_FONT,
            min(BOTTOM_PNL_BADGE_MAX_FONT, int(round(chart_width * BOTTOM_PNL_BADGE_PREVIEW_FONT_SCALE))),
        )
        font = tkfont.Font(family="Avenir Condensed DemiBold", size=font_size, weight="bold")
        text_width = max(1, font.measure(text))
        badge_w = max(
            int(round(chart_width * BOTTOM_PNL_BADGE_MIN_WIDTH_NORM)),
            int(round(chart_width * BOTTOM_PNL_BADGE_WIDTH_NORM)),
            text_width + int(round(chart_width * BOTTOM_PNL_BADGE_TEXT_WIDTH_PAD_NORM)),
        )
        badge_h = max(18, int(round(height * BOTTOM_PNL_BADGE_HEIGHT_NORM)))
        center_x = left + width // 2
        center_y = top + int(round(height * BOTTOM_PNL_BADGE_Y_NORM))
        x1 = int(round(center_x - badge_w / 2))
        y1 = int(round(center_y - badge_h / 2))
        x2 = x1 + badge_w
        y2 = y1 + badge_h
        radius = max(10, badge_h // 2)
        bg, fg = self.bottom_pnl_badge_style(total_value)
        if BOTTOM_PNL_BADGE_HIDE_CENTER_LABEL:
            self.canvas.create_rectangle(x1 + radius, y1, x2 - radius, y2, fill="#000000", outline="#000000")
            self.canvas.create_oval(x1, y1, x1 + radius * 2, y2, fill="#000000", outline="#000000")
            self.canvas.create_oval(x2 - radius * 2, y1, x2, y2, fill="#000000", outline="#000000")
        self.canvas.create_rectangle(x1 + radius, y1, x2 - radius, y2, fill=bg, outline=bg)
        self.canvas.create_oval(x1, y1, x1 + radius * 2, y2, fill=bg, outline=bg)
        self.canvas.create_oval(x2 - radius * 2, y1, x2, y2, fill=bg, outline=bg)
        self.canvas.create_text(center_x, center_y + BOTTOM_PNL_BADGE_TEXT_Y_OFFSET, text=text, fill=fg, font=font)

    def _draw_overlay_on_canvas(self, item, y, label_y, progress=0.0, font_size=None):
        left, top, width, height = self._chart_display_rect()
        if width <= 0 or height <= 0:
            return
        style = self.visual_style()
        pending = self.is_pending_order_at_progress(item, progress)
        color = self.item_line_color(item, progress)
        chart_right = self._preview_line_right_x(left + width)
        line_left, line_right = overlay_line_draw_bounds_x(left, chart_right)
        self._draw_dashed_line(line_left, y, line_right, y, color, style["line_thickness"], style["line_dash"])
        self._draw_order_price_tag_canvas(item, y, pending=pending)

        label_x = label_x_inside_chart(left, chart_right)
        self._draw_text_segments(label_x, label_y, item, progress, font_size, max(40, chart_right - label_x - 8))

        if item.item_id == self.selected_id:
            self.canvas.create_oval(label_x - 8, y - 3, label_x - 2, y + 3, fill=color, outline=color)

    def _preview_line_right_x(self, fallback_right):
        if self.current_frame_bgr is None:
            return fallback_right
        axis_left = self._stable_axis_left_for_frame(self.current_frame_bgr, lock_existing=bool(self.items))
        if axis_left is None:
            return fallback_right
        disp_left, _disp_top, disp_w, _disp_h = self.display_rect
        frame_w = self.current_frame_bgr.shape[1]
        if frame_w <= 0 or disp_w <= 0:
            return fallback_right
        mapped = disp_left + axis_left * disp_w / frame_w
        return detected_axis_line_right_x(fallback_right, mapped, disp_left, disp_w)

    def _stable_axis_left_for_frame(self, frame, force=False, lock_existing=False):
        if frame is None or frame.size == 0:
            return None
        frame_w = frame.shape[1]
        previous = self._last_axis_left_for_line
        if self._last_axis_left_frame_width != frame_w:
            previous = None
            force = True
        if lock_existing and previous is not None and not force:
            return previous
        candidate = price_axis_left_for_line(frame)
        stable = stable_axis_left_for_line(previous, candidate, frame_w, force=force)
        if stable is not None:
            self._last_axis_left_for_line = stable
            self._last_axis_left_frame_width = frame_w
        return stable

    def preview_font_size(self):
        _left, _top, width, _height = self._chart_display_rect()
        return max(20, min(34, int(round(width * self.visual_style()["preview_font_scale"]))))

    def _draw_text_segments(self, x, y, item, progress=0.0, font_size=None, max_width=None):
        font_size = font_size or self.preview_font_size()
        if self.is_pending_order_at_progress(item, progress):
            text = pending_label_text(item)
            if max_width is not None:
                font_size = self.fit_preview_label_font_size(text, "", font_size, max_width)
            font = tkfont.Font(family=ORDER_LABEL_PREVIEW_FONT_FAMILY, size=font_size, weight=ORDER_LABEL_PREVIEW_FONT_WEIGHT)
            frame_w = max(1, self.current_frame_bgr.shape[1] if self.current_frame_bgr is not None else self.display_rect[2])
            tracking = PENDING_ORDER_LABEL_TRACKING_PX * max(0.25, self.display_rect[2] / frame_w)
            cursor_x = x + PENDING_ORDER_LABEL_LEFT_OFFSET_PX
            for index, char in enumerate(text):
                self.canvas.create_text(cursor_x, y - 1, text=char, anchor="nw", fill=PENDING_ORDER_TEXT_COLOR, font=font)
                cursor_x += font.measure(char)
                if index + 1 < len(text):
                    cursor_x += tracking
            return
        side_text = label_side_text(item.side, item.lot)
        side_advance_text = label_side_advance_text(item.side, item.lot)
        amount_text = item.amount_with_currency_text(progress)
        if max_width is not None:
            font_size = self.fit_preview_label_font_size(side_advance_text, amount_text, font_size, max_width)
        side_font = tkfont.Font(family=ORDER_LABEL_PREVIEW_FONT_FAMILY, size=font_size, weight=ORDER_LABEL_PREVIEW_FONT_WEIGHT)
        amount_font = tkfont.Font(family=ORDER_LABEL_PREVIEW_FONT_FAMILY, size=font_size, weight=ORDER_LABEL_PREVIEW_FONT_WEIGHT)
        side_w = side_font.measure(side_advance_text)
        self.canvas.create_text(x, y - 1, text=side_text, anchor="nw", fill=self.item_side_color(item), font=side_font)
        self.canvas.create_text(
            x + side_w,
            y - 1,
            text=amount_text,
            anchor="nw",
            fill=self.item_amount_color(item, progress),
            font=amount_font,
        )

    def fit_preview_label_font_size(self, side_text, amount_text, base_size, max_width):
        size = base_size
        while size > 14:
            side_font = tkfont.Font(family=ORDER_LABEL_PREVIEW_FONT_FAMILY, size=size, weight=ORDER_LABEL_PREVIEW_FONT_WEIGHT)
            amount_font = tkfont.Font(family=ORDER_LABEL_PREVIEW_FONT_FAMILY, size=size, weight=ORDER_LABEL_PREVIEW_FONT_WEIGHT)
            width = side_font.measure(side_text) + amount_font.measure(amount_text)
            if width <= max_width:
                break
            size -= 1
        return size

    def _draw_dashed_line(self, x1, y1, x2, y2, color, thickness, dash):
        thick = max(1, int(round(thickness)))
        top = int(round(y1)) - (thick - 1)
        bottom = top + thick - 1
        for seg_start, seg_end in horizontal_dash_segments(x1, x2, dash[0], dash[1]):
            self.canvas.create_rectangle(
                int(round(seg_start)),
                top,
                int(round(seg_end)),
                bottom,
                fill=color,
                outline=color,
            )

    def save_layout(self):
        path = filedialog.asksaveasfilename(
            title="保存虚线布局",
            defaultextension=".json",
            filetypes=[("JSON 文件", "*.json")],
            initialfile="mt5_video_overlay_layout.json",
        )
        if not path:
            return
        payload = self.layout_payload()
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.status_var.set(f"布局已保存：{os.path.basename(path)}")

    def layout_payload(self):
        if self.selected_id is not None:
            self.apply_form()
        normalized_keyframes = normalize_price_keyframes(self.price_keyframes)
        return {
            "video_path": self.video_path,
            "form": self.current_form_state(),
            "price_keyframes": [dict(item) for item in normalized_keyframes],
            "items": [asdict(item) for item in self.items],
        }

    def current_form_state(self):
        return {
            "side": self.side_var.get(),
            "order_kind": safe_order_kind(self.order_kind_var.get()),
            "symbol": self.symbol_var.get(),
            "lot": self.lot_var.get(),
            "calc_mode": self.calc_mode_var.get(),
            "contract_size": self.contract_size_var.get(),
            "tick_size": self.tick_size_var.get(),
            "tick_value": self.tick_value_var.get(),
            "chart_price_top": self.chart_price_top_var.get(),
            "chart_price_bottom": self.chart_price_bottom_var.get(),
            "order_price": self.order_price_var.get(),
            "current_price_start": self.current_price_start_var.get(),
            "current_price_end": self.current_price_end_var.get(),
            "bid_price_start": self.bid_price_start_var.get(),
            "bid_price_end": self.bid_price_end_var.get(),
            "ask_price_start": self.ask_price_start_var.get(),
            "ask_price_end": self.ask_price_end_var.get(),
            "line_start_time": self.line_start_time_var.get(),
            "line_end_time": self.line_end_time_var.get(),
            "currency": self.currency_var.get(),
            "export_start": self.export_start_var.get(),
            "export_end": self.export_end_var.get(),
            "preview_mode": self.preview_mode_var.get(),
            "visual_style": self.visual_style_var.get(),
            "show_bottom_pnl_badge": self.show_bottom_pnl_badge(),
            "show_order_price_tag": self.show_order_price_tag(),
        }

    def apply_form_state(self, form):
        if not isinstance(form, dict):
            return
        mapping = (
            ("side", self.side_var),
            ("order_kind", self.order_kind_var),
            ("symbol", self.symbol_var),
            ("lot", self.lot_var),
            ("calc_mode", self.calc_mode_var),
            ("contract_size", self.contract_size_var),
            ("tick_size", self.tick_size_var),
            ("tick_value", self.tick_value_var),
            ("chart_price_top", self.chart_price_top_var),
            ("chart_price_bottom", self.chart_price_bottom_var),
            ("order_price", self.order_price_var),
            ("current_price_start", self.current_price_start_var),
            ("current_price_end", self.current_price_end_var),
            ("bid_price_start", self.bid_price_start_var),
            ("bid_price_end", self.bid_price_end_var),
            ("ask_price_start", self.ask_price_start_var),
            ("ask_price_end", self.ask_price_end_var),
            ("line_start_time", self.line_start_time_var),
            ("line_end_time", self.line_end_time_var),
            ("currency", self.currency_var),
            ("export_start", self.export_start_var),
            ("export_end", self.export_end_var),
            ("preview_mode", self.preview_mode_var),
            ("visual_style", self.visual_style_var),
        )
        self._syncing_form = True
        try:
            for key, variable in mapping:
                if key in form:
                    if key == "order_kind":
                        variable.set(order_kind_display_name(form[key]))
                    else:
                        variable.set(str(form[key]))
            self._last_symbol_key = canonical_symbol(self.symbol_var.get())
            if "show_bottom_pnl_badge" in form:
                self.show_bottom_pnl_badge_var.set(
                    self._layout_bool(form.get("show_bottom_pnl_badge"), BOTTOM_PNL_BADGE_DEFAULT_ENABLED)
                )
            else:
                self.show_bottom_pnl_badge_var.set(bool(BOTTOM_PNL_BADGE_DEFAULT_ENABLED))
            if "show_order_price_tag" in form:
                self.show_order_price_tag_var.set(
                    self._layout_bool(form.get("show_order_price_tag"), ORDER_PRICE_TAG_DEFAULT_ENABLED)
                )
            else:
                self.show_order_price_tag_var.set(bool(ORDER_PRICE_TAG_DEFAULT_ENABLED))
            self.sync_symbol_note()
        finally:
            self._syncing_form = False

    def load_layout(self):
        path = filedialog.askopenfilename(
            title="读取虚线布局",
            filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            messagebox.showerror("读取失败", str(exc))
            return

        self.items = []
        self.selected_id = None
        self.dragging_id = None
        self.next_item_id = 1

        video_path = payload.get("video_path") or ""
        if video_path and os.path.exists(video_path):
            self._open_video(video_path)
        self.apply_form_state(payload.get("form"))
        self.price_keyframes = normalize_price_keyframes(payload.get("price_keyframes", []))
        self.next_price_keyframe_id = max((item.get("created", 0) for item in self.price_keyframes), default=0) + 1
        self.refresh_price_keyframes_label()

        used_item_ids = set()
        for raw in payload.get("items", []):
            try:
                item_id = safe_item_id(raw.get("item_id"), used_item_ids, self.next_item_id)
                item = OverlayItem(
                    item_id=item_id,
                    side=safe_side(raw.get("side")),
                    symbol=canonical_symbol(raw.get("symbol", "XAUUSD")),
                    lot=str(raw.get("lot", "0.01")),
                    calc_mode=str(raw.get("calc_mode", "合约量")),
                    contract_size=str(raw.get("contract_size", SYMBOL_PRESETS.get(canonical_symbol(raw.get("symbol", "XAUUSD")), {}).get("contract_size", "1"))),
                    tick_size=str(raw.get("tick_size", SYMBOL_PRESETS.get(canonical_symbol(raw.get("symbol", "XAUUSD")), {}).get("tick_size", "1"))),
                    tick_value=str(raw.get("tick_value", SYMBOL_PRESETS.get(canonical_symbol(raw.get("symbol", "XAUUSD")), {}).get("tick_value", "1"))),
                    chart_price_top=str(raw.get("chart_price_top", "")),
                    chart_price_bottom=str(raw.get("chart_price_bottom", "")),
                    order_price_text=str(raw.get("order_price_text", raw.get("order_price", ""))),
                    current_price_start=str(raw.get("current_price_start", "")),
                    current_price_end=str(raw.get("current_price_end", "")),
                    bid_price_start=str(raw.get("bid_price_start", raw.get("current_price_start", ""))),
                    bid_price_end=str(raw.get("bid_price_end", raw.get("current_price_end", ""))),
                    ask_price_start=str(raw.get("ask_price_start", raw.get("current_price_start", ""))),
                    ask_price_end=str(raw.get("ask_price_end", raw.get("current_price_end", ""))),
                    price_keyframes=normalize_price_keyframes(raw.get("price_keyframes", self.price_keyframes)),
                    line_start_time=str(raw.get("line_start_time", "0")),
                    line_end_time=str(raw.get("line_end_time", "")),
                    amount=str(raw.get("amount", "0.00")),
                    end_amount=str(raw.get("end_amount", raw.get("amount", "0.00"))),
                    currency=str(raw.get("currency", "USD")),
                    y_norm=safe_y_norm(raw.get("y_norm", 0.5)),
                    order_kind=safe_order_kind(raw.get("order_kind", ORDER_KIND_MARKET)),
                )
            except Exception:
                continue
            self.items.append(item)
            used_item_ids.add(item.item_id)
            self.next_item_id = max(self.next_item_id, item.item_id + 1)

        if not self.price_keyframes and self.items:
            self.price_keyframes = normalize_price_keyframes(self.items[0].price_keyframes)
            self.next_price_keyframe_id = max((item.get("created", 0) for item in self.price_keyframes), default=0) + 1
            self.refresh_price_keyframes_label()

        self.status_var.set(f"布局已读取：{os.path.basename(path)}")
        if self.items:
            self.select_item(self.items[0].item_id)
        else:
            self.selected_label.configure(text="未选中")
            self.sync_symbol_note()
            self.refresh_calc_check()
            self.refresh_line_list()
            self.redraw()

    def export_video(self):
        from export_job import run_export_job

        if self.is_exporting:
            self.status_var.set("正在导出中，请等待或点击取消导出。")
            return
        if self.capture is None or not self.video_path:
            messagebox.showinfo("导出", "请先导入视频。")
            return
        source = self.video_path
        directory = os.path.dirname(os.path.abspath(source))
        selected = filedialog.asksaveasfilename(
            title="导出带虚线的视频",
            defaultextension=".mp4",
            filetypes=[("MP4 视频", "*.mp4"), ("所有文件", "*.*")],
            initialfile="mt5_video_overlay_annotated.mp4",
            initialdir=directory if os.path.isdir(directory) else os.path.expanduser("~"),
        )
        if not selected:
            return
        save_path = os.path.abspath(normalize_export_path(selected))
        try:
            check_export_paths(source, save_path)
        except (ValueError, OSError) as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        # The save dialog only confirms overwriting the originally selected name.
        if not same_export_path(selected, save_path) and os.path.exists(save_path):
            if not messagebox.askyesno("确认覆盖", f"以下文件已存在，是否覆盖？\n{save_path}"):
                return

        self.stop_playback()
        self._last_axis_fit = None
        self._last_axis_left_for_line = None
        self._last_axis_left_frame_width = None
        self._reset_order_price_tag_axis_state()
        self._last_stable_current_price = None
        self._last_stable_bid = None
        self._last_stable_ask = None
        self.reset_smart_market_ocr()
        self._export_audit = None
        run_export_job(
            self, source, save_path, dialogs=messagebox,
            temp_path=export_temp_path, choose_encoder=choose_export_video_encoder,
            ffmpeg_writer=FFMpegVideoWriter, ocr_info=ocr_runtime_info,
            mux=mux_original_audio, finalize=finalize_export_file,
        )

    def _ensure_export_frame_size(self, frame, size):
        if frame is None:
            return frame
        expected_w, expected_h = size
        if expected_w <= 0 or expected_h <= 0:
            return frame
        h, w = frame.shape[:2]
        if (w, h) == (expected_w, expected_h):
            return frame
        return cv2.resize(frame, (expected_w, expected_h), interpolation=cv2.INTER_LINEAR)

    def prepare_export_item_activation_times(self, duration_sec=None):
        duration = parse_float(duration_sec, self.duration_sec) or self.duration_sec
        for item in self.items:
            if safe_order_kind(getattr(item, "order_kind", ORDER_KIND_MARKET)) in PENDING_ORDER_KINDS:
                if hasattr(item, "_auto_line_start_time"):
                    delattr(item, "_auto_line_start_time")
                continue
            try:
                auto_start = order_price_activation_time(item, duration)
            except Exception:
                auto_start = None
            if auto_start is None:
                if hasattr(item, "_auto_line_start_time"):
                    delattr(item, "_auto_line_start_time")
                continue
            manual_start = parse_time_value(getattr(item, "line_start_time", ""), 0.0)
            frame_tol = (1.0 / max(1.0, parse_float(getattr(self, "fps", 0.0), 0.0) or 0.0)) + 1e-6
            if manual_start <= auto_start and auto_start - manual_start <= frame_tol:
                auto_start = manual_start
            item._auto_line_start_time = auto_start

    def fill_missing_activation_keyframes_for_export(self, start_sec, end_sec, fps, frame_count, duration_sec=None):
        targets = [
            item
            for item in self.items
            if parse_float(item.order_price()) is not None
            and not normalize_price_keyframes(getattr(item, "price_keyframes", []))
        ]
        if not targets:
            return 0
        if not getattr(self, "video_path", ""):
            return 0
        interval = parse_positive_float(getattr(self, "scan_interval_var", None).get() if hasattr(self, "scan_interval_var") else None)
        interval = max(0.25, interval or 0.5)
        target_count = scan_target_frame_count(start_sec, end_sec, interval, fps, frame_count)
        if target_count > MAX_QUOTE_SCAN_TARGETS:
            interval = max(interval, (parse_float(end_sec, 0.0) - parse_float(start_sec, 0.0)) / max(1, MAX_QUOTE_SCAN_TARGETS - 1))
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return 0
        last_pump = 0.0
        def cancel_scan():
            nonlocal last_pump
            now = time.monotonic()
            if now-last_pump > .1:
                last_pump = now
                self.status_var.set("正在识别开仓触发点，可取消")
                if not self.pump_export_ui():
                    self.export_cancel_requested = True
            return self.export_cancel_requested
        try:
            keyframes, _attempts, cancelled = scan_quote_keyframes_from_capture(
                cap,
                frame_count,
                fps,
                start_sec,
                end_sec,
                interval,
                duration_sec,
                should_cancel=cancel_scan,
            )
        finally:
            cap.release()
        if cancelled or not keyframes:
            return 0
        keyframes = self.sanitize_price_keyframes_for_symbol(keyframes)
        if not keyframes:
            return 0
        for item in targets:
            item.price_keyframes = [dict(keyframe) for keyframe in keyframes]
        return len(keyframes)

    def _order_item_export_anchor_price(self, item):
        locked_visible, locked_internal = self.valid_locked_order_price(item)
        price = parse_float(locked_internal)
        if price is None:
            price = parse_float(locked_visible)
        if price is None:
            price = parse_float(item.order_price())
        return price

    def _stabilize_export_y_series(
        self,
        values,
        jump_hints=None,
        smooth_large_jumps=False,
        suppress_small_jitter=False,
    ):
        """Build an MT5-style order-line path from noisy per-frame axis OCR.

        MT5 does not animate an order line independently; it stores the order
        price and draws that price through the current frame's chart transform.
        Therefore real chart rescale/scroll jumps must be kept on the exact
        frame where they happen.  Only isolated OCR spikes are removed; missing
        OCR spans are filled by the nearest proven frame instead of temporal
        smoothing, so the line cannot lag behind the picture for several frames.
        """
        raw = np.asarray(values, dtype=np.float64)
        if raw.size == 0 or not np.any(np.isfinite(raw)):
            return raw
        if jump_hints is None:
            jump_hints = np.zeros(raw.shape, dtype=bool)
        else:
            jump_hints = np.asarray(jump_hints, dtype=bool)
            if jump_hints.shape != raw.shape:
                jump_hints = np.zeros(raw.shape, dtype=bool)
        data = raw.copy()
        threshold = max(4.0, float(ORDER_LINE_EXPORT_TRAJECTORY_OUTLIER_PX))

        valid_indices = np.flatnonzero(np.isfinite(data))
        cleaned = data.copy()
        # Reject only one-sample islands: y jumps far away and immediately
        # returns to the old neighborhood.  Multi-frame jumps are treated as
        # real MT5 chart movement and must not be eased.
        for pos in range(1, len(valid_indices) - 1):
            idx = int(valid_indices[pos])
            prev_idx = int(valid_indices[pos - 1])
            next_idx = int(valid_indices[pos + 1])
            if idx - prev_idx > 2 or next_idx - idx > 2:
                continue
            prev_y = float(data[prev_idx])
            y = float(data[idx])
            next_y = float(data[next_idx])
            if abs(prev_y - next_y) <= threshold and abs(y - prev_y) > threshold and abs(y - next_y) > threshold:
                cleaned[idx] = (prev_y + next_y) / 2.0
        data = cleaned

        valid_indices = np.flatnonzero(np.isfinite(data))
        if len(valid_indices) == 0:
            return data
        filled = data.copy()
        first = int(valid_indices[0])
        last = int(valid_indices[-1])
        filled[:first] = data[first]
        filled[last + 1 :] = data[last]
        max_linear_gap = max(0, int(ORDER_LINE_EXPORT_TRAJECTORY_MAX_INTERPOLATE_FRAMES))
        for left_pos, right_pos in zip(valid_indices[:-1], valid_indices[1:]):
            left_pos = int(left_pos)
            right_pos = int(right_pos)
            if right_pos <= left_pos + 1:
                continue
            gap = right_pos - left_pos - 1
            left_y = float(data[left_pos])
            right_y = float(data[right_pos])
            delta = right_y - left_y
            if abs(delta) <= threshold and gap <= max_linear_gap:
                for inner in range(left_pos + 1, right_pos):
                    t = (inner - left_pos) / float(right_pos - left_pos)
                    filled[inner] = left_y + delta * t
            else:
                gap_hints = np.flatnonzero(jump_hints[left_pos + 1 : right_pos])
                if gap_hints.size:
                    # If the green current-price tag visibly jumps inside the
                    # OCR-missing gap, the source chart has already relaid out
                    # even though the white price-axis numbers are blocked.
                    # Backfill from that exact visual jump frame so the order
                    # line does not sit at the old price coordinate and then
                    # snap several frames late when OCR recovers.
                    jump_pos = left_pos + 1 + int(gap_hints[0])
                    filled[left_pos + 1 : jump_pos] = left_y
                    filled[jump_pos:right_pos] = right_y
                else:
                    # Without visual evidence, keep the last proven coordinate
                    # through the gap and snap on the first verified frame.
                    filled[left_pos + 1 : right_pos] = left_y
        data = filled

        if smooth_large_jumps and data.size >= 2:
            transition_frames = max(
                1,
                int(ORDER_LINE_EXPORT_LARGE_JUMP_TRANSITION_FRAMES),
            )
            jump_threshold = max(
                18.0,
                float(ORDER_LINE_EXPORT_TRAJECTORY_OUTLIER_PX),
            )
            source = data.copy()
            for idx in range(1, source.size):
                previous_y = float(source[idx - 1])
                target_y = float(source[idx])
                delta = target_y - previous_y
                if abs(delta) <= jump_threshold:
                    continue
                span = min(
                    transition_frames,
                    source.size - idx,
                )
                for offset in range(span):
                    ratio = (offset + 1) / float(span)
                    data[idx + offset] = previous_y + delta * ratio

        if suppress_small_jitter and data.size >= 2:
            deadband = max(
                0.0,
                float(ORDER_LINE_EXPORT_SMALL_JITTER_DEADBAND_PX),
            )
            if deadband > 0:
                stable_y = float(data[0])
                for idx in range(1, data.size):
                    candidate_y = float(data[idx])
                    if abs(candidate_y - stable_y) <= deadband:
                        data[idx] = stable_y
                    else:
                        stable_y = candidate_y
                        data[idx] = stable_y

        smooth_radius = max(0, int(ORDER_LINE_EXPORT_TRAJECTORY_SMOOTH_RADIUS))
        if smooth_radius > 0 and data.size >= 3:
            data = zero_phase_smooth(data, radius=smooth_radius)
        # The renderer rounds to integer scanlines.  Quantize once here so the
        # same calculated price never toggles between two neighboring rows.
        return np.round(data).astype(np.float64)

    def _stabilize_export_live_price_series(self, values):
        """Clean current-price values while preserving per-frame tail motion."""
        data = np.asarray(values, dtype=np.float64)
        if data.size == 0 or not np.any(np.isfinite(data)):
            return data
        cleaned = data.copy()
        finite_indices = np.flatnonzero(np.isfinite(cleaned))
        preset = symbol_preset(self.symbol_var.get()) or {}
        step_hint = parse_positive_float(preset.get("price_step_hint"), 0.01) or 0.01
        for pos in finite_indices:
            idx = int(pos)
            if idx <= 0 or idx >= cleaned.size - 1:
                continue
            prev_v = parse_float(cleaned[idx - 1])
            cur_v = parse_float(cleaned[idx])
            next_v = parse_float(cleaned[idx + 1])
            if prev_v is None or cur_v is None or next_v is None:
                continue
            neighbour_delta = max(step_hint * 10.0, abs(prev_v) * 0.00025, 0.35)
            spike_delta = max(step_hint * 80.0, abs(prev_v) * 0.004, 8.0)
            if abs(prev_v - next_v) <= neighbour_delta and abs(cur_v - prev_v) >= spike_delta:
                cleaned[idx] = np.nan

        finite_indices = np.flatnonzero(np.isfinite(cleaned))
        if finite_indices.size == 0:
            return cleaned
        filled = cleaned.copy()
        first = int(finite_indices[0])
        last = int(finite_indices[-1])
        filled[:first] = cleaned[first]
        filled[last + 1 :] = cleaned[last]
        max_gap = max(0, int(ORDER_LINE_EXPORT_TRAJECTORY_MAX_INTERPOLATE_FRAMES))
        for left_pos, right_pos in zip(finite_indices[:-1], finite_indices[1:]):
            left_pos = int(left_pos)
            right_pos = int(right_pos)
            if right_pos <= left_pos + 1:
                continue
            gap = right_pos - left_pos - 1
            left_v = float(cleaned[left_pos])
            right_v = float(cleaned[right_pos])
            if gap <= max_gap:
                for inner in range(left_pos + 1, right_pos):
                    t = (inner - left_pos) / float(right_pos - left_pos)
                    filled[inner] = left_v + (right_v - left_v) * t
            else:
                filled[left_pos + 1 : right_pos] = left_v
        return filled

    def _prepare_export_order_line_trajectories(self, start_frame, export_frame_count, fps, frame_count):
        self._export_order_line_y_trajectories = {}
        self._export_live_price_trajectory = None
        self._export_trajectory_start_frame = int(start_frame)
        if not ORDER_LINE_EXPORT_TRAJECTORY_ENABLED:
            return 0
        if not getattr(self, "video_path", "") or export_frame_count <= 0:
            return 0
        targets = []
        for item in self.items:
            price = self._order_item_export_anchor_price(item)
            if price is not None:
                targets.append((item, price))
        if not targets:
            return 0

        raw_paths = {item.item_id: np.full(int(export_frame_count), np.nan, dtype=np.float64) for item, _price in targets}
        raw_live_prices = np.full(int(export_frame_count), np.nan, dtype=np.float64)
        gap_jump_hints = np.zeros(int(export_frame_count), dtype=bool)
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return 0
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
            previous_axis = None
            previous_axis_scale = None
            previous_live_price = None
            previous_tag_y = None
            in_visual_axis_gap = False
            axis_stride = max(1, int(ORDER_LINE_EXPORT_TRAJECTORY_AXIS_STRIDE_FRAMES))
            self._marker_mask = np.zeros(int(export_frame_count), dtype=bool)
            stopped = getattr(self, "stopped", lambda: False)
            for local_idx, frame, batch_axis in scan_batches(
                cap, int(export_frame_count), self.symbol_var.get(), stopped, axis_stride
            ):
                self.completed = local_idx + 1
                absolute_frame = int(start_frame) + local_idx
                seconds = absolute_frame / fps if fps and fps > 0 else None
                progress = (absolute_frame / max(1, frame_count - 1)) if frame_count > 1 else 0.0
                chart_top = int(round(frame.shape[0] * CHART_TOP_NORM))
                chart_bottom = int(round(frame.shape[0] * CHART_BOTTOM_NORM))
                try:
                    chart_left, chart_top, chart_right, chart_bottom = self._chart_frame_rect(frame)
                    axis_fit = previous_axis
                    anchor_axis_fit = None
                    anchor_axis_scale = None
                    current_axis_detected = False
                    if local_idx == 0 or local_idx % axis_stride == 0 or previous_axis is None:
                        detected_axis = batch_axis or fit_symbol_price_axis_from_right_ocr(
                            frame,
                            self.symbol_var.get(),
                        )
                        if detected_axis is None:
                            detected_axis = fit_price_axis_from_ocr(frame)
                        if detected_axis is not None and detected_axis.get("points") is not None:
                            if (
                                axis_fit_confidence(detected_axis) < ORDER_LINE_AXIS_MIN_CONFIDENCE
                                or not axis_fit_matches_symbol_price_range(
                                    detected_axis,
                                    self.symbol_var.get(),
                                    chart_top,
                                    chart_bottom,
                                )
                            ):
                                detected_axis = None
                        if detected_axis is not None:
                            # Keep the same-frame raw scale before applying
                            # temporal guards.  BTC clips often OCR the price
                            # axis with a missing magnitude digit, so the
                            # center/range guard may retain an older axis.
                            # For the current-tag anchored path we only need
                            # this frame's tick spacing; later we rescale that
                            # spacing against the visible green tag/keyframe.
                            anchor_axis_fit = detected_axis
                            anchor_axis_scale = parse_float(detected_axis.get("scale"))
                            detected_axis = self.guard_axis_fit_against_large_jump(previous_axis, detected_axis, chart_top, chart_bottom)
                            previous_axis = detected_axis
                            axis_fit = detected_axis
                            current_axis_detected = True
                            axis_scale = parse_float(detected_axis.get("scale"))
                            if axis_scale is not None and abs(axis_scale) > 1e-12:
                                previous_axis_scale = axis_scale
                except Exception:
                    axis_fit = None
                    anchor_axis_fit = None
                    anchor_axis_scale = None
                    current_axis_detected = False
                tag_box = None
                try:
                    tag_box = current_price_tag_box(frame)
                except Exception:
                    tag_box = None
                if tag_box is not None:
                    try:
                        _tag_x_for_jump, tag_y_for_jump, _tag_w_for_jump, tag_h_for_jump, _tag_area_for_jump = tag_box
                        current_tag_y = float(tag_y_for_jump) + float(tag_h_for_jump) * 0.25
                        if previous_tag_y is not None:
                            jump_px = abs(current_tag_y - previous_tag_y)
                            if jump_px >= max(1.0, float(ORDER_LINE_EXPORT_GAP_BACKFILL_TAG_JUMP_PX)):
                                gap_jump_hints[local_idx] = True
                        previous_tag_y = current_tag_y
                    except Exception:
                        pass
                if axis_fit is None:
                    axis_fit = previous_axis
                if current_axis_detected:
                    in_visual_axis_gap = False
                elif gap_jump_hints[local_idx]:
                    in_visual_axis_gap = True
                if tag_box is None and axis_fit is not None:
                    line_y = green_line_y(frame, chart_top, chart_bottom, chart_right)
                    if line_y is not None:
                        implied = price_from_axis_fit(axis_fit, line_y)
                        if implied is not None and self.price_inside_axis_view(frame, axis_fit, implied):
                            raw_live_prices[local_idx] = implied
                if tag_box is not None and axis_fit is not None:
                    try:
                        _tag_x, tag_y, _tag_w, tag_h, _tag_area = tag_box
                        # MT5 current-price tags reserve the upper part for
                        # the price and the lower part for the timer.  Use the
                        # price text baseline/center area, not the whole tag
                        # rectangle center; otherwise the PnL is consistently
                        # ~0.4-0.6 price units low and the amount tail appears
                        # detached from the visible tag.
                        raw_live = price_from_axis_fit(axis_fit, marker_center(tag_box, frame.shape[0]))
                    except Exception:
                        raw_live = None
                    marker = read_marker(frame, tag_box)
                    if marker is not None and raw_live is not None:
                        tolerance = max(.25, abs(axis_fit["scale"]) * tag_h * .27)
                        if abs(marker - raw_live) <= tolerance:
                            raw_live = marker
                            self._marker_mask[local_idx] = True
                    raw_live = normalize_price_to_symbol_scale(
                        raw_live, self.symbol_var.get(), previous=previous_live_price,
                    )
                    if raw_live is not None and self.price_inside_axis_view(frame, axis_fit, raw_live):
                        raw_live_prices[local_idx] = float(raw_live)
                        previous_live_price = float(raw_live)
                for item, price in targets:
                    if seconds is not None and not item.active_at_time(seconds, self.duration_sec):
                        continue
                    if in_visual_axis_gap and not current_axis_detected:
                        continue
                    y = None
                    # Preferred path: same as MT5's visual relation between
                    # the moving current-price tag and a fixed order price.
                    # It updates every frame without running full OCR every
                    # frame, while the sparse axis scale keeps price->pixel
                    # conversion calibrated.
                    live_price = None
                    if ORDER_LINE_EXPORT_TRAJECTORY_USE_CURRENT_TAG:
                        live_price = item._scan_quotes.quote("bid", progress)
                    if (
                        ORDER_LINE_EXPORT_TRAJECTORY_USE_CURRENT_TAG
                        and
                        tag_box is not None
                        and live_price is not None
                    ):
                        _tag_x, tag_y, _tag_w, tag_h, _tag_area = tag_box
                        green_price_y = float(tag_y) + float(tag_h) * 0.25
                        scale_basis = anchor_axis_scale
                        axis_for_anchor = anchor_axis_fit
                        if scale_basis is None or abs(scale_basis) <= 1e-12:
                            scale_basis = previous_axis_scale
                            axis_for_anchor = axis_fit
                        if scale_basis is None or abs(scale_basis) <= 1e-12:
                            scale_for_anchor = None
                        else:
                            scale_for_anchor = float(scale_basis)
                        try:
                            axis_live_at_tag = (
                                price_from_axis_fit(axis_for_anchor, green_price_y)
                                if axis_for_anchor is not None
                                else None
                            )
                            axis_live_at_tag = parse_float(axis_live_at_tag)
                            live_for_scale = parse_float(live_price)
                            if (
                                scale_for_anchor is not None
                                and
                                axis_live_at_tag is not None
                                and live_for_scale is not None
                                and abs(axis_live_at_tag) > 1e-9
                            ):
                                factor = live_for_scale / axis_live_at_tag
                                if math.isfinite(factor) and 0.01 <= abs(factor) <= 1000.0:
                                    scale_for_anchor = float(scale_basis) * factor
                        except Exception:
                            pass
                        if scale_for_anchor is not None and abs(scale_for_anchor) > 1e-12:
                            y = green_price_y + (float(price) - float(live_price)) / float(scale_for_anchor)
                    if y is None and axis_fit is not None:
                        y = y_from_axis_price(axis_fit, price)
                    if y is None or not math.isfinite(y):
                        continue
                    # Preserve out-of-chart prices so gap filling never pins them to an edge.
                    raw_paths[item.item_id][local_idx] = float(y)
        finally:
            cap.release()

        if stopped():
            return 0
        count = 0
        for item_id, raw in raw_paths.items():
            if not np.any(np.isfinite(raw)):
                continue
            self._export_order_line_y_trajectories[item_id] = self._stabilize_export_y_series(
                raw,
                gap_jump_hints,
                smooth_large_jumps=True,
                suppress_small_jitter=True,
            )
            count += 1
        if np.any(np.isfinite(raw_live_prices)):
            self._export_live_price_trajectory = self._stabilize_export_live_price_series(raw_live_prices)
        return count

    def _apply_export_order_line_trajectory(self, chart_top, chart_bottom):
        paths = getattr(self, "_export_order_line_y_trajectories", None)
        if not paths:
            return False
        frame_index = safe_nonnegative_int(getattr(self, "_export_frame_index", None))
        start_frame = safe_nonnegative_int(getattr(self, "_export_trajectory_start_frame", 0))
        if frame_index is None:
            return False
        local_idx = int(frame_index) - int(start_frame)
        chart_h = max(1, int(chart_bottom - chart_top))
        changed = False
        for item in self.items:
            path = paths.get(item.item_id)
            if path is None or local_idx < 0 or local_idx >= len(path):
                continue
            y = parse_float(path[local_idx])
            if y is None or not math.isfinite(y):
                item._axis_visible = False
                continue
            if y < chart_top or y > chart_bottom:
                item._axis_visible = False
                changed = True
                continue
            item.y_norm = safe_y_norm((y - chart_top) / chart_h)
            item._axis_visible = True
            # Make the normal per-frame stabilizer start from the offline path
            # if a later UI repaint reuses the same item state.
            item._axis_line_stable_y_px = float(y - chart_top)
            changed = True
        return changed

    def _apply_export_live_price_trajectory(self):
        path = getattr(self, "_export_live_price_trajectory", None)
        frame = safe_nonnegative_int(getattr(self, "_export_frame_index", None))
        if frame is None:
            return False
        idx = frame - int(getattr(self, "_export_trajectory_start_frame", 0))
        price = parse_float(path[idx]) if path is not None and 0 <= idx < len(path) else None
        mask = getattr(self, "_marker_mask", None)
        direct = mask is not None and 0 <= idx < len(mask) and mask[idx]
        progress = frame / max(1, getattr(self, "_export_frame_count", 1)-1)
        changed = False
        sources = set()
        for item in self.items:
            index = getattr(item, "_export_index", None)
            if index is None:
                index = KeyframeIndex(item.price_keyframes)
            bid, ask = index.quote("bid", progress), index.quote("ask", progress)
            dual = bid is not None and ask is not None and abs(ask-bid) > 1e-9
            if dual:
                sources.add("双报价")
            elif price is not None and (direct or (bid is None and ask is None)
                                         or (mask is not None and not index.has_exact(progress))):
                bid = ask = price
                sources.add("绿标" if direct else "价格轴或补帧")
            elif bid is not None or ask is not None:
                sources.add("关键帧")
            current = ask if safe_side(item.side) == "SELL" else bid
            if current is None:
                current = price
            if current is None:
                continue
            item._live_current_price = format_internal_price(current)
            item._live_bid = format_internal_price(bid if bid is not None else current)
            item._live_ask = format_internal_price(ask if ask is not None else current)
            item._live_current_price_authoritative = True
            changed = True
        self._quote_source = "+".join(sorted(sources)) or "实时或手动"
        return changed

    def _run_export_frame_loop(self, cap, writer, first_frame, start_frame, frame_count, export_frame_count, fps, export_frame_size):
        idx = 0
        frame = first_frame
        export_started_at = time.monotonic()
        last_status_at = export_started_at
        last_ui_pump_at = export_started_at
        self._export_locked_axis_fit = None
        self._last_axis_fit = None
        self._export_line_right_x = None
        self._export_line_right_width = None
        self._export_axis_gap_plans = {}
        self._reset_order_price_tag_axis_state()
        self._export_frame_count = frame_count
        self._export_audit = ExportAudit(export_frame_size, fps, export_frame_count)
        for item in self.items:
            item._export_index = KeyframeIndex(item.price_keyframes)
        trajectory_count = run_scan(self, (start_frame, export_frame_count, fps, frame_count))
        if self.export_cancel_requested:
            return 0
        encoder_text = self.export_video_encoder or "mp4v"
        ocr_text = self.export_ocr_provider or "检测中"
        trajectory_text = f" | 线轨迹：{trajectory_count}" if trajectory_count else ""
        self.status_var.set(f"{export_status_text(0, export_frame_count, fps, 0.0)} | 编码：{encoder_text} | OCR：{ocr_text}{trajectory_text}")
        if not self.pump_export_ui():
            self.export_cancel_requested = True
        while idx < export_frame_count:
            if self.export_cancel_requested:
                break
            if self._export_locked_axis_fit is None and not self._export_order_line_y_trajectories:
                try:
                    self._export_locked_axis_fit = fit_price_axis_from_ocr(frame)
                except Exception:
                    self._export_locked_axis_fit = None
            absolute_frame = start_frame + idx
            self._export_frame_index = absolute_frame
            video_progress = (absolute_frame / max(1, frame_count - 1)) if frame_count > 1 else 0.0
            export_progress = (idx / max(1, export_frame_count - 1)) if export_frame_count > 1 else 0.0
            absolute_sec = absolute_frame / fps if fps > 0 else None
            active_items = self.active_items_for_time(absolute_sec, self.duration_sec)
            has_line_trajectory = bool(getattr(self, "_export_order_line_y_trajectories", None))
            # Keep the public draw-call flag compatible with the older export
            # tests/UI flow: active order frames still request market sync.
            # _draw_overlay_on_frame may internally skip the expensive OCR
            # when the offline MT5 trajectory + price keyframes are available.
            sync_market = bool(active_items)
            sync_axis = not has_line_trajectory
            frame = self._draw_overlay_on_frame(
                frame,
                video_progress,
                export_progress,
                absolute_sec=absolute_sec,
                sync_axis=sync_axis,
                sync_market=sync_market,
                frame_key=("export", absolute_frame),
            )
            frame = self._ensure_export_frame_size(frame, export_frame_size)
            writer.write(frame)
            idx += 1
            if idx >= export_frame_count:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            now = time.monotonic()
            if timed_interval_due(now, last_status_at, EXPORT_STATUS_INTERVAL_SEC, idx == export_frame_count):
                elapsed = now - export_started_at
                self.status_var.set(
                    f"{export_status_text(idx, export_frame_count, fps, elapsed)} | "
                    f"编码：{self.export_video_encoder or 'mp4v'} | OCR：{self.export_ocr_provider or '未知'}"
                )
                last_status_at = now
            if timed_interval_due(now, last_ui_pump_at, EXPORT_UI_PUMP_INTERVAL_SEC, idx == export_frame_count):
                last_ui_pump_at = now
                if not self.pump_export_ui():
                    self.export_cancel_requested = True
                    break
        return idx

    def cancel_export(self):
        if not self.is_exporting:
            self.status_var.set("当前没有正在导出的任务。")
            return
        self.export_cancel_requested = True
        self.status_var.set("正在请求取消导出...")

    def pump_export_ui(self):
        try:
            self.update()
            return True
        except tk.TclError:
            self.export_cancel_requested = True
            return False

    def pump_ui_events(self):
        try:
            self.update()
            return True
        except tk.TclError:
            return False

    def _draw_overlay_on_frame(
        self,
        frame,
        progress=0.0,
        fallback_progress=None,
        absolute_sec=None,
        sync_axis=True,
        sync_market=True,
        frame_key=None,
    ):
        effective_sync_market = sync_market
        if (
            effective_sync_market
            and getattr(self, "is_exporting", False)
            and getattr(self, "_export_order_line_y_trajectories", None)
        ):
            active_for_frame = self.active_items_for_time(absolute_sec, self.duration_sec)
            # An export pre-read can provide a frame-accurate current-price
            # trajectory without textual keyframes. Prefer that authoritative
            # series over a second live OCR pass, which otherwise may replace
            # a correct price with a one-frame template misread.
            has_live_export_path = getattr(self, "_export_live_price_trajectory", None) is not None
            if active_for_frame and (
                has_live_export_path
                or all(
                    bool(getattr(item, "price_keyframes", []))
                    for item in active_for_frame
                )
            ):
                effective_sync_market = False
        if sync_axis or effective_sync_market:
            if frame_key is None:
                frame_key = ("export", id(frame))
            self.sync_items_from_frame_quiet(
                frame,
                force=True,
                frame_key=frame_key,
                sync_axis=sync_axis,
                sync_market=effective_sync_market,
                stabilize_market=False,
                active_seconds=absolute_sec,
                duration_sec=self.duration_sec,
            )
        frame = self.remove_source_white_cursor_artifacts(frame)
        chart_left, chart_top, chart_right, chart_bottom = self._chart_frame_rect(frame)
        chart_h = max(1, chart_bottom - chart_top)
        if getattr(self, "is_exporting", False):
            self._apply_export_order_line_trajectory(chart_top, chart_bottom)
            self._apply_export_live_price_trajectory()
        line_ys = []
        style = self.visual_style()
        if absolute_sec is None:
            absolute_sec = (parse_float(progress, 0.0) or 0.0) * max(0.0, parse_float(self.duration_sec, 0.0) or 0.0)
        visible_items = [
            item
            for item in self.items
            if item.active_at_time(absolute_sec, self.duration_sec)
            and getattr(item, "_axis_visible", True)
        ]
        lock_line_axis = bool(visible_items)
        chart_right = self._frame_line_right_x(frame, chart_right, lock_existing=lock_line_axis)
        # 右侧开仓价小框属于价格轴，必须从当前帧白色图表右边框的外侧开始画。
        # 不能复用首帧锁定的 axis_left，否则遇到 行情位移/裁切变化时会偏左。
        axis_left_for_tag = chart_right + 1
        line_margin = max(1, style["export_line_thickness"])
        self._tag_vertical_bounds = chart_top, chart_bottom
        if self.show_order_price_tag() and ORDER_PRICE_TAG_ENABLED:
            tag_height = max(18, int(round(frame.shape[0]*ORDER_PRICE_TAG_HEIGHT_NORM)))
            label_height = self.export_font_size(max(1, chart_right-chart_left)) + 4
            visible_items = [item for item in visible_items if not order_price_tag_text(item) or
                             fits_order_group(round(chart_top + safe_y_norm(item.y_norm)*chart_h),
                                              chart_top, chart_bottom, tag_height, label_height)]
        for item in visible_items:
            y = int(round(chart_top + safe_y_norm(item.y_norm) * chart_h))
            y = max(chart_top + line_margin, min(chart_bottom - line_margin, y))
            line_ys.append(y)
            line_left, line_right = overlay_line_draw_bounds_x(chart_left, chart_right)
            self._draw_dashed_line_cv(
                frame,
                line_left,
                y,
                line_right,
                y,
                self._hex_to_bgr(self.item_line_color(item, progress)),
                style["export_line_thickness"],
                style["export_line_dash"],
            )
        self._draw_order_price_tags_cv(
            frame,
            visible_items,
            line_ys,
            axis_left=axis_left_for_tag if axis_left_for_tag is not None else chart_right + 1,
            pending_flags=[self.is_pending_order_at_progress(item, progress) for item in visible_items],
        )
        labels = self.export_label_specs(visible_items, chart_left, chart_top, chart_right, chart_bottom, frame.shape[1])
        self._draw_labels_cv(frame, labels, progress, fallback_progress)
        self._badge_total = None
        self._draw_total_pnl_badge_on_frame(
            frame,
            self.active_items_for_time(absolute_sec, self.duration_sec),
            progress,
            fallback_progress,
        )
        audit = getattr(self, "_export_audit", None)
        if audit is not None and self.is_exporting:
            audit.check(self._export_frame_index, chart_top, chart_bottom, visible_items,
                        line_ys, self._last_order_price_tag_boxes,
                        self.active_items_for_time(absolute_sec, self.duration_sec),
                        progress, self._badge_total, self._quote_source)
        return frame

    def remove_source_white_cursor_artifacts(self, frame):
        if not REMOVE_SOURCE_WHITE_CURSOR_ARTIFACTS or frame is None or frame.size == 0:
            return frame
        try:
            chart_left, chart_top, chart_right, chart_bottom = self._chart_frame_rect(frame)
        except Exception:
            return frame
        h, w = frame.shape[:2]
        inset = 5
        x1 = max(0, min(w - 1, int(round(chart_left)) + inset))
        x2 = max(0, min(w, int(round(chart_right)) - inset))
        y1 = max(0, min(h - 1, int(round(chart_top)) + inset))
        y2 = max(0, min(h, int(round(chart_bottom)) - inset))
        if x2 <= x1 or y2 <= y1:
            return frame
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return frame
        b, g, r = cv2.split(roi)
        max_channel = np.maximum(np.maximum(r, g), b)
        min_channel = np.minimum(np.minimum(r, g), b)
        bright = max_channel >= WHITE_CURSOR_MIN_BRIGHTNESS
        neutral = (max_channel.astype(np.int16) - min_channel.astype(np.int16)) <= WHITE_CURSOR_MAX_CHANNEL_SPREAD
        white = (bright & neutral).astype(np.uint8)
        if int(np.count_nonzero(white)) == 0:
            return frame

        roi_h, roi_w = white.shape[:2]
        min_vertical = max(WHITE_CURSOR_MIN_LINE_PX, int(round(roi_h * WHITE_CURSOR_MIN_LINE_RATIO)))
        min_horizontal = max(WHITE_CURSOR_MIN_LINE_PX, int(round(roi_w * WHITE_CURSOR_MIN_LINE_RATIO)))
        white_u8 = (white * 255).astype(np.uint8)
        detect_u8 = white_u8.copy()
        title_protect_h = int(round(roi_h * max(0.0, min(0.5, WHITE_CURSOR_TITLE_PROTECT_RATIO))))
        if title_protect_h > 0:
            detect_u8[:title_protect_h, :] = 0
        vertical = cv2.morphologyEx(
            detect_u8,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_vertical)),
        )
        horizontal = cv2.morphologyEx(
            detect_u8,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (min_horizontal, 1)),
        )
        artifact = cv2.bitwise_or(vertical, horizontal)
        if int(np.count_nonzero(artifact)) == 0:
            return frame
        artifact = cv2.dilate(
            artifact,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
        cleaned_roi = cv2.inpaint(roi, artifact, 2, cv2.INPAINT_TELEA)
        cleaned = frame.copy()
        cleaned[y1:y2, x1:x2] = cleaned_roi
        return cleaned

    def _frame_line_right_x(self, frame, fallback_right, lock_existing=False):
        w = frame.shape[1]
        if lock_existing:
            locked_width = safe_nonnegative_int(getattr(self, "_export_line_right_width", None))
            locked_right = parse_float(getattr(self, "_export_line_right_x", None))
            if locked_right is not None and locked_width == w:
                return int(round(locked_right))
        axis_left = self._tracked_overlay_axis_left(frame)
        if axis_left is None:
            line_right = min(fallback_right, int(round(w * CHART_CONTENT_RIGHT_NORM)))
        else:
            line_right = detected_axis_line_right_x(fallback_right, axis_left, 0, w)
        if lock_existing:
            # Horizontal chart layout is fixed for one export. Lock the first
            # credible separator position so sub-pixel separator detection
            # noise cannot move the terminal dash or alter its colour.
            self._export_line_right_x = int(round(line_right))
            self._export_line_right_width = w
        return int(round(line_right))

    def _tracked_overlay_axis_left(self, frame):
        """Use the actual chart separator, not OCR/template text positions."""
        if frame is None or frame.size == 0:
            return None
        frame_w = frame.shape[1]
        minimum = frame_w * OVERLAY_AXIS_MIN_NORM
        maximum = frame_w * OVERLAY_AXIS_MAX_NORM
        candidate = parse_float(order_layer_chart_separator_x(frame))
        # Never fall back to template/OCR text positions here. They can lock
        # onto a candle or a price glyph and make the entire order layer jump.
        if candidate is None or candidate < minimum or candidate > maximum:
            candidate = None
        previous_w = getattr(self, "_overlay_axis_frame_width", None)
        previous = parse_float(getattr(self, "_overlay_axis_left", None))
        if previous_w != frame_w:
            previous = None
            self._overlay_axis_pending = None
            self._overlay_axis_pending_count = 0
        if candidate is None:
            return previous
        if previous is None:
            self._overlay_axis_left = candidate
            self._overlay_axis_frame_width = frame_w
            self._overlay_axis_pending = None
            self._overlay_axis_pending_count = 0
            return candidate
        if abs(candidate - previous) <= AXIS_LEFT_STABLE_DEADBAND_PX:
            self._overlay_axis_pending = None
            self._overlay_axis_pending_count = 0
            return previous
        pending = parse_float(getattr(self, "_overlay_axis_pending", None))
        if pending is None or abs(candidate - pending) > OVERLAY_AXIS_PENDING_TOLERANCE_PX:
            self._overlay_axis_pending = candidate
            self._overlay_axis_pending_count = 1
            return previous
        self._overlay_axis_pending_count = int(getattr(self, "_overlay_axis_pending_count", 0) or 0) + 1
        if self._overlay_axis_pending_count < OVERLAY_AXIS_CONFIRM_FRAMES:
            return previous
        self._overlay_axis_left = candidate
        self._overlay_axis_frame_width = frame_w
        self._overlay_axis_pending = None
        self._overlay_axis_pending_count = 0
        return candidate

    def frame_looks_like_dark_mt5(self, frame):
        if frame is None or frame.size == 0:
            return False
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        except Exception:
            return False
        return float(np.mean(gray < 80)) >= 0.45

    def export_label_specs(self, items, chart_left, chart_top, chart_right, chart_bottom, frame_width):
        chart_h = max(1, chart_bottom - chart_top)
        chart_w = max(1, chart_right - chart_left)
        line_ys = [int(round(chart_top + safe_y_norm(item.y_norm) * chart_h)) for item in items]
        font_size = self.export_font_size(chart_w)
        label_tops = mt5_label_tops(line_ys, chart_top, chart_bottom, font_size + 4, EXPORT_LABEL_VERTICAL_MARGIN, MT5_LABEL_LINE_GAP)
        label_x = label_x_inside_chart(chart_left, chart_right)
        max_width = max(40, chart_right - label_x - 8)
        return [(item, label_x, int(label_y), max_width, font_size) for item, label_y in zip(items, label_tops)]

    def _draw_dashed_line_cv(self, frame, x1, y1, x2, y2, color, thickness, dash):
        for sx, ex in horizontal_dash_segments(x1, x2, dash[0], dash[1]):
            self._draw_mt5_rect_dash_cv(frame, sx, y1, ex, y2, color, thickness)

    def _draw_order_price_tag_canvas(self, item, y, pending=False):
        if not ORDER_PRICE_TAG_ENABLED or not self.show_order_price_tag():
            return
        text = order_price_tag_text(item)
        if not text:
            return
        disp_left, disp_top, disp_w, disp_h = self.display_rect
        if disp_w <= 0 or disp_h <= 0:
            return
        frame_w = max(1, self.current_frame_bgr.shape[1] if self.current_frame_bgr is not None else disp_w)
        frame_h = max(1, self.current_frame_bgr.shape[0] if self.current_frame_bgr is not None else disp_h)
        scale_x = disp_w / frame_w
        scale_y = disp_h / frame_h
        tag_w = max(22, int(round(frame_w * ORDER_PRICE_TAG_WIDTH_NORM * scale_x)))
        tag_h = max(12, int(round(frame_h * ORDER_PRICE_TAG_HEIGHT_NORM * scale_y)))
        axis_left = self._tracked_overlay_axis_left(self.current_frame_bgr) if self.current_frame_bgr is not None else None
        if axis_left is None:
            x1 = int(round(disp_left + frame_w * ORDER_PRICE_TAG_LEFT_NORM * scale_x))
            max_right = int(round(disp_left + disp_w)) - 1
        else:
            # Match MT5: the order tag sits outside the white chart separator
            # in the price-axis area, rather than covering chart candles.
            x1 = int(round(disp_left + (axis_left + ORDER_PRICE_TAG_AXIS_GAP_PX) * scale_x))
            max_right = int(round(disp_left + disp_w)) - 1
        y1 = int(round(y - tag_h / 2))
        border = max(1, int(round(frame_w * ORDER_PRICE_TAG_BORDER_PX_NORM * scale_x)))
        color = PENDING_ORDER_COLOR if pending else self.item_side_color(item)
        font_size = max(10, int(round(frame_w * ORDER_PRICE_TAG_FONT_SCALE * scale_x)))
        font = tkfont.Font(family=ORDER_LABEL_PREVIEW_FONT_FAMILY, size=font_size, weight=ORDER_LABEL_PREVIEW_FONT_WEIGHT)
        pad_x = int(round(frame_w * ORDER_PRICE_TAG_TEXT_X_PAD_NORM * scale_x))
        text_width = font.measure(text)
        tag_w = max(tag_w, text_width + pad_x * 2 + border * 2)
        if x1 + tag_w - 1 > max_right:
            max_text_width = max(8, max_right - x1 + 1 - pad_x * 2 - border * 2)
            while font_size > 8 and font.measure(text) > max_text_width:
                font_size -= 1
                font = tkfont.Font(
                    family=ORDER_LABEL_PREVIEW_FONT_FAMILY,
                    size=font_size,
                    weight=ORDER_LABEL_PREVIEW_FONT_WEIGHT,
                )
            text_width = font.measure(text)
            tag_w = min(max(1, max_right - x1 + 1), max(tag_w, text_width + pad_x * 2 + border * 2))
        self.canvas.create_rectangle(x1, y1, x1 + tag_w - 1, y1 + tag_h - 1, fill="#000000", outline=color, width=border)
        self.canvas.create_text(
            x1 + pad_x,
            y1 + tag_h / 2,
            text=text,
            anchor="w",
            fill=color,
            font=font,
        )

    def _stable_order_price_tag_axis_left(self, frame, candidate):
        candidate = parse_float(candidate)
        if frame is None or frame.size == 0:
            return candidate
        frame_w = frame.shape[1]
        previous_w = getattr(self, "_last_order_price_tag_frame_width", None)
        previous = parse_float(getattr(self, "_last_order_price_tag_axis_left", None))
        if previous_w != frame_w:
            previous = None
            self._pending_order_price_tag_axis_left = None
            self._pending_order_price_tag_axis_count = 0
        if candidate is None:
            return previous
        if previous is None:
            self._last_order_price_tag_axis_left = candidate
            self._last_order_price_tag_frame_width = frame_w
            self._pending_order_price_tag_axis_left = None
            self._pending_order_price_tag_axis_count = 0
            return candidate
        # The MT5 price axis is fixed inside one video layout. Per-frame axis
        # detection can wobble by several pixels, so the order price box must
        # stay locked until a seek/video reload/width change resets this state.
        return previous

    def _reset_order_price_tag_axis_state(self):
        self._last_order_price_tag_axis_left = None
        self._last_order_price_tag_frame_width = None
        self._pending_order_price_tag_axis_left = None
        self._pending_order_price_tag_axis_count = 0
        self._overlay_axis_left = None
        self._overlay_axis_frame_width = None
        self._overlay_axis_pending = None
        self._overlay_axis_pending_count = 0

    def _draw_order_price_tags_cv(self, frame, items, line_ys, axis_left=None, pending_flags=None):
        if not ORDER_PRICE_TAG_ENABLED or not self.show_order_price_tag() or not items:
            self._last_order_price_tag_boxes = []
            return
        h, w = frame.shape[:2]
        tag_w = max(40, int(round(w * ORDER_PRICE_TAG_WIDTH_NORM)))
        tag_h = max(18, int(round(h * ORDER_PRICE_TAG_HEIGHT_NORM)))
        if axis_left is None:
            axis_left = self._stable_order_price_tag_axis_left(frame, self._stable_axis_left_for_frame(frame))
        else:
            # 导出层已经把 axis_left 设置为“当前帧白线右侧一像素”。
            # 这里不能再用首帧稳定锁，否则行情位移后小框会回到旧白线。
            axis_left = parse_float(axis_left)
        if axis_left is None:
            x1 = int(round(w * ORDER_PRICE_TAG_LEFT_NORM))
            max_right = w - 1
        else:
            # MT5 order-price tags sit in the price-axis area on the outside
            # of the white chart border. Keep their left edge anchored there.
            x1 = max(0, min(w - 1, int(round(axis_left)) + ORDER_PRICE_TAG_AXIS_GAP_PX))
            max_right = w - 1
        border = max(1, int(round(w * ORDER_PRICE_TAG_BORDER_PX_NORM)))
        base_font_size = max(18, min(42, int(round(w * ORDER_PRICE_TAG_FONT_SCALE))))
        draw = ImageDraw.Draw(Image.new("RGB", (1,1)))
        boxes = []
        pending_flags = list(pending_flags or [])
        for index, (item, y) in enumerate(zip(items, line_ys)):
            text = order_price_tag_text(item)
            if not text:
                continue
            pending = bool(pending_flags[index]) if index < len(pending_flags) else False
            color = PENDING_ORDER_COLOR if pending else self.item_side_color(item)
            font_size = base_font_size
            font = self._order_price_tag_pil_font(font_size)
            pad_x = int(round(w * ORDER_PRICE_TAG_TEXT_X_PAD_NORM))
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            desired_tag_w = max(tag_w, text_w + pad_x * 2 + border * 2)
            available_w = max(1, max_right - x1 + 1)
            if desired_tag_w > available_w:
                max_text_w = max(8, available_w - pad_x * 2 - border * 2)
                while font_size > 12 and text_w > max_text_w:
                    font_size -= 1
                    font = self._order_price_tag_pil_font(font_size)
                    bbox = draw.textbbox((0, 0), text, font=font)
                    text_w = bbox[2] - bbox[0]
                desired_tag_w = min(available_w, max(tag_w, text_w + pad_x * 2 + border * 2))
            x2 = min(max_right, x1 + desired_tag_w - 1)
            y1 = int(round(y - tag_h / 2))
            bounds = getattr(self, "_tag_vertical_bounds", (0,h-1))
            if not fits_order_group(y, *bounds, tag_h):
                continue
            y2 = y1 + tag_h - 1
            tag_box_w = x2 - x1 + 1
            tag_img = Image.new("RGB", (tag_box_w, tag_h), PENDING_ORDER_TAG_BG if pending else "#000000")
            tag_draw = ImageDraw.Draw(tag_img)
            tag_draw.rectangle((0, 0, tag_box_w - 1, tag_h - 1), fill=PENDING_ORDER_TAG_BG if pending else "#000000", outline=color, width=border)
            text_h = bbox[3] - bbox[1]
            text_x = pad_x - bbox[0]
            text_y = (tag_h - text_h) / 2 - bbox[1] + h * ORDER_PRICE_TAG_TEXT_Y_OFFSET_NORM
            tag_draw.text((text_x, text_y), text, font=font, fill=color)
            frame[y1:y2+1, x1:x2+1] = np.asarray(tag_img)[:, :, ::-1]
            boxes.append((x1, y1, x2, y2, 0))
        self._last_order_price_tag_boxes = boxes

    def _order_price_tag_pil_font(self, font_size):
        try:
            return ImageFont.truetype(ORDER_LABEL_FONT_PATH, font_size)
        except Exception:
            try:
                return ImageFont.truetype(ORDER_LABEL_FALLBACK_FONT_PATH, font_size)
            except Exception:
                return ImageFont.load_default()

    def _draw_mt5_rect_dash_cv(self, frame, x1, y1, x2, y2, color, thickness):
        if y1 != y2:
            cv2.line(frame, (x1, y1), (x2, y2), color, max(1, int(round(thickness))), lineType=cv2.LINE_8)
            return
        h, w = frame.shape[:2]
        thick = max(1, int(round(thickness)))
        x_min = max(0, min(x1, x2))
        x_max = min(w - 1, max(x1, x2))
        # Center odd thicknesses on the exact price-axis y. A 3px rectangle
        # fully occupies at least one yuv420 chroma row pair regardless of
        # y parity, avoiding the dark/light flicker of a 2px line.
        top = max(0, int(round(y1)) - (thick // 2))
        bottom = min(h - 1, top + thick - 1)
        if x_max < x_min or bottom < top:
            return
        cv2.rectangle(frame, (x_min, top), (x_max, bottom), color, thickness=-1)

    def _draw_labels_cv(self, frame, labels, progress=0.0, fallback_progress=None):
        if not labels:
            return
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_img)
        for raw_label in labels:
            if len(raw_label) == 5:
                item, x, label_y, max_width, base_font_size = raw_label
            elif len(raw_label) == 4:
                item, x, label_y, max_width = raw_label
                base_font_size = self.export_font_size(max_width)
            else:
                item, x, label_y = raw_label
                max_width = frame.shape[1] - x - 8
                base_font_size = self.export_font_size(max_width)
            item_progress = label_progress(item, progress, fallback_progress)
            if self.is_pending_order_at_progress(item, item_progress):
                pending_text = pending_label_text(item)
                font_size = self.fit_label_font_size(draw, pending_text, "", base_font_size, max_width)
                side_font, _amount_font = self._get_export_fonts(font_size)
                draw_pil_tracked_text(
                    draw,
                    (x + PENDING_ORDER_LABEL_LEFT_OFFSET_PX, max(0, label_y - 1)),
                    pending_text,
                    side_font,
                    PENDING_ORDER_TEXT_COLOR,
                    PENDING_ORDER_LABEL_TRACKING_PX,
                )
                continue
            side_text = label_side_text(item.side, item.lot)
            side_advance_text = label_side_advance_text(item.side, item.lot)
            amount_text = item.amount_with_currency_text(item_progress)
            font_size = self.fit_label_font_size(draw, side_advance_text, amount_text, base_font_size, max_width)
            side_font, amount_font = self._get_export_fonts(font_size)
            sw = int(round(pil_text_advance(draw, side_advance_text, side_font)))
            draw.text((x, max(0, label_y - 1)), side_text, font=side_font, fill=self.item_side_color(item))
            draw.text(
                (x + sw, max(0, label_y - 1)),
                amount_text,
                font=amount_font,
                fill=self.item_amount_color(item, item_progress),
            )
        frame[:, :, :] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def _draw_total_pnl_badge_on_frame(self, frame, visible_items, progress=0.0, fallback_progress=None):
        if not self.show_bottom_pnl_badge():
            return
        if not visible_items:
            return
        def progress_lookup(item):
            return label_progress(item, progress, fallback_progress)
        total_value = self.total_profit_value(visible_items, progress_lookup)
        if total_value is None:
            return
        text = format_compact_money(total_value)
        self._badge_total = total_value
        h, w = frame.shape[:2]
        if BOTTOM_NAV_REMOVE_SELECTED_BG:
            pil_nav = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            nav_draw = ImageDraw.Draw(pil_nav)
            nav_draw.rectangle(
                (
                    int(round(w * BOTTOM_NAV_SELECTED_BG_X1_NORM)),
                    int(round(h * BOTTOM_NAV_SELECTED_BG_Y1_NORM)),
                    int(round(w * BOTTOM_NAV_SELECTED_BG_X2_NORM)),
                    int(round(h * BOTTOM_NAV_SELECTED_BG_Y2_NORM)),
                ),
                fill="#000000",
            )
            frame[:, :, :] = cv2.cvtColor(np.array(pil_nav), cv2.COLOR_RGB2BGR)
        chart_left, _chart_top, chart_right, _chart_bottom = self._chart_frame_rect(frame)
        chart_w = max(1, chart_right - chart_left)
        font_size = max(
            BOTTOM_PNL_BADGE_EXPORT_MIN_FONT,
            min(BOTTOM_PNL_BADGE_EXPORT_MAX_FONT, int(round(chart_w * BOTTOM_PNL_BADGE_EXPORT_FONT_SCALE))),
        )
        try:
            font_path = BOTTOM_PNL_BADGE_FONT_PATH if os.path.exists(BOTTOM_PNL_BADGE_FONT_PATH) else ROBOTO_REGULAR
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            font = ImageFont.load_default()
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        bbox = draw.textbbox((0, 0), text, font=font)
        extra_spacing = max(0, len(text) - 1) * BOTTOM_PNL_BADGE_LETTER_SPACING
        text_w = max(1, bbox[2] - bbox[0]) + extra_spacing
        badge_w = max(
            int(round(chart_w * BOTTOM_PNL_BADGE_MIN_WIDTH_NORM)),
            int(round(chart_w * BOTTOM_PNL_BADGE_WIDTH_NORM)),
            text_w + int(round(chart_w * BOTTOM_PNL_BADGE_TEXT_WIDTH_PAD_NORM)),
        )
        badge_h = max(20, int(round(h * BOTTOM_PNL_BADGE_HEIGHT_NORM)))
        center_x = w // 2
        nav_text_center_y = self._bottom_nav_text_center_y(frame) if BOTTOM_PNL_BADGE_ALIGN_TO_NAV_TEXT else None
        if nav_text_center_y is None:
            center_y = int(round(h * BOTTOM_PNL_BADGE_Y_NORM))
        else:
            center_y = int(round(nav_text_center_y - BOTTOM_PNL_BADGE_TEXT_Y_OFFSET))
        x1 = int(round(center_x - badge_w / 2))
        y1 = int(round(center_y - badge_h / 2))
        x2 = x1 + badge_w
        y2 = y1 + badge_h
        radius = max(10, badge_h // 2)
        bg, fg = self.bottom_pnl_badge_style(total_value)
        if BOTTOM_PNL_BADGE_HIDE_CENTER_LABEL:
            draw.rounded_rectangle((x1, y1, x2, y2), radius=radius, fill="#000000")
        draw.rounded_rectangle((x1, y1, x2, y2), radius=radius, fill=bg)
        text_x = center_x - text_w / 2 - bbox[0]
        text_y = center_y - (bbox[1] + bbox[3]) / 2 + BOTTOM_PNL_BADGE_TEXT_Y_OFFSET
        cursor_x = text_x
        for ch in text:
            draw.text((cursor_x, text_y), ch, font=font, fill=fg)
            ch_box = draw.textbbox((0, 0), ch, font=font)
            cursor_x += (ch_box[2] - ch_box[0]) + BOTTOM_PNL_BADGE_LETTER_SPACING
        frame[:, :, :] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def _bottom_nav_text_center_y(self, frame):
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return None
        # Measure only the bottom text row, not the icons. This keeps the
        # profit capsule aligned when source videos have slightly different
        # nav-bar vertical positions.
        y1 = int(round(h * 0.90))
        y2 = int(round(h * 0.99))
        if y2 <= y1:
            return None
        x_ranges = (
            (0.035, 0.18),
            (0.245, 0.39),
            (0.62, 0.79),
            (0.82, 0.98),
        )
        centers = []
        for x1_norm, x2_norm in x_ranges:
            x1 = int(round(w * x1_norm))
            x2 = int(round(w * x2_norm))
            if x2 <= x1:
                continue
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            b, g, r = cv2.split(roi)
            white = (r > 150) & (g > 150) & (b > 150)
            blue = (b > 95) & (b > g * 1.05) & (b > r * 1.08) & (r < 150) & (g < 180)
            mask = white | blue
            mask_u8 = mask.astype(np.uint8)
            num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask_u8, 8)
            comp_tops = []
            comp_bottoms = []
            min_text_top = h * 0.948
            for comp_idx in range(1, num):
                _x, comp_y, _cw, comp_h, area = stats[comp_idx]
                global_top = comp_y + y1
                global_bottom = global_top + comp_h - 1
                if area < 20 or global_top < min_text_top:
                    continue
                comp_tops.append(float(global_top))
                comp_bottoms.append(float(global_bottom))
            if not comp_tops:
                continue
            centers.append(float((min(comp_tops) + max(comp_bottoms)) / 2.0))
        if not centers:
            return None
        return float(np.median(centers))

    def export_font_size(self, chart_width):
        return max(24, min(36, int(round(chart_width * self.visual_style()["export_font_scale"]))))

    def fit_label_font_size(self, draw, side_text, amount_text, base_size, max_width):
        size = base_size
        while size > 12:
            side_font, amount_font = self._get_export_fonts(size)
            width = pil_text_advance(draw, side_text, side_font) + pil_text_advance(draw, amount_text, amount_font)
            if width <= max_width:
                break
            size -= 1
        return size

    def _get_export_fonts(self, font_size):
        cache = getattr(self, "export_font_cache", None)
        if cache is None:
            cache = {}
            self.export_font_cache = cache
        if font_size not in cache:
            try:
                side_font   = ImageFont.truetype(ORDER_LABEL_FONT_PATH, font_size)
                amount_font = ImageFont.truetype(ORDER_LABEL_FONT_PATH, font_size)
                cache[font_size] = (side_font, amount_font)
            except Exception:
                try:
                    fallback = ImageFont.truetype(ORDER_LABEL_FALLBACK_FONT_PATH, font_size)
                    cache[font_size] = (fallback, fallback)
                except Exception:
                    default_font = ImageFont.load_default()
                    cache[font_size] = (default_font, default_font)
        return cache[font_size]

    def _hex_to_bgr(self, hex_color):
        hex_color = hex_color.lstrip("#")
        return tuple(int(hex_color[i : i + 2], 16) for i in (4, 2, 0))

    def on_close(self):
        if getattr(self, "is_exporting", False):
            self._close_after_current_task = True
            self.export_cancel_requested = True
            self.status_var.set("正在请求取消导出，取消完成后再关闭窗口。")
            return
        if getattr(self, "is_scanning_quotes", False):
            self._close_after_current_task = True
            self.scan_cancel_requested = True
            self.status_var.set("正在请求取消扫描，取消完成后再关闭窗口。")
            return
        self.destroy()

    def _close_after_task_if_requested(self):
        if not getattr(self, "_close_after_current_task", False):
            return False
        if getattr(self, "is_exporting", False) or getattr(self, "is_scanning_quotes", False):
            return False
        self._close_after_current_task = False
        self.destroy()
        return True

    def destroy(self):
        self.export_cancel_requested = True
        self.scan_cancel_requested = True
        self.playing = False
        self.stop_preview_audio()
        if getattr(self, "after_job", None) is not None:
            try:
                self.after_cancel(self.after_job)
            except Exception:
                pass
            self.after_job = None
        if getattr(self, "_slider_seek_after_job", None) is not None:
            try:
                self.after_cancel(self._slider_seek_after_job)
            except Exception:
                pass
            self._slider_seek_after_job = None
        if getattr(self, "_vision_warmup_after_job", None) is not None:
            try:
                self.after_cancel(self._vision_warmup_after_job)
            except Exception:
                pass
            self._vision_warmup_after_job = None
        self._vision_warmup_token = getattr(self, "_vision_warmup_token", 0) + 1
        capture = getattr(self, "capture", None)
        if capture is not None and hasattr(capture, "release"):
            try:
                capture.release()
            except Exception:
                pass
            self.capture = None
        super().destroy()


def _show_tk_runtime_error(error):
    message = (
        "软件窗口组件 Tcl/Tk 缺失或损坏，无法启动界面。\n\n"
        "处理方式：\n"
        "1. 优先使用重新打包后的 exe；\n"
        "2. 如果直接运行源码，请修复/重装 Python，并勾选 tcl/tk and IDLE。\n\n"
        f"原始错误：\n{error}"
    )
    try:
        if os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, "MT5 浮盈工具启动失败", 0x10)
            return
    except Exception:
        pass
    print(message, file=sys.stderr)


def main():
    try:
        app = VideoOverlayEditor()
    except tk.TclError as error:
        _show_tk_runtime_error(error)
        return
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        if os.path.exists(video_path):
            app.after(100, lambda: app._open_video(video_path))
        else:
            app.after(100, lambda: messagebox.showerror("视频错误", f"文件不存在：\n{video_path}"))
    app.mainloop()


if __name__ == "__main__":
    main()

