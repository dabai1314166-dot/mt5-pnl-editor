import ctypes
import math
import os
import re
from dataclasses import dataclass
from typing import Optional as _Optional

import cv2
import numpy as np

from settings import *
from pricing import (
    clamp_progress, interpolate_keyframes, keyframe_index as _keyframe_index,
    normalize_price_keyframes, parse_float, parse_positive_float, safe_side,
)
from order_engine import (
    ORDER_KIND_MARKET, ORDER_KIND_BUY_LIMIT, ORDER_KIND_SELL_LIMIT, PENDING_ORDER_KINDS,
    order_kind_display_name, order_price_activation_progress, order_price_activation_time,
    pending_order_is_active, pending_order_label_text, pending_order_trigger_price,
    pending_order_trigger_progress, safe_order_kind, fallback_price as _fallback_price,
    is_pending as _is_pending,
)


def parse_money_text(value, default=None):
    parsed = parse_float(value)
    if parsed is not None:
        return parsed
    text = str(value or "").strip().replace(",", "")
    match = re.search(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text)
    if not match:
        return default
    return parse_float(match.group(0), default)


def read_image_safe(path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def safe_y_norm(value, default=0.5):
    parsed = parse_float(value)
    if parsed is None:
        parsed = default
    return max(0.0, min(1.0, parsed))


def safe_item_id(value, used_ids, next_id):
    parsed = parse_float(value)
    candidate = int(parsed) if parsed is not None and parsed > 0 else 0
    if candidate <= 0 or candidate in used_ids:
        candidate = max(1, int(next_id or 1))
        while candidate in used_ids:
            candidate += 1
    return candidate


def safe_nonnegative_int(value, default=0):
    parsed = parse_float(value)
    if parsed is None:
        parsed = parse_float(default, 0) or 0
    return max(0, int(parsed))


def capture_metadata(cap, fallback_fps=30.0, fallback_frame_count=0):
    if cap is None:
        return {
            "fps": max(1.0, parse_float(fallback_fps, 30.0) or 30.0),
            "frame_count": safe_nonnegative_int(fallback_frame_count),
            "width": 0,
            "height": 0,
            "duration_sec": 0.0,
        }
    fps = parse_positive_float(cap.get(cv2.CAP_PROP_FPS), parse_positive_float(fallback_fps, 30.0) or 30.0)
    frame_count = safe_nonnegative_int(cap.get(cv2.CAP_PROP_FRAME_COUNT), fallback_frame_count)
    width = safe_nonnegative_int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = safe_nonnegative_int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = (frame_count / fps) if frame_count > 0 and fps > 0 else 0.0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


def format_money(value):
    try:
        value = float(value)
    except Exception:
        return "待计算"
    if not math.isfinite(value):
        return "待计算"
    if abs(value) < 0.005:
        value = 0.0
    # Use space as thousands separator for |value| >= 1000 (MT5 style)
    abs_v = abs(value)
    if abs_v >= 1000:
        formatted = f"{abs_v:,.2f}".replace(",", " ")
        return f"+{formatted}" if value > 0 else f"-{formatted}"
    return f"{value:+.2f}" if value > 0 else f"{value:.2f}"


def format_compact_money(value):
    parsed = parse_float(value)
    if parsed is None or not math.isfinite(parsed):
        return "待计算"
    if abs(parsed) < 0.005:
        parsed = 0.0
    sign = "-" if parsed < 0 else ""
    abs_value = abs(parsed)
    if abs_value >= 1000:
        compact = abs_value / 1000.0
        rounded_2 = round(compact, 2)
        if rounded_2 >= 100:
            text = f"{compact:.0f}K"
        elif rounded_2 >= 10:
            text = f"{compact:.1f}K"
        else:
            text = f"{compact:.2f}K"
        return f"{sign}{text}"
    if abs_value >= 100:
        return f"{sign}{abs_value:.0f}"
    if abs_value >= 10:
        return f"{sign}{abs_value:.1f}".rstrip("0").rstrip(".")
    return f"{sign}{abs_value:.2f}".rstrip("0").rstrip(".")


def format_visible_price(value):
    parsed = parse_float(value)
    if parsed is None:
        return ""
    return f"{parsed:.2f}"


def format_internal_price(value):
    parsed = parse_float(value)
    if parsed is None:
        return None
    # Keep sub-cent chart-line precision for profit calculation while the UI still shows MT5-like 2 decimals.
    return f"{parsed:.6f}"


def display_price_text(value):
    return format_visible_price(value) or str(value or "").strip()


def canonical_symbol(value):
    text = str(value or "").strip().upper()
    if not text:
        return "XAUUSD"
    compact = "".join(ch for ch in text if ch.isalnum())
    if compact in SYMBOL_ALIASES:
        return SYMBOL_ALIASES[compact]
    for alias, symbol in sorted(SYMBOL_ALIASES.items(), key=lambda pair: len(pair[0]), reverse=True):
        if compact.startswith(alias):
            return symbol
    return text


def symbol_preset(value):
    return SYMBOL_PRESETS.get(canonical_symbol(value))


def write_image_safe(path, frame):
    ext = os.path.splitext(str(path))[1] or ".jpg"
    ok, encoded = cv2.imencode(ext, frame)
    if not ok:
        return False
    try:
        encoded.tofile(str(path))
        return True
    except OSError:
        return False


def load_private_mt5_fonts():
    if os.name != "nt":
        return
    try:
        gdi32 = ctypes.windll.gdi32
    except Exception:
        return
    loaded = 0
    for font_path in (ROBOTO_REGULAR, ROBOTO_BOLD, ROBOTO_COND_REGULAR, ROBOTO_COND_BOLD, AVENIR_COND_DEMIBOLD):
        try:
            gdi32.AddFontResourceExW(str(font_path), 0x10, 0)
            loaded += 1
        except Exception:
            pass
    if loaded:
        try:
            # Broadcast WM_FONTCHANGE so tkfont refreshes its cache
            import ctypes
            HWND_BROADCAST = 0xFFFF
            WM_FONTCHANGE  = 0x001D
            ctypes.windll.user32.SendMessageW(HWND_BROADCAST, WM_FONTCHANGE, 0, 0)
        except Exception:
            pass


def format_duration(seconds):
    parsed = parse_float(seconds, 0.0)
    seconds = max(0.0, parsed or 0.0)
    total = int(round(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_time_value(text, default=0.0):
    text = str(text or "").strip()
    if not text:
        return default
    if ":" not in text:
        seconds = parse_float(text)
        if seconds is None:
            return default
        return max(0.0, seconds)
    parts = [parse_float(part) for part in text.split(":")]
    if any(part is None for part in parts):
        return default
    if len(parts) == 3:
        return max(0.0, parts[0] * 3600 + parts[1] * 60 + parts[2])
    if len(parts) == 2:
        return max(0.0, parts[0] * 60 + parts[1])
    return default


def item_active_at_time(item, seconds, duration_sec=None):
    seconds = max(0.0, parse_float(seconds, 0.0) or 0.0)
    start = parse_time_value(getattr(item, "line_start_time", ""), 0.0)
    auto_start = parse_float(getattr(item, "_auto_line_start_time", None))
    if auto_start is not None:
        start = max(start, auto_start)
    end_text = str(getattr(item, "line_end_time", "") or "").strip()
    if end_text:
        default_end = parse_float(duration_sec, seconds) if duration_sec is not None else seconds
        end = parse_time_value(end_text, default_end)
    else:
        end = parse_float(duration_sec) if duration_sec is not None else None
    if seconds + 1e-6 < start:
        return False
    if end is not None and seconds - 1e-6 > end:
        return False
    return True


def export_status_text(done_frames, total_frames, fps, elapsed_seconds):
    done_frames = safe_nonnegative_int(done_frames)
    total_frames = safe_nonnegative_int(total_frames)
    fps = max(0.0, parse_float(fps, 0.0) or 0.0)
    elapsed_seconds = max(0.0, parse_float(elapsed_seconds, 0.0) or 0.0)
    clip_time = format_duration(done_frames / fps) if fps > 0 else format_duration(0)
    percent = (done_frames / total_frames * 100.0) if total_frames > 0 else 0.0
    if done_frames > 0 and total_frames > done_frames and elapsed_seconds > 0:
        remaining = elapsed_seconds * (total_frames - done_frames) / done_frames
        eta = f"，预计剩余 {format_duration(remaining)}"
    else:
        eta = ""
    return (
        f"正在导出 {done_frames} / {total_frames}  "
        f"({percent:.1f}%，片段 {clip_time}，已用 {format_duration(elapsed_seconds)}{eta})"
    )


def timed_interval_due(now, last_at, interval_sec, force=False):
    if force:
        return True
    now = parse_float(now)
    last_at = parse_float(last_at)
    interval_sec = max(0.0, parse_float(interval_sec, 0.0) or 0.0)
    if now is None or last_at is None:
        return False
    return now - last_at >= interval_sec


@dataclass(frozen=True)
class _ProfitFrame:
    open_price: _Optional[float]
    current_price: _Optional[float]
    pending: bool
    profit: _Optional[float]


@dataclass
class OverlayItem:
    item_id: int
    side: str
    lot: str
    amount: str
    end_amount: str
    currency: str
    y_norm: float
    symbol: str = "XAUUSD"
    contract_size: str = "100"
    chart_price_top: str = ""
    chart_price_bottom: str = ""
    current_price_start: str = ""
    current_price_end: str = ""
    bid_price_start: str = ""
    bid_price_end: str = ""
    ask_price_start: str = ""
    ask_price_end: str = ""
    calc_mode: str = "合约量"
    tick_size: str = "1"
    tick_value: str = "1"
    order_price_text: str = ""
    price_keyframes: list = None
    line_start_time: str = "0"
    line_end_time: str = ""
    order_kind: str = ORDER_KIND_MARKET

    def can_calculate_profit(self, progress=0.0):
        return self.calculated_profit(progress) is not None

    def order_kind_value(self):
        return safe_order_kind(self.order_kind)

    def is_pending_at_progress(self, progress=0.0):
        return pending_order_is_active(self, progress)

    def pending_trigger_progress(self):
        return pending_order_trigger_progress(self)

    def active_at_time(self, seconds, duration_sec=None):
        return item_active_at_time(self, seconds, duration_sec)

    def current_amount_value(self, progress=0.0):
        progress = clamp_progress(progress)
        calculated = self.calculated_profit(progress)
        if calculated is not None:
            return calculated
        start = parse_float(self.amount)
        end = parse_float(self.end_amount)
        if start is None:
            return 0.0
        if end is None:
            return start
        return start + (end - start) * progress

    def order_price(self):
        locked_order_price = parse_float(getattr(self, "_locked_order_price_internal", None))
        locked_visible = str(getattr(self, "_locked_order_price", "") or "").strip()
        internal_order_price = parse_float(getattr(self, "_visual_order_price_internal", None))
        order_text = str(self.order_price_text).strip()
        if locked_order_price is not None:
            locked_text = format_visible_price(locked_order_price)
            if not order_text or order_text == locked_visible or order_text == locked_text:
                return locked_order_price
        if internal_order_price is not None and getattr(self, "_visual_order_price_preferred", False):
            if not order_text or format_visible_price(internal_order_price) == order_text:
                return internal_order_price
        if order_text:
            return parse_float(order_text)
        top = parse_float(self.chart_price_top)
        bottom = parse_float(self.chart_price_bottom)
        if top is None or bottom is None or top == bottom:
            return None
        return top + self.y_norm * (bottom - top)

    def sync_y_from_order_price(self):
        if not str(self.order_price_text).strip():
            return None
        order_price = parse_float(self.order_price_text)
        top = parse_float(self.chart_price_top)
        bottom = parse_float(self.chart_price_bottom)
        if order_price is None or top is None or bottom is None or top == bottom:
            return False
        raw_y = (order_price - top) / (bottom - top)
        self.y_norm = max(0.0, min(1.0, raw_y))
        return raw_y == self.y_norm

    def sync_order_price_from_y(self):
        top = parse_float(self.chart_price_top)
        bottom = parse_float(self.chart_price_bottom)
        if top is None or bottom is None or top == bottom:
            return
        price = top + self.y_norm * (bottom - top)
        self.order_price_text = format_visible_price(price)

    def keyframe_price(self, progress=0.0, side=None):
        """Cached equivalent of interpolate_keyframes(self.price_keyframes, progress, side)."""
        return _keyframe_index(self).interpolate(progress, self.side if side is None else side)

    def _preferred_live_price(self):
        live = parse_float(getattr(self, "_live_current_price", None))
        if getattr(self, "_live_current_price_authoritative", False) or not getattr(self, "_prefer_price_keyframes", False):
            return live
        return None

    def _indexed_price(self, progress, index):
        price = index.interpolate(progress, self.side)
        if price is not None:
            return price
        live = parse_float(getattr(self, "_live_current_price", None))
        if live is not None:
            return live
        key = "ask" if safe_side(self.side) == "SELL" else "bid"
        return _fallback_price(self, key, progress)

    def current_price_value(self, progress=0.0):
        live = self._preferred_live_price()
        return live if live is not None else self._indexed_price(progress, _keyframe_index(self))

    def amount_progress_for_export(self, video_progress, export_progress=None):
        if self.price_keyframes:
            return video_progress
        if export_progress is None:
            return video_progress
        return export_progress

    def _profit_frame(self, progress):
        progress = clamp_progress(progress)
        kind = self.order_kind_value()
        live = self._preferred_live_price()
        # Authoritative live PnL can skip keyframes, but limit execution still
        # needs their history. Validate once for both paths before any cache hit.
        index = _keyframe_index(self) if live is None or kind in PENDING_ORDER_KINDS else None
        open_price = self.order_price()
        side = safe_side(self.side)
        key = (
            progress, index, side, kind, open_price, live, getattr(self, "_live_current_price", None),
            getattr(self, "_forced_pending_trigger_progress", None),
            getattr(self, "_live_bid", None), getattr(self, "_live_ask", None),
            self.bid_price_start, self.bid_price_end, self.ask_price_start, self.ask_price_end,
            self.current_price_start, self.current_price_end,
            self.lot, self.calc_mode, self.contract_size, self.tick_size, self.tick_value,
        )
        cached = getattr(self, "_profit_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        pending = _is_pending(self, progress, kind, open_price, index)
        current = live if live is not None else self._indexed_price(progress, index)
        profit = None
        if not pending and open_price is not None and current is not None:
            diff = current - open_price
            profit = self.value_per_price_move(price_move=-diff if side == "SELL" else diff)
        frame = _ProfitFrame(open_price, current, pending, profit)
        self._profit_cache = (key, frame)
        return frame

    def calculated_profit(self, progress=0.0):
        return self._profit_frame(progress).profit

    def value_per_price_move(self, lot_value=None, price_move=1.0):
        lot = parse_positive_float(self.lot if lot_value is None else lot_value)
        if lot is None:
            return None
        if self.calc_mode == "跳动点值":
            tick_size = parse_positive_float(self.tick_size)
            tick_value = parse_positive_float(self.tick_value)
            if tick_size is None or tick_value is None:
                return None
            return (price_move / tick_size) * tick_value * lot
        contract = parse_positive_float(self.contract_size)
        if contract is None:
            return None
        return price_move * lot * contract

    def position_notional_value(self, price=None, progress=0.0):
        lot = parse_positive_float(self.lot)
        if lot is None:
            return None
        price = parse_float(price)
        if price is None:
            price = self.current_price_value(progress)
        if price is None:
            price = self.order_price()
        if price is None:
            return None
        if self.calc_mode == "跳动点值":
            contract = parse_positive_float(self.contract_size)
            if contract is None:
                return None
        else:
            contract = parse_positive_float(self.contract_size)
            if contract is None:
                return None
        return price * lot * contract

    def profit_breakdown(self, progress=0.0):
        frame = self._profit_frame(progress)
        open_price = frame.open_price
        current_price = frame.current_price
        if open_price is None or current_price is None:
            return None
        raw_diff = current_price - open_price
        profit_diff = -raw_diff if safe_side(self.side) == "SELL" else raw_diff
        return {
            "open_price": open_price,
            "current_price": current_price,
            "raw_diff": raw_diff,
            "profit_diff": profit_diff,
            "profit": frame.profit,
            "open_notional": self.position_notional_value(open_price, progress),
            "current_notional": self.position_notional_value(current_price, progress),
            "price_source": "Ask" if safe_side(self.side) == "SELL" else "Bid",
        }

    def calibrate_spec_from_profit(self, reference_profit, progress=0.0):
        reference_profit = parse_money_text(reference_profit)
        lot = parse_positive_float(self.lot)
        breakdown = self.profit_breakdown(progress)
        if reference_profit is None:
            return None, "请填写 MT5 原生虚线上的浮盈金额。"
        if lot is None:
            return None, "手数无效，不能校准。"
        if not breakdown:
            return None, "缺少下单价或现价，不能校准。"
        profit_diff = breakdown["profit_diff"]
        if abs(profit_diff) < 1e-12:
            return None, "下单价和现价没有价差，不能反推规格。"
        if self.calc_mode == "跳动点值":
            tick_size = parse_positive_float(self.tick_size)
            if tick_size is None:
                return None, "每跳价格无效，不能反推每跳价值。"
            value = reference_profit * tick_size / (profit_diff * lot)
            if not math.isfinite(value) or value <= 0:
                return None, "参考浮盈和价差方向不一致，请检查 BUY/SELL、下单价和 Bid/Ask。"
            return {"field": "tick_value", "value": value}, ""
        value = reference_profit / (profit_diff * lot)
        if not math.isfinite(value) or value <= 0:
            return None, "参考浮盈和价差方向不一致，请检查 BUY/SELL、下单价和 Bid/Ask。"
        return {"field": "contract_size", "value": value}, ""

    def current_amount_text(self, progress=0.0):
        return format_money(self.calculated_profit(progress))

    def amount_with_currency_text(self, progress=0.0):
        return self._with_currency(self.current_amount_text(progress))

    def _with_currency(self, amount_text):
        if amount_text == "待计算":
            return amount_text
        return f"{amount_text} {self.currency}"

    def side_color(self):
        return DEFAULT_BUY_COLOR if safe_side(self.side) == "BUY" else DEFAULT_SELL_COLOR

    def amount_color(self, progress=0.0):
        value = self.calculated_profit(progress)
        if value is None:
            return "#f59e0b"
        if value < 0:
            return "#d60000"
        return DEFAULT_BUY_COLOR

    def label(self, progress=0.0):
        frame = self._profit_frame(progress)
        if frame.pending:
            return pending_order_label_text(self)
        text = self._with_currency(format_money(frame.profit))
        return f"{safe_side(self.side)} {self.lot}, {text}"
