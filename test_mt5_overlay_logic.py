import importlib.util
import sys
import types
from pathlib import Path
import tempfile
import json

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("mt5_editor", ROOT / "mt5_video_overlay_editor.py")
ed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ed)
import vision as _vision
import export as _export
import playback as _playback
from trajectory import subframe_y, zero_phase_smooth

_PATCH_TARGET_MODULES = (_vision, _export, _playback)


class PatchProxyModule(types.ModuleType):
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for module in _PATCH_TARGET_MODULES:
            if hasattr(module, name):
                setattr(module, name, value)


ed.__class__ = PatchProxyModule


def test_order_label_uses_mt5_chart_regular_font():
    assert Path(ed.ORDER_LABEL_FONT_PATH).name == "Roboto-Regular.ttf"
    assert Path(ed.ORDER_LABEL_FONT_PATH).is_file()
    assert Path(ed.ROBOTO_BOLD).is_file()
    assert ed.ORDER_LABEL_PREVIEW_FONT_FAMILY == "Roboto"
    assert ed.ORDER_LABEL_PREVIEW_FONT_WEIGHT == "normal"


def test_tp_sl_drag_handle_stays_on_fixed_chart_midline_for_long_caption():
    frame = np.zeros((600, 1080, 3), dtype=np.uint8)
    result = ed.draw_trade_exit_line_cv(
        frame,
        0,
        900,
        901,
        300,
        "TP",
        "7471.37",
        "TP, +15 225.00 USD, 1522 points",
    )
    assert result["handle_x"] == 450
    assert result["line_y"] == 300


def test_tp_sl_line_is_hard_clipped_before_white_price_axis():
    frame = np.zeros((600, 1080, 3), dtype=np.uint8)
    result = ed.draw_trade_exit_line_cv(
        frame,
        0,
        300,
        160,
        300,
        "TP",
        "7471.37",
        "TP, +1 550.00 USD, 155 points",
    )
    assert result["line_bounds"] == (2, 157)
    green_bgr = np.array([75, 168, 56], dtype=np.uint8)
    mask = np.all(frame == green_bgr, axis=2)
    _ys, xs = np.where(mask)
    chart_xs = xs[xs < 160]
    assert len(chart_xs) > 0
    assert chart_xs.max() == 157


def test_tp_sl_line_hides_when_outside_chart_vertical_white_frame():
    frame = np.zeros((600, 1080, 3), dtype=np.uint8)
    result = ed.draw_trade_exit_line_cv(
        frame,
        0,
        900,
        901,
        501,
        "TP",
        "7471.37",
        "TP, +1 550.00 USD, 155 points",
        chart_top=100,
        chart_bottom=500,
    )
    assert result is None
    assert not np.any(frame)


def test_tp_sl_group_hides_when_caption_would_cross_upper_chart_frame():
    frame = np.zeros((600, 1080, 3), dtype=np.uint8)
    result = ed.draw_trade_exit_line_cv(
        frame,
        0,
        900,
        901,
        116,
        "TP",
        "7471.37",
        "TP, +1 550.00 USD, 155 points",
        chart_top=100,
        chart_bottom=500,
    )
    assert result is None
    assert not np.any(frame)


def test_tp_sl_group_hides_when_right_price_box_would_cross_lower_chart_frame():
    frame = np.zeros((600, 1080, 3), dtype=np.uint8)
    result = ed.draw_trade_exit_line_cv(
        frame,
        0,
        900,
        901,
        490,
        "TP",
        "7471.37",
        "TP, +1 550.00 USD, 155 points",
        chart_top=100,
        chart_bottom=500,
    )
    assert result is None
    assert not np.any(frame)


def test_chart_vertical_frame_detector_uses_inner_edges_not_static_bottom_ratio():
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    frame[100:104, :640] = 255
    frame[520:524, :640] = 255
    assert ed.VideoOverlayEditor._detect_chart_vertical_frame_bounds(frame, 640) == (104, 521)


def test_chart_bounds_rejects_interior_axis_false_positive():
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    frame[100:104, :666] = 255
    frame[520:524, :666] = 255

    class Probe:
        _detect_chart_vertical_frame_bounds = staticmethod(ed.VideoOverlayEditor._detect_chart_vertical_frame_bounds)

    previous = ed.price_axis_left_for_line
    try:
        ed.price_axis_left_for_line = lambda _frame: 560
        left, top, right, bottom = ed.VideoOverlayEditor._detect_chart_bounds(Probe(), frame)
        assert left == ed.CHART_LEFT_NORM
        assert right == ed.CHART_RIGHT_NORM
        assert round(top * frame.shape[0]) == 104
        assert round(bottom * frame.shape[0]) == 521
    finally:
        ed.price_axis_left_for_line = previous


def render_quote_test_frame(bid="3978.62", ask="3978.75", width=1080, height=2400):
    frame = np.full((height, width, 3), 255, dtype=np.uint8)
    blue = (242, 113, 11)
    frame[240:360, 0:305] = blue
    frame[240:360, 775:1080] = blue
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    regular = ImageFont.truetype(ed.ROBOTO_REGULAR, 34)
    bold_small = ImageFont.truetype(ed.ROBOTO_BOLD, 45)
    bold_big = ImageFont.truetype(ed.ROBOTO_BOLD, 70)

    def draw_quote(x, label, price):
        draw.text((x + 12, 248), label, font=regular, fill="white")
        head, tail = price[:-2], price[-2:]
        draw.text((x + 74, 291), head, font=bold_small, fill="white")
        head_w = draw.textbbox((0, 0), head, font=bold_small)[2]
        draw.text((x + 74 + head_w + 6, 274), tail, font=bold_big, fill="white")

    draw_quote(0, "SELL", bid)
    draw_quote(775, "BUY", ask)
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def render_dark_sp500_axis_frame(current_price="7472.53", width=1080, height=2048, tag_offset=0):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    axis_font = ImageFont.truetype(ed.ROBOTO_REGULAR, 38)
    tag_price_font = ImageFont.truetype(ed.ROBOTO_REGULAR, 34)
    tag_time_font = ImageFont.truetype(ed.ROBOTO_REGULAR, 24)
    axis_x = 892
    start_y = 186
    step = 87
    prices = ["7472.53", "7471.45", "7470.35", "7469.25", "7468.15", "7467.05", "7465.95", "7464.85", "7463.75"]
    for idx, price in enumerate(prices):
        draw.text((axis_x, start_y + step * idx), price, font=axis_font, fill="white")
    draw.rectangle((895, 168 + tag_offset, 1078, 252 + tag_offset), fill=(47, 175, 176), outline=(47, 175, 176))
    draw.text((912, 176 + tag_offset), current_price, font=tag_price_font, fill="white")
    draw.text((913, 214 + tag_offset), "12:46", font=tag_time_font, fill="white")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def make_item(side="BUY", order_price="4036.41", keyframes=None, y_norm=0.5):
    return ed.OverlayItem(
        1,
        side,
        "0.06",
        "0",
        "0",
        "USD",
        y_norm,
        "XAUUSD",
        "100",
        "4101.85",
        "3954.60",
        "",
        "",
        "3985.57",
        "3979.11",
        "3985.70",
        "3979.26",
        "合约量",
        "0.01",
        "1",
        order_price,
        keyframes,
    )


def test_bid_ask_profit_matches_reference():
    buy = make_item("BUY", "4036.41")
    sell = make_item("SELL", "4012.18")
    buy.sync_y_from_order_price()
    sell.sync_y_from_order_price()
    assert buy.current_amount_text(0) == "-305.04"
    assert sell.current_amount_text(0) == "+158.88"


def test_buy_limit_stays_pending_until_ask_reaches_limit_then_becomes_market_buy():
    item = make_item(
        "BUY",
        "100.00",
        [
            {"progress": 0.0, "bid": 100.15, "ask": 100.25, "created": 1},
            {"progress": 1.0, "bid": 99.75, "ask": 99.85, "created": 2},
        ],
    )
    item.order_kind = ed.ORDER_KIND_BUY_LIMIT

    assert 0.62 < item.pending_trigger_progress() < 0.64
    assert item.is_pending_at_progress(0.5) is True
    assert item.label(0.5) == "BUY LIMIT 0.06"
    assert item.can_calculate_profit(0.5) is False
    assert item.is_pending_at_progress(0.7) is False
    assert item.label(0.7).startswith("BUY 0.06,")
    assert item.current_amount_value(0.7) < 0


def test_sell_limit_uses_bid_for_trigger_and_does_not_revert_after_execution():
    item = make_item(
        "SELL",
        "100.00",
        [
            {"progress": 0.0, "bid": 99.70, "ask": 99.80, "created": 1},
            {"progress": 0.5, "bid": 100.20, "ask": 100.30, "created": 2},
            {"progress": 1.0, "bid": 99.90, "ask": 100.00, "created": 3},
        ],
    )
    item.order_kind = ed.ORDER_KIND_SELL_LIMIT

    assert 0.29 < item.pending_trigger_progress() < 0.31
    assert item.is_pending_at_progress(0.2) is True
    # Historical first-hit time is locked, so a later pullback cannot turn a
    # filled limit order back into a gray pending order.
    assert item.is_pending_at_progress(0.8) is False


def test_pending_limit_label_and_tag_use_neutral_mt5_palette():
    assert ed.safe_order_kind("BUY 限价委托") == ed.ORDER_KIND_BUY_LIMIT
    assert ed.order_kind_display_name(ed.ORDER_KIND_SELL_LIMIT) == "SELL 限价委托"
    item = make_item("BUY", "100.00")
    item.order_kind = ed.ORDER_KIND_BUY_LIMIT
    item._live_ask = "100.20"
    assert item.is_pending_at_progress(0.0) is True
    assert ed.pending_label_text(item) == "BUY LIMIT 0.06"
    assert ed.PENDING_ORDER_COLOR == "#707274"
    assert ed.PENDING_ORDER_LABEL_LEFT_OFFSET_PX == 4
    assert ed.PENDING_ORDER_LABEL_TRACKING_PX == 1.0


def test_lot_size_gold_scaling():
    values = []
    for lot in ("0.01", "0.05", "1"):
        item = ed.OverlayItem(
            1,
            "BUY",
            lot,
            "0",
            "0",
            "USD",
            0.5,
            "XAUUSD",
            "100",
            "4001",
            "3999",
            "",
            "",
            "4001",
            "4001",
            "4001.2",
            "4001.2",
            "合约量",
            "0.01",
            "1",
            "",
        )
        values.append(item.current_amount_text(0))
    assert values == ["+1.00", "+5.00", "+100.00"]


def test_btc_and_nas100_presets_are_editable_contract_templates():
    btc = ed.OverlayItem(
        1, "BUY", "0.05", "0", "0", "USD", 0.5,
        "BTCUSD", "1", "70001", "69999", "", "",
        "70001", "70001", "70001.5", "70001.5", "合约量", "1", "1", "",
    )
    nas = ed.OverlayItem(
        1, "BUY", "0.05", "0", "0", "USD", 0.5,
        "NAS100", "1", "20001", "19999", "", "",
        "20001", "20001", "20001.2", "20001.2", "合约量", "1", "1", "",
    )
    assert btc.current_amount_text(0) == "+0.05"
    assert nas.current_amount_text(0) == "+0.05"
    btc.contract_size = "10"
    nas.contract_size = "20"
    assert btc.current_amount_text(0) == "+0.50"
    assert nas.current_amount_text(0) == "+1.00"


def test_symbol_templates_show_profit_from_lot_and_contract_specs():
    gold = ed.OverlayItem(
        1, "BUY", "0.01", "0", "0", "USD", 0.5,
        "XAUUSD", "100", "4001", "3999", "", "",
        "4001", "4001", "4001.2", "4001.2", "合约量", "0.01", "1", "",
    )
    btc = ed.OverlayItem(
        1, "BUY", "0.05", "0", "0", "USD", 0.5,
        "BTCUSD", "1", "70001", "69999", "", "",
        "70001", "70001", "70001.5", "70001.5", "合约量", "1", "1", "",
    )
    nas = ed.OverlayItem(
        1, "BUY", "0.05", "0", "0", "USD", 0.5,
        "NAS100", "20", "20001", "19999", "", "",
        "20001", "20001", "20001.2", "20001.2", "合约量", "1", "1", "",
    )
    assert gold.value_per_price_move("0.01") == 1
    assert gold.value_per_price_move("0.05") == 5
    assert gold.value_per_price_move("1") == 100
    assert btc.value_per_price_move("0.05") == 0.05
    assert nas.value_per_price_move("0.05") == 1


def test_tick_value_mode_uses_tick_size_and_lot():
    item = ed.OverlayItem(
        1, "BUY", "0.05", "0", "0", "USD", 0.5,
        "NAS100", "1", "20001", "19999", "", "",
        "20001", "20001", "20001.2", "20001.2", "跳动点值", "0.25", "5", "",
    )
    assert item.current_amount_text(0) == "+1.00"
    assert item.value_per_price_move("1") == 20


def test_parse_float_rejects_nan_and_infinity():
    assert ed.parse_float("nan") is None
    assert ed.parse_float("inf") is None
    assert ed.parse_float("-inf") is None
    assert ed.parse_positive_float("nan") is None
    assert ed.format_money(float("nan")) == "待计算"


def test_capture_metadata_rejects_non_finite_values():
    class BadMetadataCap:
        def get(self, prop):
            if prop == ed.cv2.CAP_PROP_FPS:
                return float("nan")
            if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                return float("inf")
            if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                return float("nan")
            if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                return -100
            return 0

    metadata = ed.capture_metadata(BadMetadataCap(), fallback_fps=25, fallback_frame_count=300)
    assert metadata["fps"] == 25
    assert metadata["frame_count"] == 300
    assert metadata["width"] == 0
    assert metadata["height"] == 0
    assert metadata["duration_sec"] == 12


def test_invalid_contract_or_tick_specs_cannot_generate_profit():
    contract_item = make_item("BUY", "4036.41")
    contract_item.contract_size = "-100"
    assert contract_item.calculated_profit(0) is None
    assert contract_item.current_amount_text(0) == "待计算"
    assert contract_item.value_per_price_move("0.05") is None

    tick_item = make_item("BUY", "4036.41")
    tick_item.calc_mode = "跳动点值"
    tick_item.tick_size = "0"
    tick_item.tick_value = "5"
    assert tick_item.calculated_profit(0) is None
    tick_item.tick_size = "0.25"
    tick_item.tick_value = "-5"
    assert tick_item.calculated_profit(0) is None


def test_non_finite_inputs_cannot_generate_profit_text():
    item = make_item("BUY", "4036.41")
    item.lot = "nan"
    assert item.current_amount_text(0) == "待计算"
    item.lot = "0.06"
    item.bid_price_start = "inf"
    assert item.current_amount_text(0) == "待计算"
    item.bid_price_start = "3985.57"
    item.order_price_text = "-inf"
    assert item.current_amount_text(0) == "待计算"


def test_missing_trade_prices_show_pending_instead_of_manual_amount():
    item = ed.OverlayItem(
        1, "BUY", "0.05", "999", "1000", "USD", 0.5,
        "XAUUSD", "100", "", "", "", "", "", "", "", "", "合约量", "0.01", "1", "",
    )
    assert item.current_amount_text(0) == "待计算"
    assert item.amount_with_currency_text(0) == "待计算"
    assert item.label(0) == "BUY 0.05, 待计算"
    assert item.amount_color(0) == "#f59e0b"


def test_total_profit_ignores_pending_and_manual_amounts():
    app = object.__new__(ed.VideoOverlayEditor)
    calculated = make_item("BUY", "4036.41")
    pending_manual = ed.OverlayItem(
        2, "SELL", "0.05", "999", "1000", "USD", 0.5,
        "XAUUSD", "100", "", "", "", "", "", "", "", "", "合约量", "0.01", "1", "",
    )

    total = ed.VideoOverlayEditor.total_profit_value(app, [calculated, pending_manual], lambda _item: 0)

    assert total == calculated.current_amount_value(0)
    assert ed.VideoOverlayEditor.total_profit_value(app, [pending_manual], lambda _item: 0) is None


def test_amount_with_currency_only_adds_currency_for_calculated_values():
    item = make_item("SELL", "4012.18")
    assert item.amount_with_currency_text(0) == "+158.88 USD"
    assert item.label(0) == "SELL 0.06, +158.88 USD"


def test_label_side_advance_aligns_buy_and_sell_amount_columns():
    assert ed.label_side_advance_text("BUY", "0.06") == ed.label_side_advance_text("SELL", "0.06")
    assert ed.label_side_text("BUY", "0.06") == "BUY 0.06,"
    assert ed.label_side_text("SELL", "0.06") == "SELL 0.06,"


def test_parse_money_text_accepts_mt5_style_amounts():
    assert ed.parse_money_text("+158.88 USD") == 158.88
    assert ed.parse_money_text("-305.04 usd") == -305.04
    assert ed.parse_money_text("1,234.50") == 1234.50
    assert ed.parse_money_text("无金额") is None


def test_tcl_tk_validation_rejects_version_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tcl_dir = root / "tcl8.6"
        tk_dir = root / "tk8.6"
        ttk_dir = tk_dir / "ttk"
        ttk_dir.mkdir(parents=True)
        tcl_dir.mkdir(parents=True)
        (tcl_dir / "init.tcl").write_text("package require -exact Tcl 8.6.15\n", encoding="utf-8")
        (tk_dir / "tk.tcl").write_text("", encoding="utf-8")
        (tk_dir / "button.tcl").write_text("", encoding="utf-8")
        (ttk_dir / "button.tcl").write_text("", encoding="utf-8")

        assert ed._valid_tcl_tk_dirs(str(tcl_dir), str(tk_dir), "8.6.15") is True
        assert ed._valid_tcl_tk_dirs(str(tcl_dir), str(tk_dir), "8.6.12") is False


def test_source_tcl_tk_environment_does_not_keep_bad_overrides():
    original_tcl = ed.os.environ.get("TCL_LIBRARY")
    original_tk = ed.os.environ.get("TK_LIBRARY")
    try:
        ed.os.environ["TCL_LIBRARY"] = "bad"
        ed.os.environ["TK_LIBRARY"] = "bad"
        tcl_dir, tk_dir = ed.ensure_tcl_tk_environment()
        assert tcl_dir and tk_dir
        assert ed.os.environ.get("TCL_LIBRARY") != "bad"
        assert ed.os.environ.get("TK_LIBRARY") != "bad"
    finally:
        if original_tcl is None:
            ed.os.environ.pop("TCL_LIBRARY", None)
        else:
            ed.os.environ["TCL_LIBRARY"] = original_tcl
        if original_tk is None:
            ed.os.environ.pop("TK_LIBRARY", None)
        else:
            ed.os.environ["TK_LIBRARY"] = original_tk


def test_recognize_bid_ask_from_mt5_quote_panels():
    frame = render_quote_test_frame()
    boxes = ed.locate_quote_panels(frame)
    assert len(boxes) == 2
    assert ed.recognize_bid_ask_from_frame(frame) == (3978.62, 3978.75)


def test_recognize_bid_ask_returns_none_when_panels_missing():
    frame = np.full((600, 800, 3), 255, dtype=np.uint8)
    assert ed.locate_quote_panels(frame) == []
    assert ed.recognize_bid_ask_from_frame(frame) == (None, None)


def test_recognize_current_price_tag_uses_green_mt5_marker():
    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    frame[50:120, 245:315] = (145, 165, 47)
    original = ed.run_ocr
    try:
        ed.run_ocr = lambda _crop: [
            {"text": "4325.31", "score": 0.9, "x1": 4, "y1": 5, "x2": 64, "y2": 25},
            {"text": "14:52", "score": 0.8, "x1": 4, "y1": 32, "x2": 48, "y2": 52},
        ]
        assert ed.recognize_current_price_tag(frame) == 4325.31
    finally:
        ed.run_ocr = original


def test_dark_mode_current_price_tag_and_axis_are_recognized():
    frame = render_dark_sp500_axis_frame()
    assert ed.recognize_current_price_tag_template_only(frame) == 7472.53
    axis = ed.fit_price_axis_from_ocr(frame)
    assert axis is not None
    top_price = ed.price_from_axis_fit(axis, int(frame.shape[0] * ed.CHART_TOP_NORM))
    bottom_price = ed.price_from_axis_fit(axis, int(frame.shape[0] * ed.CHART_BOTTOM_NORM))
    assert top_price is not None and 7473.5 > top_price > 7471.0
    assert bottom_price is not None and 7460.5 > bottom_price > 7445.0


def test_axis_fit_rejects_price_axis_outside_active_symbol_range():
    valid = {
        "scale": -0.031,
        "offset": 7504.0,
        "points": [(310.0, 7494.39), (1800.0, 7448.20)],
    }
    bad = {
        "scale": -0.0650406504,
        "offset": 1342.6861789,
        "points": [(720.0, 1295.86), (1450.0, 1248.38)],
    }
    assert ed.axis_fit_matches_symbol_price_range(valid, "SP500", 290, 2050) is True
    assert ed.axis_fit_matches_symbol_price_range(bad, "SP500", 290, 2050) is False


def test_dark_mode_effective_price_falls_back_to_right_tag_without_quote_panels():
    frame = render_dark_sp500_axis_frame(current_price="7461.03")
    bid, ask = ed.recognize_effective_bid_ask_from_frame(frame)
    assert bid == 7461.03
    assert ask == 7461.03


def test_dark_mode_quiet_sync_uses_lightweight_tag_price():
    frame = render_dark_sp500_axis_frame(current_price="7453.78")
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_heavy = ed.call_current_market_price
    original_tag = ed.recognize_current_price_tag_template_only
    try:
        app.current_frame_bgr = frame
        app.current_frame_index = 12
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "SP500", "1", "7472.55", "7448.15", "", "",
            "", "", "", "", "合约量", "1", "1", "7451.75",
        )
        app.items = [item]
        ed.call_current_market_price = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("heavy OCR should not run"))
        ed.recognize_current_price_tag_template_only = lambda _frame: 7453.78

        changed = app.sync_items_from_frame_quiet(frame, force=True, frame_key=12, sync_axis=False, sync_market=True)

        assert changed is True
        assert item.current_price_value(0) == 7453.78
        assert item.current_amount_text(0) != "待计算"
    finally:
        ed.call_current_market_price = original_heavy
        ed.recognize_current_price_tag_template_only = original_tag
        app.destroy()


def test_dark_axis_without_hint_avoids_two_point_digit_misread(monkeypatch):
    # Match the quote to the fixture axis (1.10 per 87 px).
    shift = round((7472.55 - 7461.03) * 87 / 1.10)
    frame = render_dark_sp500_axis_frame(current_price="7461.03", tag_offset=shift)
    monkeypatch.setattr(ed, "recognize_current_price_tag_template_only", lambda _frame: None)
    axis = ed.fit_price_axis_from_ocr(frame)
    assert axis is not None
    assert abs(ed.price_from_axis_fit(axis, 206 + shift) - 7461.03) < 0.5


def test_quiet_sync_falls_back_to_full_green_tag_when_template_misses():
    frame = render_dark_sp500_axis_frame(current_price="7461.03")
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_template = ed.recognize_current_price_tag_template_only
    original_full = ed.recognize_current_price_tag
    original_market = ed.call_current_market_price
    try:
        app.symbol_var.set("SP500")
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "SP500", "100", "", "", "", "", "", "", "", "", "合约量", "0.1", "10", "7450.00",
        )
        app.items = [item]
        ed.recognize_current_price_tag_template_only = lambda _frame: None
        ed.recognize_current_price_tag = lambda _frame, axis_fit=None: 7461.03
        ed.call_current_market_price = lambda _frame, axis_fit=None: None

        changed = app.sync_items_from_frame_quiet(frame, force=True, frame_key="full-tag-fallback", sync_axis=True, sync_market=True)

        assert changed is True
        assert item.current_price_value(0) == 7461.03
        assert item.current_amount_text(0) == "+1 103.00"
    finally:
        ed.recognize_current_price_tag_template_only = original_template
        ed.recognize_current_price_tag = original_full
        ed.call_current_market_price = original_market
        app.destroy()


def test_quiet_sync_uses_price_line_precision_without_changing_visible_tag():
    frame = render_dark_sp500_axis_frame(current_price="7472.53")
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_template = ed.recognize_current_price_tag_template_only
    try:
        app.symbol_var.set("SP500")
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "SP500", "100", "", "", "", "", "", "", "", "", "合约量", "0.1", "10", "7450.00",
        )
        app.items = [item]
        app.authoritative_current_line_price = lambda _frame, _axis: 7472.5346
        ed.recognize_current_price_tag_template_only = lambda _frame: 7472.53

        app.sync_items_from_frame_quiet(frame, force=True, frame_key="precise-tag", sync_axis=True, sync_market=True)

        assert round(item.current_price_value(0), 4) == 7472.5346
        assert format(item.current_price_value(0), ".2f") == "7472.53"
        assert item.current_amount_text(0) == "+2 253.46"
    finally:
        ed.recognize_current_price_tag_template_only = original_template
        app.destroy()


def test_auto_detect_prefers_current_price_tag_for_buy_profit_direction():
    frame = np.full((400, 600, 3), 255, dtype=np.uint8)
    originals = (
        ed.recognize_bid_ask_from_frame,
        ed.recognize_current_price_tag,
        ed.fit_price_axis_from_ocr,
        ed.detect_trade_label_candidates,
    )
    try:
        ed.recognize_bid_ask_from_frame = lambda _frame: (4317.00, 4317.20)
        ed.recognize_current_price_tag = lambda _frame, axis_fit=None: 4325.31
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4334.0}
        ed.detect_trade_label_candidates = lambda _frame, chart_bounds=None: [
            {
                "side": "BUY",
                "line_y": 128,
                "chart_top": 40,
                "chart_bottom": 340,
                "text": "BUY 0.06, -21.72 USD",
                "compact": "BUY0.06,-21.72USD",
                "score": 0.9,
                "x1": 8,
                "y1": 120,
                "x2": 220,
                "y2": 136,
            }
        ]
        result = ed.auto_detect_trade_state(frame, side_hint="BUY", lot="0.06", symbol="XAUUSD")
        item = result["items"][0]["item"]
        assert result["bid"] == 4325.31
        assert item.order_price_text == "4321.20"
        assert item.current_amount_text(0) == "+24.66"
    finally:
        (
            ed.recognize_bid_ask_from_frame,
            ed.recognize_current_price_tag,
            ed.fit_price_axis_from_ocr,
            ed.detect_trade_label_candidates,
        ) = originals


def test_effective_bid_ask_prefers_green_current_price_tag():
    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    original_bid_ask = ed.recognize_bid_ask_from_frame
    original_tag = ed.recognize_current_price_tag
    try:
        ed.recognize_bid_ask_from_frame = lambda _frame: (4317.00, 4317.20)
        ed.recognize_current_price_tag = lambda _frame, axis_fit=None: 4325.31
        bid, ask = ed.recognize_effective_bid_ask_from_frame(frame)
        assert bid == 4325.31
        assert ask == 4325.31
    finally:
        ed.recognize_bid_ask_from_frame = original_bid_ask
        ed.recognize_current_price_tag = original_tag


def test_effective_bid_ask_falls_back_to_horizontal_cursor_line():
    frame = np.full((300, 400, 3), 255, dtype=np.uint8)
    frame[150:152, 20:300] = (60, 60, 230)
    original_bid_ask = ed.recognize_bid_ask_from_frame
    original_tag = ed.recognize_current_price_tag
    original_axis = ed.fit_price_axis_from_ocr
    original_axis_left = ed.price_axis_left_from_ocr
    try:
        ed.recognize_bid_ask_from_frame = lambda _frame: (None, None)
        ed.recognize_current_price_tag = lambda _frame, axis_fit=None: None
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4340.0}
        ed.price_axis_left_from_ocr = lambda _frame: 320
        assert ed.recognize_effective_bid_ask_from_frame(frame) == (4325.0, 4325.0)
    finally:
        ed.recognize_bid_ask_from_frame = original_bid_ask
        ed.recognize_current_price_tag = original_tag
        ed.fit_price_axis_from_ocr = original_axis
        ed.price_axis_left_from_ocr = original_axis_left


def test_sell_profit_uses_current_price_tag_not_quote_panel_ask():
    frame = np.full((400, 600, 3), 255, dtype=np.uint8)
    originals = (
        ed.recognize_bid_ask_from_frame,
        ed.recognize_current_price_tag,
        ed.fit_price_axis_from_ocr,
        ed.detect_trade_label_candidates,
    )
    try:
        ed.recognize_bid_ask_from_frame = lambda _frame: (4317.00, 4317.20)
        ed.recognize_current_price_tag = lambda _frame, axis_fit=None: 4325.31
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4334.0}
        ed.detect_trade_label_candidates = lambda _frame, chart_bounds=None: [
            {
                "side": "SELL",
                "line_y": 128,
                "chart_top": 40,
                "chart_bottom": 340,
                "text": "SELL 0.06, -24.66 USD",
                "compact": "SELL0.06,-24.66USD",
                "score": 0.9,
                "x1": 8,
                "y1": 120,
                "x2": 220,
                "y2": 136,
            }
        ]
        result = ed.auto_detect_trade_state(frame, side_hint="SELL", lot="0.06", symbol="XAUUSD")
        item = result["items"][0]["item"]
        assert result["bid"] == 4325.31
        assert result["ask"] == 4325.31
        assert item.order_price_text == "4321.20"
        assert item.current_amount_text(0) == "-24.66"
    finally:
        (
            ed.recognize_bid_ask_from_frame,
            ed.recognize_current_price_tag,
            ed.fit_price_axis_from_ocr,
            ed.detect_trade_label_candidates,
        ) = originals


def test_auto_detect_trade_state_reuses_axis_for_current_price():
    frame = np.full((400, 600, 3), 255, dtype=np.uint8)
    originals = (
        ed.fit_price_axis_from_ocr,
        ed.recognize_current_price_tag,
        ed.recognize_current_price_from_line,
        ed.recognize_bid_ask_from_frame,
        ed.detect_trade_label_candidates,
    )
    try:
        calls = {"axis": 0, "tag_axis": None}

        def fake_axis(_frame):
            calls["axis"] += 1
            return {"scale": -0.1, "offset": 4334.0}

        def fake_tag(_frame, axis_fit=None):
            calls["tag_axis"] = axis_fit
            return 4325.31

        ed.fit_price_axis_from_ocr = fake_axis
        ed.recognize_current_price_tag = fake_tag
        ed.recognize_current_price_from_line = lambda _frame, axis_fit=None: None
        ed.recognize_bid_ask_from_frame = lambda _frame: (4317.00, 4317.20)
        ed.detect_trade_label_candidates = lambda _frame, chart_bounds=None: [
            {
                "side": "BUY",
                "line_y": 128,
                "chart_top": 40,
                "chart_bottom": 340,
                "text": "BUY 0.06, -21.72 USD",
                "compact": "BUY0.06,-21.72USD",
                "score": 0.9,
                "x1": 8,
                "y1": 120,
                "x2": 220,
                "y2": 136,
            }
        ]

        result = ed.auto_detect_trade_state(frame, side_hint="BUY", lot="0.06", symbol="XAUUSD")

        assert calls["axis"] == 1
        assert calls["tag_axis"] == {"scale": -0.1, "offset": 4334.0}
        assert result["bid"] == 4325.31
        assert result["ask"] == 4325.31
        assert result["items"][0]["item"].current_amount_text(0) == "+24.66"
    finally:
        (
            ed.fit_price_axis_from_ocr,
            ed.recognize_current_price_tag,
            ed.recognize_current_price_from_line,
            ed.recognize_bid_ask_from_frame,
            ed.detect_trade_label_candidates,
        ) = originals


def test_current_price_tag_falls_back_to_right_ocr_near_green_marker():
    frame = np.full((481, 1336, 3), 255, dtype=np.uint8)
    frame[112:170, 582:687] = (145, 165, 47)
    original = ed.run_ocr
    try:
        ed.run_ocr = lambda _frame: [
            {"text": "4330.21", "score": 0.80, "x1": 584, "y1": 1, "x2": 673, "y2": 16},
            {"text": "4325.31", "score": 0.81, "x1": 589, "y1": 117, "x2": 682, "y2": 139},
            {"text": "14:52", "score": 0.76, "x1": 588, "y1": 145, "x2": 652, "y2": 167},
            {"text": "4323.46", "score": 0.74, "x1": 584, "y1": 169, "x2": 675, "y2": 185},
        ]
        assert ed.recognize_current_price_tag(frame) == 4325.31
    finally:
        ed.run_ocr = original


def test_current_price_green_tag_template_fallback_without_ocr():
    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    frame[60:150, 180:315] = (145, 165, 47)
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    price_font = ImageFont.truetype(ed.ROBOTO_BOLD, 36)
    time_font = ImageFont.truetype(ed.ROBOTO_REGULAR, 30)
    draw.text((190, 64), "4325.31", font=price_font, fill="white")
    draw.text((190, 105), "14:52", font=time_font, fill="white")
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    original = ed.run_ocr
    try:
        ed.run_ocr = lambda _frame: []
        assert ed.recognize_current_market_price(frame) == 4325.31
    finally:
        ed.run_ocr = original


def test_current_market_price_ignores_tiny_partial_tag_ocr():
    frame = np.full((140, 300, 3), 255, dtype=np.uint8)
    frame[0:42, 204:296] = (145, 165, 47)
    original = ed.run_ocr

    def fake_ocr(crop):
        h, w = crop.shape[:2]
        if h < 60 and w < 120:
            return [{"text": "83", "score": 0.85, "x1": 50, "y1": 2, "x2": 82, "y2": 18}]
        return [
            {"text": "4326.83", "score": 0.74, "x1": 210, "y1": 1, "x2": 294, "y2": 13},
            {"text": "10:17", "score": 0.73, "x1": 211, "y1": 23, "x2": 268, "y2": 41},
        ]

    try:
        ed.run_ocr = fake_ocr
        assert ed.recognize_current_market_price(frame) == 4326.83
    finally:
        ed.run_ocr = original


def test_calibrate_contract_size_from_reference_profit():
    item = make_item("BUY", "4036.41")
    item.contract_size = "1"
    result, error = item.calibrate_spec_from_profit("-305.04 USD", 0)
    assert error == ""
    assert result["field"] == "contract_size"
    assert round(result["value"], 6) == 100


def test_calibrate_tick_value_from_reference_profit():
    item = make_item("SELL", "4012.18")
    item.calc_mode = "跳动点值"
    item.tick_size = "0.01"
    item.tick_value = "0.01"
    result, error = item.calibrate_spec_from_profit("+158.88 USD", 0)
    assert error == ""
    assert result["field"] == "tick_value"
    assert round(result["value"], 6) == 1


def test_calibrate_rejects_profit_with_wrong_direction():
    item = make_item("BUY", "4036.41")
    result, error = item.calibrate_spec_from_profit("+305.04", 0)
    assert result is None
    assert "方向不一致" in error


def test_zero_or_negative_lot_cannot_generate_profit():
    zero_lot = make_item("BUY", "4036.41")
    zero_lot.lot = "0"
    negative_lot = make_item("SELL", "4012.18")
    negative_lot.lot = "-0.05"
    assert zero_lot.calculated_profit(0) is None
    assert zero_lot.current_amount_text(0) == "待计算"
    assert negative_lot.calculated_profit(0) is None
    assert negative_lot.current_amount_text(0) == "待计算"
    assert zero_lot.value_per_price_move("0") is None


def test_calc_check_names_missing_inputs_and_formula():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = ed.OverlayItem(
            1, "SELL", "0.05", "0", "0", "USD", 0.5,
            "BTCUSD", "1", "", "", "", "", "", "", "", "", "合约量", "1", "1", "",
        )
        text = app.calc_check_text(item, 0)
        assert "金额校验：BTCUSD  价格移动1.00时，当前0.05手=+0.05 USD；0.01手=+0.01 USD；0.05手=+0.05 USD；1手=+1.00 USD" in text
        assert "公式：价差 * 手数 * 每手合约量" in text
        assert "当前SELL按 Ask 计算" in text
        assert "缺少下单价、Ask" in text
        assert "待计算" in text
    finally:
        app.destroy()


def test_calc_check_flags_zero_lot_as_missing_input():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("BUY", "4036.41")
        item.lot = "0"
        text = app.calc_check_text(item, 0)
        assert "缺少手数" in text
        assert "待计算" in text
    finally:
        app.destroy()


def test_calc_check_flags_invalid_contract_and_tick_specs():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        contract_item = make_item("BUY", "4036.41")
        contract_item.contract_size = "0"
        contract_text = app.calc_check_text(contract_item, 0)
        assert "缺少每手合约量" in contract_text

        tick_item = make_item("BUY", "4036.41")
        tick_item.calc_mode = "跳动点值"
        tick_item.tick_size = "0.25"
        tick_item.tick_value = "-5"
        tick_text = app.calc_check_text(tick_item, 0)
        assert "缺少跳动点值参数" in tick_text
    finally:
        app.destroy()


def test_calc_check_uses_chinese_tick_wording():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("BUY", "4036.41")
        item.calc_mode = "跳动点值"
        text = app.calc_check_text(item, 0)
        assert "每跳价格" in text
        assert "每跳价值" in text
        assert "Tick Size" not in text
        assert "Tick Value" not in text
    finally:
        app.destroy()


def test_calc_check_shows_gold_lot_value_scale():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("BUY", "4036.41")
        text = app.calc_check_text(item, 0)
        assert "金额校验：XAUUSD  价格移动1.00时，当前0.06手=+6.00 USD；0.01手=+1.00 USD；0.05手=+5.00 USD；1手=+100.00 USD" in text
    finally:
        app.destroy()


def test_visible_tick_field_labels_are_chinese():
    source = (ROOT / "mt5_video_overlay_editor.py").read_text(encoding="utf-8")
    assert '"Tick Size"' not in source
    assert '"Tick Value"' not in source
    assert "每跳价格" in source
    assert "每跳价值" in source


def test_symbol_aliases_apply_presets_without_case_sensitivity():
    assert ed.canonical_symbol("gold") == "XAUUSD"
    assert ed.canonical_symbol("btcusdt") == "BTCUSD"
    assert ed.canonical_symbol("us100.cash") == "NAS100"
    assert ed.canonical_symbol("us500.cash") == "SP500"
    assert ed.canonical_symbol("spx500") == "SP500"


def test_manual_symbol_change_applies_preset_once():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.contract_size_var.set("100")
        app.symbol_var.set("btc")
        app.on_form_change()
        assert app.symbol_var.get() == "BTCUSD"
        assert app.contract_size_var.get() == "1"
        app.contract_size_var.set("7")
        app.on_form_change()
        assert app.contract_size_var.get() == "7"
    finally:
        app.destroy()


def test_apply_form_normalizes_invalid_side_value():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = app._create_item("SELL", 0.5, use_form_order_price=False)
        app.select_item(item.item_id)
        app.side_var.set("bad")
        app.apply_form()
        assert item.side == "BUY"
        assert item.label(0).startswith("BUY")
    finally:
        app.destroy()


def test_reference_profit_button_updates_selected_contract_size():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        app.select_item(item.item_id)
        app.order_price_var.set("4036.41")
        app.lot_var.set("0.06")
        app.contract_size_var.set("1")
        app.bid_price_start_var.set("3985.57")
        app.bid_price_end_var.set("3985.57")
        app.reference_profit_var.set("-305.04 USD")
        assert app.calibrate_selected_from_reference() is True
        assert app.contract_size_var.get() == "100"
        assert item.contract_size == "100"
        assert item.current_amount_text(0) == "-305.04"
        assert "已按 MT5 参考浮盈校准每手合约量" in app.status_var.get()
    finally:
        app.destroy()


def test_recognize_current_bid_ask_button_updates_form_prices():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_tag = ed.recognize_current_price_tag
    try:
        ed.recognize_current_price_tag = lambda _frame, axis_fit=None: None
        app.current_frame_bgr = render_quote_test_frame()
        assert app.recognize_current_bid_ask() is True
        assert app.bid_price_start_var.get() == "3978.62"
        assert app.ask_price_start_var.get() == "3978.75"
        assert "已识别当前报价" in app.status_var.get()
    finally:
        ed.recognize_current_price_tag = original_tag
        app.destroy()


def test_recognize_current_bid_ask_button_keeps_values_on_failure():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.bid_price_start_var.set("1")
        app.ask_price_start_var.set("2")
        app.current_frame_bgr = np.full((600, 800, 3), 255, dtype=np.uint8)
        assert app.recognize_current_bid_ask() is False
        assert app.bid_price_start_var.get() == "1"
        assert app.ask_price_start_var.get() == "2"
    finally:
        app.destroy()


def test_auto_detect_updates_existing_line_when_only_current_price_is_found():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_auto_detect = ed.auto_detect_trade_state
    try:
        app.current_frame_bgr = np.full((400, 600, 3), 255, dtype=np.uint8)
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        item.order_price_text = "4321.20"
        item.bid_price_start = ""
        item.ask_price_start = ""
        app.select_item(item.item_id)
        assert item.current_amount_text(0) == "待计算"
        ed.auto_detect_trade_state = lambda *args, **kwargs: {
            "bid": 4326.87,
            "ask": 4326.87,
            "current_tag_price": 4326.87,
            "axis_fit": None,
            "candidates": [],
            "items": [],
        }
        assert app.auto_detect_current_frame() is True
        assert len(app.items) == 1
        assert app.items[0].item_id == item.item_id
        assert app.items[0].current_amount_text(0) == "+34.02"
        assert "已按现有虚线位置重算浮盈" in app.status_var.get()
    finally:
        ed.auto_detect_trade_state = original_auto_detect
        app.destroy()


def test_auto_detect_current_frame_updates_existing_line_before_trade_ocr():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_auto_detect = ed.auto_detect_trade_state
    original_effective = ed.recognize_effective_bid_ask_from_frame
    original_axis = ed.fit_price_axis_from_ocr
    original_market = ed.recognize_current_market_price
    try:
        app.current_frame_bgr = np.full((400, 600, 3), 255, dtype=np.uint8)
        app.chart_bounds_norm = (0, 0, 1, 1)
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        item.order_price_text = "4321.20"
        app.select_item(item.item_id)
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4400.0}
        ed.recognize_current_market_price = lambda _frame: 4326.79
        ed.recognize_effective_bid_ask_from_frame = lambda _frame: (None, None)
        ed.auto_detect_trade_state = lambda *args, **kwargs: {
            "bid": None,
            "ask": None,
            "current_tag_price": None,
            "axis_fit": None,
            "candidates": [],
            "items": [],
        }
        assert app.auto_detect_current_frame() is True
        assert len(app.items) == 1
        assert app.items[0].order_price_text == "4321.20"
        assert app.items[0].y_norm == 1.0
        assert app.items[0].current_amount_text(0) == "+33.54"
        assert "已识别当前报价并更新现有虚线" in app.auto_summary_var.get()
    finally:
        ed.auto_detect_trade_state = original_auto_detect
        ed.recognize_effective_bid_ask_from_frame = original_effective
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_current_market_price = original_market
        app.destroy()


class QuoteFakeCap:
    def __init__(self, frames, fps=10):
        self.frames = frames
        self.fps = fps
        self.pos = 0
        self.opened = True

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == ed.cv2.CAP_PROP_FPS:
            return self.fps
        if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
            return len(self.frames)
        if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
            return self.frames[0].shape[1]
        if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
            return self.frames[0].shape[0]
        return 0

    def set(self, prop, value):
        if prop == ed.cv2.CAP_PROP_POS_FRAMES:
            self.pos = int(round(value))
        return True

    def read(self):
        if self.pos < 0 or self.pos >= len(self.frames):
            return False, None
        frame = self.frames[self.pos]
        self.pos += 1
        return True, frame.copy()

    def release(self):
        self.opened = False


def test_toggle_play_restarts_from_beginning_after_video_end():
    frames = [
        np.full((20, 30, 3), 10, dtype=np.uint8),
        np.full((20, 30, 3), 20, dtype=np.uint8),
        np.full((20, 30, 3), 30, dtype=np.uint8),
    ]
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = QuoteFakeCap(frames, fps=10)
        app.frame_count = len(frames)
        app.fps = 10
        app.duration_sec = 0.3
        app.current_frame_index = len(frames) - 1
        app.capture.pos = len(frames)
        app.items = [make_item()]
        app.after = lambda *_args, **_kwargs: "after-id"
        app.after_cancel = lambda *_args, **_kwargs: None
        app.sync_market_from_current_frame_realtime = lambda *args, **kwargs: None
        app.redraw = lambda: None
        app.start_preview_audio = lambda: True

        app.toggle_play()

        assert app.playing is True
        assert app.current_frame_index == 1
        assert int(app.current_frame_bgr[0, 0, 0]) == 20
    finally:
        app.destroy()


def test_preview_playback_starts_and_stops_audio_process():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_ffplay = ed.ffplay_executable
    original_popen = ed.subprocess.Popen
    try:
        app.video_path = "demo.mp4"
        app.fps = 10
        app.current_frame_index = 25
        calls = []

        class FakeProcess:
            def __init__(self):
                self.terminated = False
                self.killed = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.killed = True

        fake_process = FakeProcess()
        ed.ffplay_executable = lambda: "ffplay.exe"

        def fake_popen(command, **_kwargs):
            calls.append(command)
            return fake_process

        ed.subprocess.Popen = fake_popen
        assert app.start_preview_audio() is True
        assert app.audio_process is fake_process
        assert "-ss" in calls[0]
        assert "2.500000" in calls[0]

        app.stop_preview_audio()
        assert app.audio_process is None
        assert fake_process.terminated is True
    finally:
        ed.ffplay_executable = original_ffplay
        ed.subprocess.Popen = original_popen
        app.destroy()


def test_destroy_stops_preview_audio_and_pending_playback_timer():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    cancelled = []
    destroyed = False
    try:
        class FakeProcess:
            def __init__(self):
                self.terminated = False
                self.killed = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.killed = True

        fake_process = FakeProcess()
        app.audio_process = fake_process
        app.after_job = "playback-timer"
        app.after_cancel = lambda job: cancelled.append(job)
        app.destroy()
        destroyed = True
        assert fake_process.terminated is True
        assert app.audio_process is None
        assert cancelled == ["playback-timer"]
        assert app.after_job is None
    finally:
        if not destroyed:
            try:
                app.destroy()
            except Exception:
                pass


def test_playback_tick_chases_audio_clock_by_skipping_late_frames():
    frames = [np.full((20, 30, 3), value, dtype=np.uint8) for value in range(10)]
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_monotonic = ed.time.monotonic
    try:
        app.capture = QuoteFakeCap(frames, fps=10)
        app.frame_count = len(frames)
        app.fps = 10
        app.duration_sec = 1
        app.current_frame_index = 0
        app.current_frame_bgr = frames[0].copy()
        app.items = [make_item()]
        app.playing = True
        app.playback_start_frame = 0
        app.playback_started_at = 100.0
        ed.time.monotonic = lambda: 100.3
        app.after = lambda *_args, **_kwargs: "after-id"
        app.after_cancel = lambda *_args, **_kwargs: None
        app.sync_market_from_current_frame_realtime = lambda *args, **kwargs: None
        app.redraw = lambda: None

        app._tick_playback()

        assert app.current_frame_index == 3
        assert int(app.current_frame_bgr[0, 0, 0]) == 3
    finally:
        ed.time.monotonic = original_monotonic
        app.destroy()


def test_smooth_preview_mode_advances_one_frame_without_chasing_audio_clock():
    frames = [np.full((20, 30, 3), value, dtype=np.uint8) for value in range(10)]
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_monotonic = ed.time.monotonic
    try:
        app.capture = QuoteFakeCap(frames, fps=10)
        app.frame_count = len(frames)
        app.fps = 10
        app.duration_sec = 1
        app.current_frame_index = 0
        app.current_frame_bgr = frames[0].copy()
        app.capture.pos = 1
        app.preview_mode_var.set("平滑画面")
        app.items = [make_item()]
        app.playing = True
        app.playback_start_frame = 0
        app.playback_started_at = 100.0
        ed.time.monotonic = lambda: 100.3
        app.after = lambda *_args, **_kwargs: "after-id"
        app.after_cancel = lambda *_args, **_kwargs: None
        app.sync_market_from_current_frame_realtime = lambda *args, **kwargs: None
        app.redraw = lambda: None

        app._tick_playback()

        assert app.current_frame_index == 1
        assert int(app.current_frame_bgr[0, 0, 0]) == 1
    finally:
        ed.time.monotonic = original_monotonic
        app.destroy()


def test_playback_lightweight_market_sync_updates_profit_from_green_tag():
    frames = [np.full((20, 30, 3), value, dtype=np.uint8) for value in range(3)]
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_monotonic = ed.time.monotonic
    original_template = ed.recognize_current_price_tag_template_only
    original_market = ed.recognize_current_market_price
    original_effective = ed.recognize_effective_bid_ask_from_frame
    try:
        app.capture = QuoteFakeCap(frames, fps=10)
        app.frame_count = len(frames)
        app.fps = 10
        app.duration_sec = 0.3
        app.current_frame_index = 0
        app.current_frame_bgr = frames[0].copy()
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "SP500", "1", "5001", "4999", "", "",
            "5000", "5000", "5000", "5000", "合约量", "1", "1", "5000",
        )
        app.items = [item]
        app.selected_id = 1
        app.playing = True
        app.playback_start_frame = 0
        app.playback_started_at = 100.0
        ed.time.monotonic = lambda: 100.1
        app.after = lambda *_args, **_kwargs: "after-id"
        app.after_cancel = lambda *_args, **_kwargs: None
        app.redraw = lambda: None

        prices = iter([5003.25])
        ed.recognize_current_price_tag_template_only = lambda _frame: next(prices, None)
        ed.recognize_current_market_price = lambda _frame, axis_fit=None: None
        ed.recognize_effective_bid_ask_from_frame = lambda _frame, current_price=ed.CURRENT_PRICE_NOT_PROVIDED, axis_fit=None: (None, None)

        app._tick_playback()

        assert app.current_frame_index == 1
        assert item.current_price_value(0) == 5003.25
        assert item.current_amount_text(0) == "+3.25"
    finally:
        ed.time.monotonic = original_monotonic
        ed.recognize_current_price_tag_template_only = original_template
        ed.recognize_current_market_price = original_market
        ed.recognize_effective_bid_ask_from_frame = original_effective
        app.destroy()


def test_stop_playback_reset_seeks_to_first_frame():
    frames = [
        np.full((20, 30, 3), 10, dtype=np.uint8),
        np.full((20, 30, 3), 20, dtype=np.uint8),
    ]
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = QuoteFakeCap(frames, fps=10)
        app.frame_count = len(frames)
        app.fps = 10
        app.duration_sec = 0.2
        app.current_frame_index = 1
        app.capture.pos = 2
        app.items = [make_item()]
        app.sync_market_from_current_frame_realtime = lambda *args, **kwargs: None
        app.redraw = lambda: None

        app.stop_playback(reset=True)

        assert app.playing is False
        assert app.current_frame_index == 0
        assert int(app.current_frame_bgr[0, 0, 0]) == 10
    finally:
        app.destroy()


def test_realtime_sync_updates_axis_at_price_interval_when_lines_exist():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.current_frame_bgr = np.full((20, 30, 3), 255, dtype=np.uint8)
        app.current_frame_index = 3
        app.fps = 30
        app.items = [make_item()]
        app._last_market_sync_frame = 2
        app._last_axis_sync_frame = 0
        calls = []

        def fake_sync(force=False, sync_axis=True, sync_market=True):
            calls.append((sync_axis, sync_market))
            return True

        app.sync_items_from_current_frame_quiet = fake_sync
        app.sync_market_from_current_frame_realtime(force=False, sync_axis=False)

        assert calls == [(True, False)]
        assert app._last_axis_sync_frame == 3
    finally:
        app.destroy()


def test_scan_quote_keyframes_from_capture_skips_failed_frames():
    frames = [
        render_quote_test_frame("3978.50", "3978.63"),
        np.full((2400, 1080, 3), 255, dtype=np.uint8),
        render_quote_test_frame("3978.62", "3978.75"),
        render_quote_test_frame("3978.62", "3978.75"),
        render_quote_test_frame("3979.00", "3979.13"),
    ]
    cap = QuoteFakeCap(frames, fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(cap, len(frames), 1, 0, 4, 1, 5)
    assert attempts >= 5
    assert cancelled is False
    assert [(item["bid"], item["ask"]) for item in keyframes] == [
        (3978.50, 3978.63),
        (3978.62, 3978.75),
        (3979.00, 3979.13),
    ]
    assert [item["progress"] for item in keyframes] == [0.0, 0.5, 1.0]


def test_neighbor_frame_offsets_try_center_then_nearby():
    assert ed.neighbor_frame_offsets(4, 2) == [0, -2, 2, -4, 4]
    assert ed.neighbor_frame_offsets("nan", "inf") == [0]


def test_scan_target_frame_count_estimates_unique_targets():
    assert ed.scan_target_frame_count(0, 2, 1, 10, 100) == 3
    assert ed.scan_target_frame_count(0, 0, 1, 10, 100) == 0
    assert ed.scan_target_frame_count(0, None, 1, 1, 3) == 3


def test_scan_target_frame_count_rejects_non_finite_inputs():
    assert ed.scan_target_frame_count(0, 1, 1, "inf", 100) == 0
    assert ed.scan_target_frame_count(0, 1, 1, 10, "nan") == 0
    assert ed.scan_target_frame_count("nan", 1, "nan", 1, 3) == 2
    assert ed.scan_target_frame_count(0, "inf", 1, 1, 3) == 3


def test_estimated_quote_scan_reads_includes_neighbor_fallback():
    assert ed.estimated_quote_scan_reads(10, 1000, 6, 2) == 70
    assert ed.estimated_quote_scan_reads(10, 20, 6, 2) == 20
    assert ed.estimated_quote_scan_reads("nan", "inf", "nan", "nan") == 0


def test_scan_quote_keyframes_uses_frame_cache_without_dup_reads():
    frames = [
        render_quote_test_frame("3978.50", "3978.63"),
        render_quote_test_frame("3978.50", "3978.63"),
        render_quote_test_frame("3978.62", "3978.75"),
    ]
    cap = QuoteFakeCap(frames, fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(cap, len(frames), 1, 0, 2, 1, 3)
    assert cancelled is False
    assert attempts <= 5
    assert [(item["bid"], item["ask"]) for item in keyframes] == [
        (3978.50, 3978.63),
        (3978.62, 3978.75),
    ]


def test_scan_quote_keyframes_returns_three_values_for_invalid_inputs():
    assert ed.scan_quote_keyframes_from_capture(None, 0, 0, 0, 1, 1) == ([], 0, False)
    cap = QuoteFakeCap([render_quote_test_frame()], fps=1)
    cap.opened = False
    assert ed.scan_quote_keyframes_from_capture(cap, 1, 1, 0, 1, 1) == ([], 0, False)
    cap = QuoteFakeCap([render_quote_test_frame()], fps=1)
    assert ed.scan_quote_keyframes_from_capture(cap, 1, 0, 0, 1, 1) == ([], 0, False)


def test_scan_quote_keyframes_handles_non_finite_inputs_without_throwing():
    cap = QuoteFakeCap([render_quote_test_frame(), render_quote_test_frame()], fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(cap, 2, "inf", 0, 1, 1)
    assert keyframes == []
    assert attempts == 0
    assert cancelled is False

    cap = QuoteFakeCap([render_quote_test_frame(), render_quote_test_frame()], fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(cap, 2, 1, "nan", "inf", "nan")
    assert len(keyframes) == 1
    assert attempts >= 1
    assert cancelled is False


def test_scan_quote_keyframes_returns_three_values_for_empty_range():
    cap = QuoteFakeCap([render_quote_test_frame(), render_quote_test_frame()], fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(cap, 2, 1, 1, 1, 1)
    assert keyframes == []
    assert attempts == 0
    assert cancelled is False


def test_scan_quote_keyframes_treats_zero_end_as_empty_range_not_default_duration():
    cap = QuoteFakeCap([render_quote_test_frame(), render_quote_test_frame()], fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(cap, 2, 1, 0, 0, 1)
    assert keyframes == []
    assert attempts == 0
    assert cancelled is False


def test_scan_quote_keyframes_uses_none_end_as_default_duration():
    cap = QuoteFakeCap([render_quote_test_frame(), render_quote_test_frame()], fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(cap, 2, 1, 0, None, 1)
    assert len(keyframes) == 1
    assert attempts >= 1
    assert cancelled is False


def test_scan_quote_keyframes_uses_neighbor_frame_when_target_fails():
    frames = [
        render_quote_test_frame("3978.50", "3978.63"),
        np.full((2400, 1080, 3), 255, dtype=np.uint8),
        render_quote_test_frame("3978.62", "3978.75"),
    ]
    cap = QuoteFakeCap(frames, fps=1)
    bid, ask, used_frame, tried = ed.recognize_bid_ask_near_frame(cap, 1, len(frames), 1, 1)
    assert (bid, ask) == (3978.50, 3978.63)
    assert used_frame == 0
    assert tried == 2


def test_recognize_bid_ask_near_frame_can_cancel_inside_neighbor_attempts():
    frames = [np.full((2400, 1080, 3), 255, dtype=np.uint8) for _ in range(5)]

    class CountingCap(QuoteFakeCap):
        def __init__(self, frames, fps=1):
            super().__init__(frames, fps)
            self.reads = 0

        def read(self):
            self.reads += 1
            return super().read()

    cap = CountingCap(frames, fps=1)
    bid, ask, used_frame, tried = ed.recognize_bid_ask_near_frame(
        cap,
        2,
        len(frames),
        neighbor_radius=2,
        neighbor_step=1,
        should_cancel=lambda: cap.reads >= 1,
    )

    assert (bid, ask) == (None, None)
    assert used_frame == 2
    assert tried == 1
    assert cap.reads == 1


def test_scan_quote_keyframes_can_cancel_inside_neighbor_attempts():
    frames = [np.full((2400, 1080, 3), 255, dtype=np.uint8) for _ in range(5)]

    class CountingCap(QuoteFakeCap):
        def __init__(self, frames, fps=1):
            super().__init__(frames, fps)
            self.reads = 0

        def read(self):
            self.reads += 1
            return super().read()

    cap = CountingCap(frames, fps=1)
    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(
        cap,
        len(frames),
        1,
        0,
        4,
        1,
        5,
        should_cancel=lambda: cap.reads >= 1,
    )

    assert keyframes == []
    assert attempts == 1
    assert cancelled is True
    assert cap.reads == 1


def test_scan_quote_keyframes_button_updates_global_and_items():
    frames = [
        render_quote_test_frame("3978.50", "3978.63"),
        render_quote_test_frame("3978.62", "3978.75"),
        render_quote_test_frame("3979.00", "3979.13"),
    ]
    original_capture = ed.cv2.VideoCapture
    original_tag = ed.recognize_current_price_tag
    app = None
    try:
        ed.cv2.VideoCapture = lambda _path: QuoteFakeCap(frames, fps=1)
        ed.recognize_current_price_tag = lambda _frame, axis_fit=None: None
        app = ed.VideoOverlayEditor()
        app.withdraw()
        app.video_path = "fake.mp4"
        app.frame_count = len(frames)
        app.fps = 1
        app.duration_sec = len(frames)
        app.export_start_var.set("0")
        app.export_end_var.set("2")
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        app.scan_interval_var.set("1")
        assert app.scan_quote_keyframes() is True
        assert len(app.price_keyframes) == 3
        assert item.price_keyframes == app.price_keyframes
        assert app.bid_price_start_var.get() == "3978.50"
        assert app.ask_price_end_var.get() == "3979.13"
        assert "生成 3 个报价关键帧" in app.status_var.get()
    finally:
        if app is not None:
            app.destroy()
        ed.cv2.VideoCapture = original_capture
        ed.recognize_current_price_tag = original_tag


def test_scan_quote_keyframes_button_rejects_bad_interval():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.video_path = "fake.mp4"
        app.scan_interval_var.set("0")
        assert app.scan_quote_keyframes() is False
        assert "扫描间隔必须是正数" in app.status_var.get()
    finally:
        app.destroy()


def test_scan_quote_keyframes_button_blocks_overlarge_scan():
    frames = [render_quote_test_frame()]

    class HugeCap(QuoteFakeCap):
        def get(self, prop):
            if prop == ed.cv2.CAP_PROP_FPS:
                return 60
            if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                return 60 * 60 * 60 * 10
            if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                return self.frames[0].shape[1]
            if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                return self.frames[0].shape[0]
            return 0

        def read(self):
            raise AssertionError("overlarge scan should not read frames")

    original_capture = ed.cv2.VideoCapture
    ed.cv2.VideoCapture = lambda _path: HugeCap(frames, fps=60)
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.video_path = "huge.mp4"
        app.frame_count = 60 * 60 * 60 * 10
        app.fps = 60
        app.duration_sec = 60 * 60 * 10
        app.export_start_var.set("0")
        app.export_end_var.set("")
        app.scan_interval_var.set("0.1")
        assert app.scan_quote_keyframes() is False
        assert "预计要扫描" in app.status_var.get()
        assert "最多读取约" in app.status_var.get()
        assert "太多了" in app.status_var.get()
        assert app.is_scanning_quotes is False
    finally:
        app.destroy()
        ed.cv2.VideoCapture = original_capture


def test_overlarge_quote_scan_honors_pending_close_after_state_cleanup():
    frames = [render_quote_test_frame()]

    class HugeCap(QuoteFakeCap):
        def get(self, prop):
            if prop == ed.cv2.CAP_PROP_FPS:
                return 60
            if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                return 60 * 60 * 60 * 10
            if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                return self.frames[0].shape[1]
            if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                return self.frames[0].shape[0]
            return 0

    original_capture = ed.cv2.VideoCapture
    ed.cv2.VideoCapture = lambda _path: HugeCap(frames, fps=60)
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_destroy = app.destroy
    destroyed = []
    try:
        app.video_path = "huge.mp4"
        app.frame_count = 60 * 60 * 60 * 10
        app.fps = 60
        app.duration_sec = 60 * 60 * 10
        app.export_start_var.set("0")
        app.export_end_var.set("")
        app.scan_interval_var.set("0.1")
        app._close_after_current_task = True
        app.destroy = lambda: destroyed.append(True)
        assert app.scan_quote_keyframes() is False
        assert app.is_scanning_quotes is False
        assert destroyed == [True]
    finally:
        app.destroy = original_destroy
        app.destroy()
        ed.cv2.VideoCapture = original_capture


def test_scan_quote_keyframes_from_capture_can_cancel():
    frames = [render_quote_test_frame("3978.50", "3978.63") for _ in range(5)]
    cap = QuoteFakeCap(frames, fps=1)
    seen = []
    attempts_holder = {"count": 0}

    def on_progress(done, _total, _attempts, _found):
        seen.append(done)

    keyframes, attempts, cancelled = ed.scan_quote_keyframes_from_capture(
        cap,
        len(frames),
        1,
        0,
        4,
        1,
        5,
        should_cancel=lambda: attempts_holder["count"] >= 2,
        on_progress=lambda done, total, attempts, found: (
            attempts_holder.__setitem__("count", attempts),
            on_progress(done, total, attempts, found),
        ),
    )
    assert cancelled is True
    assert attempts == 2
    assert seen
    assert len(keyframes) == 1


def test_cancel_quote_scan_without_active_task():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.scan_cancel_requested = False
        app.is_scanning_quotes = False
        app.cancel_quote_scan()
        assert app.scan_cancel_requested is False
        assert "没有正在扫描" in app.status_var.get()
    finally:
        app.destroy()


def test_cancel_quote_scan_sets_flag_and_status():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.scan_cancel_requested = False
        app.is_scanning_quotes = True
        app.cancel_quote_scan()
        assert app.scan_cancel_requested is True
        assert "取消扫描" in app.status_var.get()
    finally:
        app.destroy()


def test_scan_quote_keyframes_pumps_ui_events_and_honors_cancel():
    frames = [render_quote_test_frame("3978.50", "3978.63") for _ in range(5)]
    original_capture = ed.cv2.VideoCapture
    original_tag = ed.recognize_current_price_tag
    ed.cv2.VideoCapture = lambda _path: QuoteFakeCap(frames, fps=1)
    ed.recognize_current_price_tag = lambda _frame, axis_fit=None: None
    app = ed.VideoOverlayEditor()
    app.withdraw()
    pump_calls = {"count": 0}
    original_keyframes = [{"progress": 0.25, "bid": 1, "ask": 2, "created": 3}]

    def fake_pump():
        pump_calls["count"] += 1
        if "正在扫描报价" in app.status_var.get():
            app.scan_cancel_requested = True
        return True

    try:
        app.video_path = "fake.mp4"
        app.frame_count = len(frames)
        app.fps = 1
        app.duration_sec = len(frames)
        app.export_start_var.set("0")
        app.export_end_var.set("4")
        app.scan_interval_var.set("1")
        app.price_keyframes = list(original_keyframes)
        app.pump_ui_events = fake_pump

        assert app.scan_quote_keyframes() is False

        assert pump_calls["count"] >= 2
        assert app.price_keyframes == original_keyframes
        assert "扫描已取消" in app.status_var.get()
    finally:
        app.destroy()
        ed.cv2.VideoCapture = original_capture
        ed.recognize_current_price_tag = original_tag


def test_scan_quote_keyframes_cancel_does_not_replace_existing_keyframes():
    frames = [render_quote_test_frame("3978.50", "3978.63") for _ in range(5)]
    original_capture = ed.cv2.VideoCapture
    app = ed.VideoOverlayEditor()
    app.withdraw()
    attempts_seen = {"count": 0}

    class CancelCap(QuoteFakeCap):
        def read(self):
            attempts_seen["count"] += 1
            if attempts_seen["count"] >= 2:
                app.scan_cancel_requested = True
            return super().read()

    ed.cv2.VideoCapture = lambda _path: CancelCap(frames, fps=1)
    try:
        app.video_path = "fake.mp4"
        app.frame_count = len(frames)
        app.fps = 1
        app.duration_sec = len(frames)
        app.export_start_var.set("0")
        app.export_end_var.set("4")
        original = [{"progress": 0.1, "bid": 1, "ask": 2, "created": 7}]
        app.price_keyframes = list(original)
        app.scan_interval_var.set("1")
        assert app.scan_quote_keyframes() is False
        assert app.price_keyframes == original
        assert "扫描已取消" in app.status_var.get()
    finally:
        app.destroy()
        ed.cv2.VideoCapture = original_capture


def test_unselected_calc_check_does_not_invent_trade_profit():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.selected_id = None
        text = app.calc_check_text(None, 0)
        assert "选中一根虚线" in text
        assert "下单 " not in text
        assert "现价Bid" not in text
        assert "现价Ask" not in text
        assert "计价差 " not in text
    finally:
        app.destroy()


def test_export_progress_uses_segment_progress_without_keyframes():
    item = make_item("BUY", "4036.41")
    assert item.amount_progress_for_export(0.75, 0.0) == 0.0
    keyframed = make_item("BUY", "4036.41", [{"progress": 0.75, "bid": 3988, "ask": 3988.2}])
    assert keyframed.amount_progress_for_export(0.75, 0.0) == 0.75


def test_preview_uses_export_segment_progress_without_keyframes():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.duration_sec = 100
        app.fps = 1
        app.current_frame_index = 75
        app.export_start_var.set("00:00:50")
        app.export_end_var.set("00:01:40")
        item = make_item("BUY", "4036.41")
        assert app.current_progress() == 0.75
        assert app.current_export_progress() == 0.5
        assert app.display_progress_for_item(item) == 0.5
        keyframed = make_item("BUY", "4036.41", [{"progress": 0.75, "bid": 3988, "ask": 3988.2}])
        assert app.display_progress_for_item(keyframed) == 0.75
    finally:
        app.destroy()


def test_export_time_range_clamps_to_duration():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.duration_sec = 100
        app.export_start_var.set("00:01:30")
        app.export_end_var.set("00:03:00")
        assert app.export_time_range() == (90.0, 100)
        app.export_start_var.set("120")
        app.export_end_var.set("")
        assert app.export_time_range() == (100, 100)
    finally:
        app.destroy()


def test_parse_time_supports_long_video_formats_and_rejects_non_finite():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        assert app.parse_time("1:02:03") == 3723
        assert app.parse_time("62:03") == 3723
        assert app.parse_time(" 3723 ") == 3723
        assert app.parse_time("inf", 7) == 7
        assert app.parse_time("1:nan:03", 7) == 7
        assert app.parse_time("1::03", 7) == 7
    finally:
        app.destroy()


def test_time_display_and_progress_reject_non_finite_video_state():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        assert app.format_time("nan") == "00:00:00"
        assert app.format_time("inf") == "00:00:00"

        app.current_frame_index = "inf"
        app.fps = "nan"
        app.duration_sec = "inf"
        assert app.current_time_sec() == 0
        assert app.current_progress() == 0.0
        assert app.current_export_progress() == 0.0

        app.export_start_var.set("00:10:00")
        app.export_end_var.set("inf")
        assert app.export_time_range("nan") == (0.0, 0.0)
    finally:
        app.destroy()


def test_slider_ignores_non_finite_move_values():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        frames = [render_quote_test_frame(), render_quote_test_frame()]
        app.capture = QuoteFakeCap(frames, fps=30)
        app.fps = "nan"
        app.frame_count = len(frames)
        app.current_frame_index = 1
        before = app.current_frame_index
        app.on_slider_move("nan")
        assert app.current_frame_index == before
    finally:
        app.destroy()


def test_dragging_clamps_y_norm_and_refreshes_on_release():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app._chart_display_rect = lambda: (0, 0, 1000, 1000)
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        app.select_item(item.item_id)
        app.dragging_id = item.item_id

        class Event:
            y = 99999

        app.on_canvas_drag(Event())
        assert 0.0 <= item.y_norm <= 1.0
        app.on_canvas_release(Event())
        assert app.dragging_id is None
    finally:
        app.destroy()


def test_label_progress_helper_matches_export_amount_progress():
    item = make_item("BUY", "4036.41")
    assert ed.label_progress(item, 0.75, 0.0) == 0.0
    keyframed = make_item("BUY", "4036.41", [{"progress": 0.75, "bid": 3988, "ask": 3988.2}])
    assert ed.label_progress(keyframed, 0.75, 0.0) == 0.75


def test_label_top_stays_inside_chart_bounds():
    assert ed.label_top_for_line(5, 0, 100, 24, 4) == 4
    assert ed.label_top_for_line(95, 0, 100, 24, 4) == 71
    assert ed.label_top_for_line(50, 0, 100, 24, 4) == 26


def test_label_top_can_keep_mt5_line_gap_without_changing_bounds():
    assert ed.label_top_for_line(50, 0, 100, 24, 4, line_gap=4) == 22
    assert ed.label_top_for_line(5, 0, 100, 24, 4, line_gap=4) == 4


def test_arrange_label_tops_separates_close_lines():
    tops = ed.arrange_label_tops([500, 504, 508], 0, 1000, 30, 4, 2)
    assert tops[1] >= tops[0] + 32
    assert tops[2] >= tops[1] + 32
    assert min(tops) >= 4
    assert max(tops) <= 966


def test_arrange_label_tops_handles_tight_space_without_collapse():
    tops = ed.arrange_label_tops([95, 96, 97, 98], 0, 100, 30, 4, 2)
    assert tops == sorted(tops)
    assert min(tops) >= 4
    assert max(tops) <= 66
    assert len(set(tops)) == len(tops)


def test_format_money_removes_negative_zero():
    assert ed.format_money(-0.004) == "0.00"
    assert ed.format_money(0.004) == "0.00"
    assert ed.format_money(0.005) == "+0.01"


def test_write_image_safe_handles_workspace_path():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "测试截图.jpg"
        frame = np.full((20, 30, 3), 255, dtype=np.uint8)
        assert ed.write_image_safe(path, frame) is True
        assert path.exists()
        assert path.stat().st_size > 0


def test_write_image_safe_returns_false_for_missing_directory():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "missing" / "测试截图.jpg"
        frame = np.full((20, 30, 3), 255, dtype=np.uint8)
        assert ed.write_image_safe(path, frame) is False


def test_export_temp_path_reports_missing_directory():
    with tempfile.TemporaryDirectory() as tmp:
        missing = Path(tmp) / "missing" / "out.mp4"
        try:
            ed.export_temp_path(missing)
        except FileNotFoundError as exc:
            assert "保存目录不存在" in str(exc)
        else:
            raise AssertionError("expected FileNotFoundError")


def test_export_temp_finalize_supports_unicode_target():
    with tempfile.TemporaryDirectory() as tmp:
        final_path = Path(tmp) / "导出结果.mp4"
        temp_path = ed.export_temp_path(final_path)
        assert Path(temp_path).parent == final_path.parent
        Path(temp_path).write_bytes(b"video")
        ed.finalize_export_file(temp_path, final_path)
        assert final_path.read_bytes() == b"video"
        assert not Path(temp_path).exists()


def test_mux_original_audio_copies_video_when_ffmpeg_missing():
    with tempfile.TemporaryDirectory() as tmp:
        video_only = Path(tmp) / "silent.mp4"
        source = Path(tmp) / "source.mp4"
        final = Path(tmp) / "final.mp4"
        video_only.write_bytes(b"video")
        source.write_bytes(b"source")
        original_ffmpeg = ed.ffmpeg_executable
        try:
            ed.ffmpeg_executable = lambda: None
            ok, message = ed.mux_original_audio(str(video_only), str(source), str(final), 1.0, 2.0)
        finally:
            ed.ffmpeg_executable = original_ffmpeg
        assert ok is False
        assert "无声视频" in message
        assert final.read_bytes() == b"video"
        assert not video_only.exists()


def test_mux_original_audio_uses_source_audio_segment():
    with tempfile.TemporaryDirectory() as tmp:
        video_only = Path(tmp) / "silent.mp4"
        source = Path(tmp) / "source.mp4"
        final = Path(tmp) / "final.mp4"
        fake_ffmpeg = Path(tmp) / "ffmpeg.exe"
        video_only.write_bytes(b"video")
        source.write_bytes(b"source")
        fake_ffmpeg.write_bytes(b"exe")
        calls = []
        original_ffmpeg = ed.ffmpeg_executable
        original_run = ed.subprocess.run

        def fake_run(command, **_kwargs):
            calls.append(command)

            class Result:
                returncode = 0
                stderr = ""
                stdout = ""

            if "ffprobe" in Path(command[0]).name.lower():
                Result.stdout = "audio\n"
                return Result()
            Path(command[-1]).write_bytes(b"muxed")

            return Result()

        try:
            ed.ffmpeg_executable = lambda: str(fake_ffmpeg)
            ed.subprocess.run = fake_run
            ok, message = ed.mux_original_audio(str(video_only), str(source), str(final), 1.25, 3.5)
        finally:
            ed.ffmpeg_executable = original_ffmpeg
            ed.subprocess.run = original_run
        assert ok is True
        assert message == ""
        assert final.read_bytes() == b"muxed"
        assert not video_only.exists()
        command = calls[-1]
        assert "-ss" in command
        assert "1.250000" in command
        assert "-t" in command
        assert "3.500000" in command
        assert "-map" in command
        assert "1:a:0?" in command


def test_mux_original_audio_falls_back_to_silent_video_on_ffmpeg_error():
    with tempfile.TemporaryDirectory() as tmp:
        video_only = Path(tmp) / "silent.mp4"
        source = Path(tmp) / "source.mp4"
        final = Path(tmp) / "final.mp4"
        fake_ffmpeg = Path(tmp) / "ffmpeg.exe"
        video_only.write_bytes(b"video")
        source.write_bytes(b"source")
        fake_ffmpeg.write_bytes(b"exe")
        original_ffmpeg = ed.ffmpeg_executable
        original_run = ed.subprocess.run

        def fake_run(_command, **_kwargs):
            class Result:
                returncode = 1
                stderr = "no audio"

            return Result()

        try:
            ed.ffmpeg_executable = lambda: str(fake_ffmpeg)
            ed.subprocess.run = fake_run
            ok, message = ed.mux_original_audio(str(video_only), str(source), str(final), 0, 1)
        finally:
            ed.ffmpeg_executable = original_ffmpeg
            ed.subprocess.run = original_run
        assert ok is False
        assert "音频合并失败" in message
        assert "no audio" in message
        assert final.read_bytes() == b"video"
        assert not video_only.exists()


def test_mux_original_audio_can_cancel_while_waiting_for_ffmpeg():
    with tempfile.TemporaryDirectory() as tmp:
        video_only = Path(tmp) / "silent.mp4"
        source = Path(tmp) / "source.mp4"
        final = Path(tmp) / "final.mp4"
        fake_ffmpeg = Path(tmp) / "ffmpeg.exe"
        video_only.write_bytes(b"video")
        source.write_bytes(b"source")
        fake_ffmpeg.write_bytes(b"exe")
        original_ffmpeg = ed.ffmpeg_executable
        original_popen = ed.subprocess.Popen
        original_sleep = ed.time.sleep
        waits = {"count": 0}
        cancelled = {"value": False}

        class FakeProcess:
            returncode = None

            def poll(self):
                return None

            def terminate(self):
                cancelled["value"] = True
                self.returncode = -15

            def wait(self, timeout=None):
                return self.returncode

            def kill(self):
                self.returncode = -9

            def communicate(self):
                return "", ""

        try:
            ed.ffmpeg_executable = lambda: str(fake_ffmpeg)
            ed.subprocess.Popen = lambda *_args, **_kwargs: FakeProcess()
            ed.time.sleep = lambda _seconds: None

            def on_wait():
                waits["count"] += 1
                return True

            ok, message = ed.mux_original_audio(
                str(video_only),
                str(source),
                str(final),
                0,
                1,
                on_wait=on_wait,
                should_cancel=lambda: waits["count"] >= 2,
            )
        finally:
            ed.ffmpeg_executable = original_ffmpeg
            ed.subprocess.Popen = original_popen
            ed.time.sleep = original_sleep
        assert ok is False
        assert "音频合并已取消" in message
        assert cancelled["value"] is True
        assert waits["count"] >= 2
        assert final.read_bytes() == b"video"
        assert not video_only.exists()


def test_normalize_export_path_forces_mp4_suffix():
    assert ed.normalize_export_path("demo") == "demo.mp4"
    assert ed.normalize_export_path("demo.MP4") == "demo.MP4"
    assert ed.normalize_export_path("demo.avi") == "demo.mp4"


def test_export_status_text_includes_percent_elapsed_and_eta():
    text = ed.export_status_text(300, 900, 30, 20)
    assert "300 / 900" in text
    assert "33.3%" in text
    assert "片段 00:10" in text
    assert "已用 00:20" in text
    assert "预计剩余 00:40" in text


def test_export_status_text_handles_long_eta():
    text = ed.export_status_text(30, 108030, 30, 60)
    assert "预计剩余 60:00:00" in text


def test_format_duration_rejects_non_finite_values():
    assert ed.format_duration("nan") == "00:00"
    assert ed.format_duration("inf") == "00:00"
    assert ed.format_duration("-inf") == "00:00"


def test_export_status_text_handles_non_finite_inputs():
    text = ed.export_status_text("nan", "inf", "nan", "inf")
    assert "正在导出 0 / 0" in text
    assert "0.0%" in text
    assert "片段 00:00" in text
    assert "已用 00:00" in text


def test_timed_interval_due_uses_real_elapsed_time_and_force():
    assert ed.timed_interval_due(10.25, 10.00, 0.2) is True
    assert ed.timed_interval_due(10.10, 10.00, 0.2) is False
    assert ed.timed_interval_due("nan", 10.00, 0.2) is False
    assert ed.timed_interval_due(10.00, "nan", 0.2, force=True) is True


def test_fit_label_font_size_shrinks_long_text():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (300, 80), "white")
        draw = ImageDraw.Draw(image)
        fitted = app.fit_label_font_size(
            draw,
            "BUY 100.00,",
            "+123456789.12 USD",
            24,
            160,
        )
        assert fitted < 24
        assert fitted >= 12
    finally:
        app.destroy()


def test_fit_preview_label_font_size_shrinks_long_text():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        fitted = app.fit_preview_label_font_size(
            "BUY 100.00,",
            "+123456789.12 USD",
            22,
            120,
        )
        assert fitted < 22
        assert fitted >= 10
    finally:
        app.destroy()


def test_export_label_text_normalizes_side_to_mt5_uppercase():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        frame = np.zeros((100, 300, 3), dtype=np.uint8)
        item = make_item("sell", "4012.18")
        drawn = []
        original_draw = ed.ImageDraw.Draw

        class SpyDraw:
            def __init__(self, real):
                self.real = real

            def textbbox(self, *args, **kwargs):
                return self.real.textbbox(*args, **kwargs)

            def text(self, xy, text, *args, **kwargs):
                drawn.append(text)
                return self.real.text(xy, text, *args, **kwargs)

        def spy_draw(image):
            return SpyDraw(original_draw(image))

        ed.ImageDraw.Draw = spy_draw
        try:
            app._draw_labels_cv(frame, [(item, 10, 10, 240)], 0)
        finally:
            ed.ImageDraw.Draw = original_draw
        assert drawn[0] == "SELL 0.06,"
    finally:
        app.destroy()


def test_export_label_specs_limit_width_to_chart_right():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("BUY", "4036.41")
        specs = app.export_label_specs([item], 0, 100, 845, 900, 1080)
        assert specs[0][1] == 10
        assert specs[0][3] == 827
        assert specs[0][4] == app.export_font_size(845)
    finally:
        app.destroy()


def test_label_x_stays_inside_visible_frame_when_chart_is_cropped():
    assert ed.label_x_inside_chart(-30, 845) == 4
    assert ed.label_x_inside_chart(0, 845) == 10
    assert ed.label_x_inside_chart(830, 840) == 830


def test_overlay_line_right_stays_inside_chart_before_price_axis():
    assert ed.overlay_line_right_x(0, 845) == 845
    assert ed.overlay_line_right_x(0, 200) == 200
    assert ed.overlay_line_right_x(100, 105) == 105


def test_overlay_line_draw_bounds_keep_dashes_inside_frame_edges():
    assert ed.overlay_line_draw_bounds_x(0, 845) == (2, 843)
    assert ed.overlay_line_draw_bounds_x(0, 200) == (2, 198)
    assert ed.overlay_line_draw_bounds_x(100, 105) == (102, 103)


def test_order_price_tag_axis_x_ignores_small_axis_jitter():
    app = types.SimpleNamespace()
    frame = np.zeros((100, 1080, 3), dtype=np.uint8)

    first = ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 894)
    second = ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 895)
    third = ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 892)
    one_frame_false_move = ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 904)
    back_to_locked = ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 894)

    assert first == 894
    assert second == 894
    assert third == 894
    assert one_frame_false_move == 894
    assert back_to_locked == 894


def test_line_axis_x_rejects_false_shortening_jump():
    assert ed.stable_axis_left_for_line(894, 836, 1080) == 894


def test_export_active_line_keeps_existing_axis_left_lock():
    app = types.SimpleNamespace()
    app._last_axis_left_for_line = 894
    app._last_axis_left_frame_width = 1080
    frame = np.zeros((100, 1080, 3), dtype=np.uint8)

    assert ed.VideoOverlayEditor._stable_axis_left_for_frame(app, frame, lock_existing=True) == 894


def test_order_price_tag_axis_x_moves_only_after_confirmed_layout_change():
    app = types.SimpleNamespace()
    frame = np.zeros((100, 1080, 3), dtype=np.uint8)
    wider_frame = np.zeros((100, 1200, 3), dtype=np.uint8)

    assert ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 894) == 894
    assert ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 904) == 894
    assert ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, 905) == 894
    assert ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, wider_frame, 904) == 904


def test_order_price_tag_text_stays_in_external_price_axis_for_sp500_price():
    app = types.SimpleNamespace()
    app.show_order_price_tag = lambda: True
    app.item_side_color = lambda _item: "#236ec7"
    app._last_order_price_tag_axis_left = None
    app._last_order_price_tag_frame_width = None
    app._pending_order_price_tag_axis_left = None
    app._pending_order_price_tag_axis_count = 0
    app._stable_order_price_tag_axis_left = (
        lambda frame, candidate: ed.VideoOverlayEditor._stable_order_price_tag_axis_left(app, frame, candidate)
    )
    app._order_price_tag_pil_font = lambda font_size: ed.VideoOverlayEditor._order_price_tag_pil_font(app, font_size)

    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    item = ed.OverlayItem(
        1,
        "BUY",
        "1",
        "0",
        "0",
        "USD",
        0.78,
        "SP500",
        "100",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "合约量",
        "0.1",
        "10",
        "7450.20",
    )

    ed.VideoOverlayEditor._draw_order_price_tags_cv(app, frame, [item], [1860], axis_left=893)
    b, g, r = cv2.split(frame)
    blue = (b > 90) & (g > 50) & (r < 120)
    ys, xs = np.where(blue)

    assert xs.size > 0
    left, right = int(xs.min()), int(xs.max())
    top, bottom = int(ys.min()), int(ys.max())
    column_counts = [int(np.count_nonzero(blue[top : bottom + 1, x])) for x in range(left, right + 1)]
    border_columns = [left + idx for idx, count in enumerate(column_counts) if count >= 35]

    assert border_columns[0] == left
    assert border_columns[-1] == right
    assert right - left + 1 >= 145
    tag_x1, tag_y1, tag_x2, tag_y2, _area = app._last_order_price_tag_boxes[0]
    outside_tag = blue.copy()
    outside_tag[tag_y1 : tag_y2 + 1, tag_x1 : tag_x2 + 1] = False

    assert (tag_x1, tag_y1) == (896, 1838)
    assert tag_x1 > 893
    assert tag_x2 >= right
    assert tag_x2 <= frame.shape[1] - 1
    assert not np.any(outside_tag)


def test_order_price_tag_text_preserves_btc_decimal_tail_when_present():
    item = ed.OverlayItem(
        1,
        "SELL",
        "3",
        "0",
        "0",
        "USD",
        0.5,
        "BTCUSD",
        "1",
        order_price_text="65764.15",
    )

    assert ed.order_price_tag_text(item) == "65764.15"


def test_order_price_tag_text_preserves_btc_zero_tail_when_user_entered_it():
    item = ed.OverlayItem(
        1,
        "SELL",
        "3",
        "0",
        "0",
        "USD",
        0.5,
        "BTCUSD",
        "1",
        order_price_text="65764.00",
    )

    assert ed.order_price_tag_text(item) == "65764.00"


def test_order_line_stabilizer_rejects_single_frame_spike_and_smooths_confirmed_rescale():
    app = types.SimpleNamespace()
    item = types.SimpleNamespace()

    first = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.500, 1000, 0.000)
    spike = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.760, 1000, 0.067)
    recovered = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.501, 1000, 0.133)

    assert first == 0.500
    assert spike == 0.500
    assert recovered == 0.500

    moved_once = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.620, 1000, 0.200)
    moved_confirmed = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.628, 1000, 0.267)

    assert moved_once == 0.500
    assert 0.500 < moved_confirmed < 0.628


def test_order_line_stable_mode_suppresses_micro_pixel_jitter():
    app = types.SimpleNamespace()
    item = types.SimpleNamespace()

    first = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.500, 1000, 0.000)
    micro = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.5019, 1000, 0.067)
    real_move = ed.VideoOverlayEditor._stabilize_order_line_y_norm(app, item, 0.5030, 1000, 0.133)

    assert first == 0.500
    assert micro == 0.500
    assert real_move == 0.503


def test_order_line_axis_remaps_only_after_sustained_real_rescale():
    app = types.SimpleNamespace()
    item = types.SimpleNamespace()
    baseline = {"scale": -0.1, "offset": 4400.0}
    small_drift = {"scale": -0.1, "offset": 4401.0}
    rescaled = {"scale": -0.14, "offset": 4510.0}

    assert ed.VideoOverlayEditor._order_line_axis_remap_due(app, item, baseline, 0, 1000, 0.0) is True
    assert ed.VideoOverlayEditor._order_line_axis_remap_due(app, item, small_drift, 0, 1000, 0.1) is False
    assert ed.VideoOverlayEditor._order_line_axis_remap_due(app, item, rescaled, 0, 1000, 1.0) is False
    assert ed.VideoOverlayEditor._order_line_axis_remap_due(app, item, rescaled, 0, 1000, 1.1) is False
    assert ed.VideoOverlayEditor._order_line_axis_remap_due(app, item, rescaled, 0, 1000, 1.2) is True


def test_order_layer_chart_separator_prefers_continuous_vertical_stroke():
    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    frame[288:2160, 870:873] = (64, 64, 64)
    # A bright price digit near the order axis must not become the separator.
    frame[700:1000, 902:915] = (220, 220, 220)

    assert ed.order_layer_chart_separator_x(frame) == 870


def test_current_price_tag_box_returns_largest_right_side_green_tag():
    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    frame[100:150, 620:760] = (180, 180, 0)
    frame[250:275, 680:750] = (180, 180, 0)

    box = ed.current_price_tag_box(frame)

    assert box is not None
    assert box[:4] == (620, 100, 140, 50)



def test_current_price_tag_box_rejects_right_side_candle_body():
    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    # A tall candle near the right edge is green, but it is narrow/tall and
    # lives inside the chart. It must not become the current-price tag anchor.
    frame[60:330, 650:685] = (180, 180, 0)

    assert ed.current_price_tag_box(frame) is None


def test_current_price_tag_box_prefers_axis_tag_over_large_candle():
    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    frame[60:330, 650:685] = (180, 180, 0)
    frame[105:155, 620:760] = (180, 180, 0)

    box = ed.current_price_tag_box(frame)

    assert box is not None
    assert box[:4] == (620, 105, 140, 50)

def test_axis_fit_confidence_rejects_sparse_fit_and_accepts_wide_consistent_fit():
    sparse = {"scale": -0.3, "offset": 30000.0, "points": [(500.0, 29850.0), (510.0, 29847.0)]}
    strong = {
        "scale": -0.3,
        "offset": 30000.0,
        "points": [(400.0, 29880.0), (600.0, 29820.0), (800.0, 29760.0), (1000.0, 29700.0)],
    }

    assert ed.axis_fit_confidence(sparse) < 0.45
    assert ed.axis_fit_confidence(strong) > 0.80


def test_xau_axis_range_guard_rejects_wild_ocr_digit_merge_fit():
    bad = {
        "scale": -1.7016153089747887,
        "offset": 6536.975208984739,
        "points": [
            (332.5, 12800.39),
            (416.5, 1380.66),
            (500.5, 8180.36),
            (583.5, 1280.9),
            (667.5, 1288.886),
            (834.5, 8280.6),
            (918.5, 6828.6),
            (1002.5, 6828.86),
            (1169.5, 1286.36),
            (1504.5, 1388.86),
            (1587.5, 1286.86),
            (1838.5, 8288.86),
        ],
    }
    good = {
        "scale": -0.025102632596608193,
        "offset": 4096.82,
        "points": [
            (294.0, 4089.44),
            (416.5, 4086.36),
            (501.5, 4084.26),
            (584.0, 4082.16),
            (667.5, 4080.06),
            (751.5, 4077.96),
        ],
    }

    assert ed.axis_fit_matches_symbol_price_range(good, "XAUUSD", 288, 2160)
    assert not ed.axis_fit_matches_symbol_price_range(bad, "XAUUSD", 288, 2160)


def test_horizontal_dash_segments_touch_right_edge():
    segments = ed.horizontal_dash_segments(0, 80, 12, 9)
    assert segments[-1][1] == 80
    assert segments[-1][0] >= 0
    short_segments = ed.horizontal_dash_segments(0, 15, 12, 9)
    assert short_segments[-1][1] == 15


def test_axis_gap_bridge_reaches_target_without_post_gap_delay():
    assert ed.axis_gap_bridge_y(10, 14, 10, 600, 560) == 590
    assert ed.axis_gap_bridge_y(10, 14, 13, 600, 560) == 560
    assert ed.axis_gap_bridge_y(10, 14, 14, 600, 560) == 560


def test_zero_phase_trajectory_fills_gaps_without_shifting_center_anchor():
    values = [600.0, 600.0, float("nan"), float("nan"), 560.0, 560.0]
    smooth = zero_phase_smooth(values, radius=1)

    assert np.all(np.isfinite(smooth))
    assert smooth[2] < 600.0
    assert smooth[3] > 560.0
    assert subframe_y(600.0, 560.0, 2, 4) == 580.0


def test_export_order_line_trajectory_keeps_real_jump_on_same_frame():
    app = types.SimpleNamespace()
    values = [100.0, 100.0, 300.0, 300.0, 300.0]

    stable = ed.VideoOverlayEditor._stabilize_export_y_series(app, values)

    assert list(stable) == [100.0, 100.0, 300.0, 300.0, 300.0]


def test_export_order_line_trajectory_rejects_single_frame_ocr_spike_only():
    app = types.SimpleNamespace()
    values = [100.0, 100.0, 300.0, 100.0, 100.0]

    stable = ed.VideoOverlayEditor._stabilize_export_y_series(app, values)

    assert list(stable) == [100.0, 100.0, 100.0, 100.0, 100.0]


def test_mt5_rect_dash_centers_odd_thickness_on_price_row():
    app = types.SimpleNamespace()
    frame = np.zeros((20, 40, 3), dtype=np.uint8)

    ed.VideoOverlayEditor._draw_mt5_rect_dash_cv(app, frame, 5, 10, 18, 10, (1, 2, 3), 3)

    assert np.all(frame[9:12, 5:19] == (1, 2, 3))
    assert not np.any(frame[8, 5:19])
    assert not np.any(frame[12, 5:19])


def test_detected_axis_line_right_prefers_mt5_axis_inside_visible_frame():
    assert ed.detected_axis_line_right_x(913, 890, 0, 1080) == 889
    assert ed.detected_axis_line_right_x(845, 889.6, 0, 1080) == 889


def test_detected_axis_line_right_rejects_bad_or_candle_like_axis():
    assert ed.detected_axis_line_right_x(845, 320, 0, 1080) == 845
    assert ed.detected_axis_line_right_x(845, 1200, 0, 1080) == 845


def test_export_line_right_locks_first_separator_coordinate():
    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    app = types.SimpleNamespace()
    app._tracked_overlay_axis_left = lambda _frame: 871

    first = ed.VideoOverlayEditor._frame_line_right_x(app, frame, 898, lock_existing=True)
    app._tracked_overlay_axis_left = lambda _frame: 873
    second = ed.VideoOverlayEditor._frame_line_right_x(app, frame, 898, lock_existing=True)

    assert first == 870
    assert second == first


def test_price_axis_separator_detects_mt5_frame_right_edge():
    frame = np.full((1200, 1080, 3), 255, dtype=np.uint8)
    frame[120:1100, 890:893] = 205
    draw = ImageDraw.Draw(Image.fromarray(frame))
    font = ImageFont.truetype(ed.ROBOTO_REGULAR, 44)
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    for y, text in ((220, "4349.43"), (420, "4347.13"), (620, "4344.83")):
        draw.text((936, y), text, font=font, fill=(0, 0, 0))
    frame = np.array(image)
    assert 889 <= ed.price_axis_separator_x(frame) <= 893
    assert 889 <= ed.price_axis_left_for_line(frame) <= 893


def test_price_axis_separator_ignores_chart_candle_verticals():
    frame = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    frame[:, 800:804] = 0
    assert ed.price_axis_separator_x(frame) is None


def test_stabilize_axis_fit_smooths_small_axis_jitter():
    previous = {"scale": -0.03137, "offset": 4378.560}
    current = {"scale": -0.03138, "offset": 4378.566}
    stabilized = ed.stabilize_axis_fit(previous, current, 230, 1728)
    assert stabilized["scale"] != current["scale"]
    assert abs(stabilized["scale"] - current["scale"]) < abs(previous["scale"] - current["scale"])


def test_stabilize_axis_fit_smooths_large_chart_pan_without_jump():
    previous = {"scale": -0.03137, "offset": 4378.560}
    current = {"scale": -0.03137, "offset": 4380.560}
    stabilized = ed.stabilize_axis_fit(previous, current, 230, 1728)
    assert stabilized is not current
    assert previous["offset"] < stabilized["offset"] < current["offset"]


def test_stabilize_axis_fit_snaps_on_large_rescale():
    previous = {"scale": -0.01804, "offset": 4353.60}
    current = {"scale": -0.03137, "offset": 4378.56}
    stabilized = ed.stabilize_axis_fit(previous, current, 230, 1728)
    assert stabilized is current


def test_line_y_norm_deadband_ignores_tiny_axis_jitter():
    chart_h = 1500
    assert ed.should_update_line_y_norm(0.5000, 0.5008, chart_h) is False
    assert ed.should_update_line_y_norm(0.5000, 0.5020, chart_h) is True


def test_export_label_specs_keep_x_visible_for_cropped_chart():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("SELL", "4012.18")
        specs = app.export_label_specs([item], -40, 100, 845, 900, 1080)
        assert specs[0][1] == 4
        assert specs[0][3] == 833
        assert specs[0][4] == app.export_font_size(885)
    finally:
        app.destroy()


def test_export_label_specs_clamps_bad_y_norm_to_chart_bounds():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        low_item = make_item("BUY", "4036.41")
        low_item.y_norm = 2
        mid_item = make_item("SELL", "4012.18")
        mid_item.y_norm = "nan"
        specs = app.export_label_specs([low_item, mid_item], 0, 100, 845, 900, 1080)
        assert specs[0][2] <= 900
        assert specs[1][2] >= 100
        assert specs[1][2] <= 900
    finally:
        app.destroy()


def test_export_label_specs_keep_mt5_overlap_for_close_orders():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        first = make_item("BUY", "4036.41")
        second = make_item("SELL", "4036.30")
        first.y_norm = 0.5
        second.y_norm = 0.505
        specs = app.export_label_specs([first, second], 0, 100, 845, 900, 1080)
        assert specs[1][2] - specs[0][2] == 4
    finally:
        app.destroy()


def test_export_font_size_uses_chart_width_scale_not_frame_width_scale():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        assert app.export_font_size(845) == 35
        assert app.export_font_size(1080) == 36
        assert app.export_font_size(320) >= 24
    finally:
        app.destroy()


def test_export_dashed_line_clamps_bad_y_norm_to_chart_bounds():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.chart_bounds_norm = (0.0, 0.1, 0.8, 0.9)
        item = make_item("BUY", "4036.41")
        item.y_norm = 2
        app.items = [item]
        app.show_bottom_pnl_badge_var.set(False)
        app.show_order_price_tag_var.set(False)
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        original_draw_labels = app._draw_labels_cv
        app._draw_labels_cv = lambda *args, **kwargs: None
        try:
            app._draw_overlay_on_frame(frame, 0)
        finally:
            app._draw_labels_cv = original_draw_labels
        line_bgr = app._hex_to_bgr(app.item_side_color(item))
        line_mask = np.all(frame == np.array(line_bgr, dtype=np.uint8), axis=2)
        ys, xs = np.where(line_mask)
        assert len(xs) > 0
        assert ys.min() >= 10
        assert ys.max() <= 90
        assert xs.min() >= ed.OVERLAY_LINE_EDGE_INSET_PX
        assert xs.max() <= 160 - ed.OVERLAY_LINE_EDGE_INSET_PX
    finally:
        app.destroy()


def test_bottom_pnl_badge_does_not_leave_square_black_clear_box():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.chart_bounds_norm = (0.0, 0.1, 0.8, 0.9)
        app.show_bottom_pnl_badge_var.set(True)
        item = make_item("BUY", "3970.00")
        frame = np.full((2400, 1080, 3), 96, dtype=np.uint8)
        app._bottom_nav_text_center_y = lambda _frame: 2325.5
        app._draw_total_pnl_badge_on_frame(frame, [item], progress=0.0, fallback_progress=0.0)
        black_mask = np.all(frame == np.array([0, 0, 0], dtype=np.uint8), axis=2)
        assert int(np.count_nonzero(black_mask)) == 0
    finally:
        app.destroy()


def test_chart_frame_rect_sorts_and_clamps_bounds():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        app.chart_bounds_norm = (0.9, 0.95, -0.2, 0.1)
        assert app._chart_frame_rect(frame) == (0, 10, 180, 95)
        app.chart_bounds_norm = (1.2, 1.4, 1.1, 1.3)
        left, top, right, bottom = app._chart_frame_rect(frame)
        assert 0 <= left < right <= 199
        assert 0 <= top < bottom <= 99
    finally:
        app.destroy()


def test_detect_chart_bounds_prefers_price_axis_over_candle_verticals():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis_left = ed.price_axis_left_from_ocr
    try:
        frame = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        frame[:, 800:804] = 0
        ed.price_axis_left_from_ocr = lambda _frame: 900
        bounds = app._detect_chart_bounds(frame)
        assert round(bounds[2], 3) == 0.9
    finally:
        ed.price_axis_left_from_ocr = original_axis_left
        app.destroy()


def test_line_list_includes_symbol_column():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app._create_item("BUY", 0.5, use_form_order_price=False)
        values = app.line_list.item("1", "values")
        assert values[0] == "BUY"
        assert values[1] == "XAUUSD"
    finally:
        app.destroy()


def test_refresh_line_list_does_not_run_frame_recognition():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.items = [make_item("BUY", "4036.41")]
        app.selected_id = app.items[0].item_id
        app.sync_items_from_current_frame_quiet = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("refresh_line_list must not recognize frames")
        )
        app.refresh_line_list()
        assert app.line_list.get_children()
    finally:
        app.destroy()


def test_form_state_round_trip_restores_inputs():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.symbol_var.set("BTCUSD")
        app.lot_var.set("0.05")
        app.contract_size_var.set("7")
        app.export_start_var.set("00:10:00")
        app.export_end_var.set("00:12:00")
        state = app.current_form_state()
        app.symbol_var.set("XAUUSD")
        app.lot_var.set("1")
        app.contract_size_var.set("100")
        app.export_start_var.set("00:00:00")
        app.export_end_var.set("00:01:00")
        app.apply_form_state(state)
        assert app.symbol_var.get() == "BTCUSD"
        assert app.lot_var.get() == "0.05"
        assert app.contract_size_var.get() == "7"
        assert app.export_start_var.get() == "00:10:00"
        assert app.export_end_var.get() == "00:12:00"
    finally:
        app.destroy()


def test_load_layout_selects_first_item_and_syncs_form():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        payload = {
            "form": app.current_form_state(),
            "items": [
                {
                    "item_id": 10,
                    "side": "SELL",
                    "symbol": "BTCUSD",
                    "lot": "0.05",
                    "calc_mode": "合约量",
                    "contract_size": "7",
                    "tick_size": "1",
                    "tick_value": "1",
                    "chart_price_top": "70100",
                    "chart_price_bottom": "69900",
                    "order_price_text": "70050",
                    "bid_price_start": "70000",
                    "bid_price_end": "70000",
                    "ask_price_start": "70001",
                    "ask_price_end": "70001",
                    "amount": "0",
                    "end_amount": "0",
                    "currency": "USD",
                    "y_norm": 0.25,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            original_dialog = ed.filedialog.askopenfilename
            ed.filedialog.askopenfilename = lambda **_kwargs: str(path)
            try:
                app.load_layout()
            finally:
                ed.filedialog.askopenfilename = original_dialog
        assert app.selected_id == 10
        assert app.symbol_var.get() == "BTCUSD"
        assert app.lot_var.get() == "0.05"
        assert "SELL" in app.selected_label.cget("text")
    finally:
        app.destroy()


def test_safe_y_norm_rejects_non_finite_and_clamps_range():
    assert ed.safe_y_norm("nan") == 0.5
    assert ed.safe_y_norm("inf") == 0.5
    assert ed.safe_y_norm("-1") == 0.0
    assert ed.safe_y_norm("2") == 1.0
    assert ed.safe_y_norm("0.25") == 0.25


def test_safe_item_id_replaces_invalid_and_duplicate_ids():
    used = {2}
    assert ed.safe_item_id("nan", used, 1) == 1
    assert ed.safe_item_id("2", used, 1) == 1
    assert ed.safe_item_id("5", used, 1) == 5
    assert ed.safe_item_id("-1", used, 3) == 3


def test_safe_side_accepts_only_buy_or_sell():
    assert ed.safe_side("buy") == "BUY"
    assert ed.safe_side(" Sell ") == "SELL"
    assert ed.safe_side("abc") == "BUY"
    assert ed.safe_side("", "SELL") == "SELL"
    assert ed.safe_side("", "bad") == "BUY"


def test_invalid_side_defaults_to_buy_pricing_and_label():
    item = make_item("abc", "4036.41")
    assert item.label(0).startswith("BUY 0.06")
    assert item.profit_breakdown(0)["price_source"] == "Bid"
    assert item.current_amount_text(0) == "-305.04"


def test_load_layout_keeps_items_with_bad_y_norm_at_default_position():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        payload = {
            "form": app.current_form_state(),
            "items": [
                {
                    "item_id": 21,
                    "side": "BUY",
                    "symbol": "XAUUSD",
                    "lot": "0.06",
                    "calc_mode": "合约量",
                    "contract_size": "100",
                    "tick_size": "0.01",
                    "tick_value": "1",
                    "chart_price_top": "4101.85",
                    "chart_price_bottom": "3954.60",
                    "order_price_text": "4036.41",
                    "bid_price_start": "3985.57",
                    "ask_price_start": "3985.70",
                    "amount": "0",
                    "end_amount": "0",
                    "currency": "USD",
                    "y_norm": "nan",
                },
                {
                    "item_id": 22,
                    "side": "SELL",
                    "symbol": "XAUUSD",
                    "lot": "0.06",
                    "calc_mode": "合约量",
                    "contract_size": "100",
                    "tick_size": "0.01",
                    "tick_value": "1",
                    "chart_price_top": "4101.85",
                    "chart_price_bottom": "3954.60",
                    "order_price_text": "4012.18",
                    "bid_price_start": "3985.57",
                    "ask_price_start": "3985.70",
                    "amount": "0",
                    "end_amount": "0",
                    "currency": "USD",
                    "y_norm": "2",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_y_layout.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            original_dialog = ed.filedialog.askopenfilename
            ed.filedialog.askopenfilename = lambda **_kwargs: str(path)
            try:
                app.load_layout()
            finally:
                ed.filedialog.askopenfilename = original_dialog
        assert len(app.items) == 2
        assert app.items[0].y_norm == 0.5
        assert app.items[1].y_norm == 1.0
    finally:
        app.destroy()


def test_load_layout_normalizes_bad_side_to_buy():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        payload = {
            "form": app.current_form_state(),
            "items": [
                {
                    "item_id": 31,
                    "side": "abc",
                    "symbol": "XAUUSD",
                    "lot": "0.06",
                    "calc_mode": "合约量",
                    "contract_size": "100",
                    "tick_size": "0.01",
                    "tick_value": "1",
                    "chart_price_top": "4101.85",
                    "chart_price_bottom": "3954.60",
                    "order_price_text": "4036.41",
                    "bid_price_start": "3985.57",
                    "ask_price_start": "3985.70",
                    "amount": "0",
                    "end_amount": "0",
                    "currency": "USD",
                    "y_norm": "0.5",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_side_layout.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            original_dialog = ed.filedialog.askopenfilename
            ed.filedialog.askopenfilename = lambda **_kwargs: str(path)
            try:
                app.load_layout()
            finally:
                ed.filedialog.askopenfilename = original_dialog
        assert app.items[0].side == "BUY"
        assert app.side_var.get() == "BUY"
        assert "BUY" in app.selected_label.cget("text")
    finally:
        app.destroy()


def test_load_layout_keeps_items_with_bad_or_duplicate_ids():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        base_item = {
            "side": "BUY",
            "symbol": "XAUUSD",
            "lot": "0.06",
            "calc_mode": "合约量",
            "contract_size": "100",
            "tick_size": "0.01",
            "tick_value": "1",
            "chart_price_top": "4101.85",
            "chart_price_bottom": "3954.60",
            "order_price_text": "4036.41",
            "bid_price_start": "3985.57",
            "ask_price_start": "3985.70",
            "amount": "0",
            "end_amount": "0",
            "currency": "USD",
            "y_norm": "0.5",
        }
        payload = {
            "form": app.current_form_state(),
            "items": [
                dict(base_item, item_id="nan"),
                dict(base_item, item_id=1, side="SELL"),
                dict(base_item, item_id=1, side="BUY"),
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_id_layout.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            original_dialog = ed.filedialog.askopenfilename
            ed.filedialog.askopenfilename = lambda **_kwargs: str(path)
            try:
                app.load_layout()
            finally:
                ed.filedialog.askopenfilename = original_dialog
        ids = [item.item_id for item in app.items]
        assert ids == [1, 2, 3]
        assert len(set(ids)) == 3
        assert app.next_item_id == 4
        assert set(app.line_list.get_children()) == {"1", "2", "3"}
    finally:
        app.destroy()


def test_layout_payload_applies_selected_form_and_normalizes_keyframes():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        app.select_item(item.item_id)
        app.order_price_var.set("4020.25")
        app.lot_var.set("0.07")
        app.price_keyframes = [
            {"progress": 0.8, "bid": 3990, "ask": 3990.2},
            {"progress": 0.2, "bid": 3980, "ask": 3980.2},
        ]
        payload = app.layout_payload()
        saved_item = payload["items"][0]
        assert saved_item["order_price_text"] == "4020.25"
        assert saved_item["lot"] == "0.07"
        assert [keyframe["progress"] for keyframe in payload["price_keyframes"]] == [0.2, 0.8]
        assert all("created" in keyframe for keyframe in payload["price_keyframes"])
    finally:
        app.destroy()


def test_load_layout_recovers_global_keyframes_from_legacy_item():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        payload = {
            "items": [
                {
                    "item_id": 11,
                    "side": "BUY",
                    "symbol": "XAUUSD",
                    "lot": "0.06",
                    "calc_mode": "合约量",
                    "contract_size": "100",
                    "tick_size": "0.01",
                    "tick_value": "1",
                    "chart_price_top": "4101.85",
                    "chart_price_bottom": "3954.60",
                    "order_price_text": "4036.41",
                    "bid_price_start": "3985.57",
                    "ask_price_start": "3985.70",
                    "price_keyframes": [{"progress": 0.25, "bid": 3990, "ask": 3990.2}],
                    "amount": "0",
                    "end_amount": "0",
                    "currency": "USD",
                    "y_norm": 0.4,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy_layout.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            original_dialog = ed.filedialog.askopenfilename
            ed.filedialog.askopenfilename = lambda **_kwargs: str(path)
            try:
                app.load_layout()
            finally:
                ed.filedialog.askopenfilename = original_dialog
        assert len(app.price_keyframes) == 1
        assert app.price_keyframes[0]["progress"] == 0.25
        assert app.next_price_keyframe_id == 2
    finally:
        app.destroy()


def test_load_layout_accepts_legacy_order_price_key():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        payload = {
            "items": [
                {
                    "item_id": 12,
                    "side": "BUY",
                    "symbol": "XAUUSD",
                    "lot": "0.06",
                    "calc_mode": "合约量",
                    "contract_size": "100",
                    "tick_size": "0.01",
                    "tick_value": "1",
                    "chart_price_top": "4101.85",
                    "chart_price_bottom": "3954.60",
                    "order_price": "4036.41",
                    "bid_price_start": "3985.57",
                    "bid_price_end": "3979.11",
                    "ask_price_start": "3985.70",
                    "ask_price_end": "3979.26",
                    "amount": "0",
                    "end_amount": "0",
                    "currency": "USD",
                    "y_norm": 0.4,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy_order_price.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            original_dialog = ed.filedialog.askopenfilename
            ed.filedialog.askopenfilename = lambda **_kwargs: str(path)
            try:
                app.load_layout()
            finally:
                ed.filedialog.askopenfilename = original_dialog
        item = app.items[0]
        assert item.order_price_text == "4036.41"
        assert item.current_amount_text(0) == "-305.04"
        assert app.order_price_var.get() == "4036.41"
    finally:
        app.destroy()


def test_preview_font_size_scales_with_display_width():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.display_rect = (0, 0, 1080, 2400)
        app.chart_bounds_norm = (0, 0, 0.845, 1)
        assert app.preview_font_size() == 34
        app.display_rect = (0, 0, 320, 700)
        assert app.preview_font_size() == 20
        assert app.export_font_size(1080) == 36
    finally:
        app.destroy()


def test_visual_style_changes_line_style_without_shrinking_order_font():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.display_rect = (0, 0, 1080, 2400)
        app.chart_bounds_norm = (0, 0, 0.845, 1)
        app.visual_style_var.set("MT5 原版")
        original_preview = app.preview_font_size()
        original_export = app.export_font_size(1080)
        original_thickness = app.visual_style()["line_thickness"]
        app.visual_style_var.set("粗线清晰")
        assert app.preview_font_size() == original_preview
        assert app.export_font_size(1080) == original_export
        assert app.visual_style()["line_thickness"] > original_thickness
    finally:
        app.destroy()


def test_dark_visual_style_keeps_mt5_order_label_font_size():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.display_rect = (0, 0, 1080, 2400)
        app.chart_bounds_norm = (0, 0, 0.845, 1)
        app.visual_style_var.set("MT5 原版")
        original_preview = app.preview_font_size()
        original_export = app.export_font_size(845)
        app.visual_style_var.set("MT5 深色")
        assert app.preview_font_size() == original_preview
        assert app.export_font_size(845) == original_export
        assert app.export_font_size(845) >= 34
    finally:
        app.destroy()


def test_visual_style_is_saved_and_restored_in_form_state():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.visual_style_var.set("MT5 深色")
        form = app.current_form_state()
        assert form["visual_style"] == "MT5 深色"
        app.visual_style_var.set("MT5 原版")
        app.apply_form_state(form)
        assert app.visual_style_var.get() == "MT5 深色"
    finally:
        app.destroy()


def test_export_dashed_line_uses_selected_visual_style():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("SELL", "4012.18")
        item.y_norm = 0.5
        app.items = [item]
        app.chart_bounds_norm = (0, 0, 0.8, 1)
        app.visual_style_var.set("粗线清晰")
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        calls = []
        original_dash = app._draw_mt5_rect_dash_cv
        original_labels = app._draw_labels_cv
        app._draw_mt5_rect_dash_cv = lambda _frame, x1, y1, x2, y2, color, thickness: calls.append(
            (x1, x2, color, thickness)
        )
        app._draw_labels_cv = lambda *args, **kwargs: None
        try:
            app._draw_overlay_on_frame(frame, 0, sync_axis=False, sync_market=False)
        finally:
            app._draw_mt5_rect_dash_cv = original_dash
            app._draw_labels_cv = original_labels
        assert calls
        assert calls[0][2] == app._hex_to_bgr(ed.VISUAL_STYLE_PRESETS["粗线清晰"]["sell_color"])
        assert calls[0][3] == ed.VISUAL_STYLE_PRESETS["粗线清晰"]["export_line_thickness"]
        assert calls[0][1] - calls[0][0] == ed.VISUAL_STYLE_PRESETS["粗线清晰"]["export_line_dash"][0]
    finally:
        app.destroy()


def test_profit_breakdown_exposes_prices_diff_and_source():
    item = make_item("SELL", "4012.18")
    breakdown = item.profit_breakdown(0)
    assert breakdown["price_source"] == "Ask"
    assert round(breakdown["open_price"], 2) == 4012.18
    assert round(breakdown["current_price"], 2) == 3985.70
    assert round(breakdown["profit_diff"], 2) == 26.48
    assert round(breakdown["profit"], 2) == 158.88


def test_order_price_empty_keeps_y_position():
    item = make_item("BUY", "", y_norm=0.44441426146010393)
    assert item.sync_y_from_order_price() is None
    assert item.current_amount_text(0) == "-305.04"


def test_invalid_explicit_order_price_does_not_fallback_to_line_position():
    item = make_item("BUY", "abc", y_norm=0.44441426146010393)
    assert item.order_price() is None
    assert item.current_amount_text(0) == "待计算"


def test_equal_chart_axis_does_not_invent_order_price():
    item = make_item("BUY", "", y_norm=0.4)
    item.chart_price_top = "4000"
    item.chart_price_bottom = "4000"
    assert item.order_price() is None
    item.sync_order_price_from_y()
    assert item.order_price_text == ""


def test_price_axis_status_messages():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("BUY", "4000")
        item.chart_price_top = "4000"
        item.chart_price_bottom = "4000"
        assert "不能相同" in app.price_axis_status_message(item)
        item.chart_price_top = "3990"
        item.chart_price_bottom = "4000"
        assert "反向价格轴" in app.price_axis_status_message(item)
    finally:
        app.destroy()


def test_dragging_selected_line_refreshes_order_price_and_selected_label():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app._chart_display_rect = lambda: (0, 0, 1000, 1000)
        item = app._create_item("BUY", 0.25, use_form_order_price=False)
        item.chart_price_top = "4100"
        item.chart_price_bottom = "4000"
        item.bid_price_start = "4050"
        item.bid_price_end = "4050"
        item.contract_size = "100"
        item.lot = "0.01"
        item.sync_order_price_from_y()
        app.select_item(item.item_id)
        before = app.selected_label.cget("text")
        app.dragging_id = item.item_id

        class Event:
            x = 500
            y = 750

        app.on_canvas_drag(Event())

        assert item.y_norm == 0.75
        assert app.order_price_var.get() == "4025.00"
        assert app.selected_label.cget("text") != before
        assert "+25.00 USD" in app.selected_label.cget("text")
        assert "+25.00 USD" in app.calc_check_var.get()
    finally:
        app.destroy()


def test_dragging_line_recalculates_profit_from_current_frame_prices():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_effective = ed.recognize_effective_bid_ask_from_frame
    calls = {"axis": 0, "market": 0}
    try:
        app._chart_display_rect = lambda: (0, 0, 1000, 1000)
        item = app._create_item("BUY", 0.2, use_form_order_price=False)
        item.chart_price_top = "4400"
        item.chart_price_bottom = "4300"
        item.bid_price_start = "4326.64"
        item.ask_price_start = "4326.64"
        item.lot = "0.06"
        item.contract_size = "100"
        app.select_item(item.item_id)

        app.current_frame_bgr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.chart_bounds_norm = (0, 0, 1, 1)
        def fake_axis(_frame):
            calls["axis"] += 1
            return {"scale": -0.1, "offset": 4400.0}
        def fake_market(_frame):
            calls["market"] += 1
            return (4326.64, 4326.64)
        ed.fit_price_axis_from_ocr = fake_axis
        ed.recognize_effective_bid_ask_from_frame = fake_market
        app.dragging_id = item.item_id

        class Event:
            x = 500
            y = 800

        app.on_canvas_drag(Event())

        assert item.y_norm == 0.8
        assert item.order_price_text == "4320.00"
        assert item.bid_price_start == "4326.64"
        assert item.current_amount_text(0) == "+39.84"
        assert "+39.84 USD" in app.selected_label.cget("text")
        assert calls == {"axis": 0, "market": 0}
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_effective_bid_ask_from_frame = original_effective
        app.destroy()


def test_current_price_realtime_sync_tracks_moving_cursor_label():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_effective = ed.recognize_effective_bid_ask_from_frame
    try:
        app.current_frame_bgr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.chart_bounds_norm = (0, 0, 1, 1)
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4400.0}
        calls = {"count": 0}

        def fake_effective(_frame):
            calls["count"] += 1
            price = 4326.64 if calls["count"] < 2 else 4327.14
            return price, price

        ed.recognize_effective_bid_ask_from_frame = fake_effective
        item = app._create_item("BUY", 0.8, use_form_order_price=False)
        app.sync_items_from_current_frame_quiet(force=True, sync_axis=True, sync_market=True)
        assert item.order_price_text == "4320.08"
        assert item.current_amount_text(0) == "+39.36"

        app.current_frame_index += 10
        assert app.sync_market_from_current_frame_realtime(force=True) is True

        assert item.bid_price_start == "4327.14"
        assert item.current_amount_text(0) == "+42.36"
        assert "+42.36 USD" in item.label(0)
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_effective_bid_ask_from_frame = original_effective
        app.destroy()


def test_current_price_line_hint_overrides_wrong_ocr_profit_sign():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    originals = (
        ed.fit_price_axis_from_ocr,
        ed.call_current_market_price,
        ed.recognize_current_price_from_line,
        ed.recognize_effective_bid_ask_from_frame,
    )
    try:
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.current_frame_index = 1
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.symbol_var.set("XAUUSD")
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -1.0, "offset": 200.0}
        ed.call_current_market_price = lambda _frame, axis_fit=None: 101.0
        ed.recognize_current_price_from_line = lambda _frame, axis_fit=None: 99.0
        ed.recognize_effective_bid_ask_from_frame = lambda *_args, **_kwargs: (101.0, 101.0)
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "XAUUSD", "100", "200", "0", "", "",
            "", "", "", "", "合约量", "0.01", "1", "100.00",
        )
        app.items = [item]
        app.selected_id = None

        app.sync_items_from_frame_quiet(frame, force=True, frame_key=101, sync_axis=True, sync_market=True)

        assert item.current_price_value(0) == 99.0
        assert item.current_amount_text(0) == "-100.00"
    finally:
        (
            ed.fit_price_axis_from_ocr,
            ed.call_current_market_price,
            ed.recognize_current_price_from_line,
            ed.recognize_effective_bid_ask_from_frame,
        ) = originals
        app.destroy()


def test_buy_visual_current_below_line_forces_loss_when_order_price_is_stale():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    originals = (
        ed.fit_price_axis_from_ocr,
        ed.call_current_market_price,
        ed.recognize_current_price_from_line,
        ed.recognize_effective_bid_ask_from_frame,
    )
    try:
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.current_frame_index = 1
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.symbol_var.set("XAUUSD")
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -1.0, "offset": 200.0}
        ed.call_current_market_price = lambda _frame, axis_fit=None: 95.0
        ed.recognize_current_price_from_line = lambda _frame, axis_fit=None: 95.0
        ed.recognize_effective_bid_ask_from_frame = lambda *_args, **_kwargs: (95.0, 95.0)
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "XAUUSD", "100", "200", "0", "", "",
            "", "", "", "", "合约量", "0.01", "1", "90.00",
        )
        item._visual_order_price_preferred = True
        app.items = [item]
        app.selected_id = None

        app.sync_items_from_frame_quiet(frame, force=True, frame_key=102, sync_axis=True, sync_market=True)

        assert item.order_price_text == "100.50"
        assert item.current_price_value(0) == 95.0
        assert item.current_amount_text(0) == "-550.00"
    finally:
        (
            ed.fit_price_axis_from_ocr,
            ed.call_current_market_price,
            ed.recognize_current_price_from_line,
            ed.recognize_effective_bid_ask_from_frame,
        ) = originals
        app.destroy()


def test_visual_order_price_locks_after_first_axis_resolution():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_market = ed.recognize_current_market_price
    try:
        frame = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.current_frame_index = 1
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.symbol_var.set("XAUUSD")
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4400.0}
        ed.recognize_current_market_price = lambda _frame: 4326.64

        item = app._create_item("BUY", 0.8, use_form_order_price=False)
        assert item.order_price_text == "4320.08"
        assert round(item.order_price(), 3) == 4320.08
        assert getattr(item, "_locked_order_price_internal", None) is not None

        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.2, "offset": 4500.0}
        app._frame_vision_cache.clear()
        app.current_frame_index = 2
        app.sync_items_from_current_frame_quiet(force=True, sync_axis=True, sync_market=True)

        assert item.order_price_text == "4320.08"
        assert round(item.order_price(), 3) == 4320.08
        assert 0.0 <= item.y_norm <= 1.0
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_current_market_price = original_market
        app.destroy()


def test_authoritative_current_line_bypasses_stale_large_jump_guard():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    originals = (
        ed.fit_price_axis_from_ocr,
        ed.call_current_market_price,
        ed.recognize_current_price_from_line,
        ed.recognize_effective_bid_ask_from_frame,
    )
    try:
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.current_frame_index = 1
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.symbol_var.set("XAUUSD")
        app._last_stable_current_price = 150.0
        app._last_stable_bid = 150.0
        app._last_stable_ask = 150.0
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -1.0, "offset": 200.0}
        ed.call_current_market_price = lambda _frame, axis_fit=None: 150.0
        ed.recognize_current_price_from_line = lambda _frame, axis_fit=None: 95.0
        ed.recognize_effective_bid_ask_from_frame = lambda *_args, **_kwargs: (150.0, 150.0)
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "XAUUSD", "100", "200", "0", "", "",
            "", "", "", "", "合约量", "0.01", "1", "100.00",
        )
        app.items = [item]
        app.selected_id = None

        app.sync_items_from_frame_quiet(frame, force=True, frame_key=103, sync_axis=True, sync_market=True)

        assert item.current_price_value(0) == 95.0
        assert item.current_amount_text(0) == "-500.00"
    finally:
        (
            ed.fit_price_axis_from_ocr,
            ed.call_current_market_price,
            ed.recognize_current_price_from_line,
            ed.recognize_effective_bid_ask_from_frame,
        ) = originals
        app.destroy()


def test_realtime_stabilizer_repairs_sp500_missing_digit_before_freezing():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.symbol_var.set("SP500")
        app._last_stable_current_price = 7460.0
        app._last_stable_bid = 7460.0
        app._last_stable_ask = 7460.0

        bid, ask, current = app._stabilize_market_values(745.18, 745.18, 745.18)

        assert round(current, 2) == 7451.80
        assert round(bid, 2) == 7451.80
        assert round(ask, 2) == 7451.80
    finally:
        app.destroy()


def test_market_sync_rejects_sp500_price_outside_visible_axis():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    originals = (
        ed.fit_price_axis_from_ocr,
        ed.call_current_market_price,
        ed.recognize_current_price_from_line,
        ed.recognize_effective_bid_ask_from_frame,
    )
    try:
        frame = np.full((1000, 1000, 3), 0, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.current_frame_index = 1
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.symbol_var.set("SP500")
        app._last_stable_current_price = 7460.0
        app._last_stable_bid = 7460.0
        app._last_stable_ask = 7460.0
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.03, "offset": 7480.0}
        ed.call_current_market_price = lambda _frame, axis_fit=None: 8111.2118
        ed.recognize_current_price_from_line = lambda _frame, axis_fit=None: None
        ed.recognize_effective_bid_ask_from_frame = lambda *_args, **_kwargs: (8111.2118, 8111.2118)
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "SP500", "100", "7480", "7450", "", "",
            "", "", "", "", "合约量", "0.1", "10", "7450.00",
        )
        app.items = [item]
        app.selected_id = None

        app.sync_items_from_frame_quiet(frame, force=True, frame_key=8801, sync_axis=True, sync_market=True)

        assert item.current_price_value(0) == 7460.0
        assert item.current_amount_text(0) == "+1 000.00"
    finally:
        (
            ed.fit_price_axis_from_ocr,
            ed.call_current_market_price,
            ed.recognize_current_price_from_line,
            ed.recognize_effective_bid_ask_from_frame,
        ) = originals
        app.destroy()


def test_scanned_keyframes_drop_sp500_outlier_jump():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.symbol_var.set("SP500")
        keyframes = [
            {"progress": 0.1, "bid": 7460.0, "ask": 7460.0, "created": 1},
            {"progress": 0.2, "bid": 8111.2118, "ask": 8111.2118, "created": 2},
            {"progress": 0.3, "bid": 7462.0, "ask": 7462.0, "created": 3},
        ]

        sanitized = app.sanitize_price_keyframes_for_symbol(keyframes)

        assert [item["created"] for item in sanitized] == [1, 3]
        assert [round(item["bid"], 2) for item in sanitized] == [7460.0, 7462.0]
    finally:
        app.destroy()


def test_axis_fit_guard_rejects_large_sp500_axis_jump():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        previous = {"scale": -0.03, "offset": 7480.0}
        current = {"scale": -0.0737, "offset": 6330.0}

        guarded = app.guard_axis_fit_against_large_jump(previous, current, 288, 2160)

        assert guarded is previous
    finally:
        app.destroy()


def test_export_line_y_tracks_current_axis_not_first_frame_lock():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    try:
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.is_exporting = True
        app._export_locked_axis_fit = {"scale": -1.0, "offset": 120.0}
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -1.0, "offset": 200.0}
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.1,
            "XAUUSD", "100", "", "", "", "",
            "", "", "", "", "合约量", "0.01", "1", "100.00",
        )
        item._locked_order_price = "100.00"
        item._locked_order_price_internal = "100.00"
        app.items = [item]
        app.selected_id = None

        app.sync_items_from_frame_quiet(frame, force=True, frame_key=("export", 42), sync_axis=True, sync_market=False)

        assert 0.49 < item.y_norm < 0.51
        assert item.chart_price_top == "200.00"
        assert item.chart_price_bottom == "1.00"
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        app.destroy()


def test_export_axis_ocr_miss_uses_last_reliable_axis_not_first_frame_lock():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    try:
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.is_exporting = True
        app._export_locked_axis_fit = {"scale": -1.0, "offset": 120.0}
        app._last_axis_fit = {"scale": -1.0, "offset": 200.0}
        ed.fit_price_axis_from_ocr = lambda _frame: None
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.1,
            "XAUUSD", "100", "", "", "", "",
            "", "", "", "", "合约量", "0.01", "1", "100.00",
        )
        item._locked_order_price = "100.00"
        item._locked_order_price_internal = "100.00"
        app.items = [item]
        app.selected_id = None

        app.sync_items_from_frame_quiet(frame, force=True, frame_key=("export", 43), sync_axis=True, sync_market=False)

        assert 0.49 < item.y_norm < 0.51
        assert item.chart_price_top == "200.00"
        assert item.chart_price_bottom == "1.00"
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        app.destroy()


def test_export_primes_axis_before_time_window_line_becomes_active():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    try:
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.duration_sec = 10.0
        app.is_exporting = True
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -1.0, "offset": 200.0}
        item = ed.OverlayItem(
            1, "SELL", "1", "0", "0", "USD", 0.45,
            "XAUUSD", "100", "", "", "", "",
            "", "", "", "", "合约量", "0.01", "1", "100.00",
            None, "5.0", "",
        )
        item._locked_order_price = "100.00"
        item._locked_order_price_internal = "100.00"
        app.items = [item]
        app.selected_id = None

        changed = app.sync_items_from_frame_quiet(
            frame,
            force=True,
            frame_key=("export", 1),
            sync_axis=True,
            sync_market=False,
            active_seconds=1.0,
            duration_sec=10.0,
        )

        assert changed is False
        assert app._last_axis_fit == {"scale": -1.0, "offset": 200.0}
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        app.destroy()


def test_sell_line_waits_until_price_reaches_order_price_keyframe():
    item = ed.OverlayItem(
        1, "SELL", "1", "0", "0", "USD", 0.5,
        "XAUUSD", "100", "", "", "", "",
        "", "", "", "", "合约量", "0.01", "1", "4103.92",
        [
            {"progress": 0.10, "bid": 4110.0, "ask": 4110.0, "created": 1},
            {"progress": 0.30, "bid": 4100.0, "ask": 4100.0, "created": 2},
        ],
        "0", "",
    )

    auto_time = ed.order_price_activation_time(item, 20.0)
    item._auto_line_start_time = auto_time

    assert 4.42 < auto_time < 4.44
    assert not item.active_at_time(4.3, 20.0)
    assert item.active_at_time(4.5, 20.0)


def test_buy_line_waits_until_price_reaches_order_price_keyframe():
    item = ed.OverlayItem(
        1, "BUY", "1", "0", "0", "USD", 0.5,
        "XAUUSD", "100", "", "", "", "",
        "", "", "", "", "合约量", "0.01", "1", "4103.92",
        [
            {"progress": 0.10, "bid": 4100.0, "ask": 4100.0, "created": 1},
            {"progress": 0.30, "bid": 4110.0, "ask": 4110.0, "created": 2},
        ],
        "0", "",
    )

    auto_time = ed.order_price_activation_time(item, 20.0)
    item._auto_line_start_time = auto_time

    assert 3.56 < auto_time < 3.58
    assert not item.active_at_time(3.4, 20.0)
    assert item.active_at_time(3.7, 20.0)


def test_auto_activation_allows_manual_start_within_one_frame():
    app = object.__new__(ed.VideoOverlayEditor)
    app.duration_sec = 12.4
    app.fps = 15.0
    item = ed.OverlayItem(
        1, "BUY", "1", "0", "0", "USD", 0.5,
        "SP500", "100", "", "", "", "",
        "", "", "", "", "合约量", "0.1", "10", "7512.00",
        [
            {"progress": 7 / 185, "bid": 7512.0, "ask": 7512.0, "created": 1},
            {"progress": 8 / 185, "bid": 7513.25, "ask": 7513.25, "created": 2},
        ],
        f"{7 / 15:.6f}", "",
    )
    app.items = [item]

    app.prepare_export_item_activation_times(12.4)

    assert abs(item._auto_line_start_time - 7 / 15) < 1e-6
    assert item.active_at_time(7 / 15, 12.4)


def test_source_white_cursor_artifacts_are_removed_inside_chart_only():
    app = object.__new__(ed.VideoOverlayEditor)
    app.chart_bounds_norm = (0.1, 0.1, 0.8, 0.9)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[40:210, 150:152] = (255, 255, 255)
    frame[120:122, 40:250] = (255, 255, 255)
    frame[40:210, 290:292] = (255, 255, 255)

    cleaned = ed.VideoOverlayEditor.remove_source_white_cursor_artifacts(app, frame)

    assert int(np.max(cleaned[60:205, 150:152])) < 120
    assert int(np.max(cleaned[120:122, 45:245])) < 120
    assert int(np.max(cleaned[40:210, 290:292])) == 255


def test_market_sync_uses_last_reliable_price_when_one_frame_ocr_fails():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    originals = (
        ed.fit_price_axis_from_ocr,
        ed.call_current_market_price,
        ed.recognize_current_price_from_line,
        ed.recognize_effective_bid_ask_from_frame,
    )
    try:
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.current_frame_index = 2
        app.chart_bounds_norm = (0, 0, 1, 1)
        app.symbol_var.set("XAUUSD")
        app._last_stable_current_price = 99.5
        app._last_stable_bid = 99.5
        app._last_stable_ask = 99.5
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -1.0, "offset": 200.0}
        ed.call_current_market_price = lambda _frame, axis_fit=None: None
        ed.recognize_current_price_from_line = lambda _frame, axis_fit=None: None
        ed.recognize_effective_bid_ask_from_frame = lambda *_args, **_kwargs: (None, None)
        item = ed.OverlayItem(
            1, "BUY", "1", "0", "0", "USD", 0.5,
            "XAUUSD", "100", "200", "0", "", "",
            "", "", "", "", "合约量", "0.01", "1", "100.00",
        )
        app.items = [item]
        app.selected_id = None

        app.sync_items_from_frame_quiet(frame, force=True, frame_key=102, sync_axis=True, sync_market=True)

        assert item.current_price_value(0) == 99.5
        assert item.current_amount_text(0) == "-50.00"
    finally:
        (
            ed.fit_price_axis_from_ocr,
            ed.call_current_market_price,
            ed.recognize_current_price_from_line,
            ed.recognize_effective_bid_ask_from_frame,
        ) = originals
        app.destroy()


def test_realtime_sync_keeps_internal_sub_cent_price_for_profit_last_digit():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_market = ed.recognize_current_market_price
    try:
        app.current_frame_bgr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.chart_bounds_norm = (0, 0, 1, 1)
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4400.0}
        ed.recognize_current_market_price = lambda _frame: 4326.641

        item = app._create_item("BUY", 0.8, use_form_order_price=False)
        app.sync_items_from_current_frame_quiet(force=True, sync_axis=True, sync_market=True)

        assert item.order_price_text == "4320.08"
        assert item.bid_price_start == "4326.64"
        assert item.current_amount_text(0) == "+39.37"
        assert item.profit_breakdown(0)["current_price"] == 4326.641
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_current_market_price = original_market
        app.destroy()


def test_cached_frame_vision_reuses_axis_for_current_price_detection():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_tag = ed.recognize_current_price_tag
    original_line = ed.recognize_current_price_from_line
    original_bid_ask = ed.recognize_bid_ask_from_frame
    try:
        calls = {"axis": 0, "tag_axis": None}
        frame = np.full((100, 100, 3), 255, dtype=np.uint8)

        def fake_axis(_frame):
            calls["axis"] += 1
            return {"scale": -0.1, "offset": 4400.0}

        def fake_tag(_frame, axis_fit=None):
            calls["tag_axis"] = axis_fit
            return 4326.79

        ed.fit_price_axis_from_ocr = fake_axis
        ed.recognize_current_price_tag = fake_tag
        ed.recognize_current_price_from_line = lambda _frame, axis_fit=None: None
        ed.recognize_bid_ask_from_frame = lambda _frame: (None, None)

        vision = app._cached_frame_vision(frame, "same-frame", need_axis=True, need_market=True)

        assert calls["axis"] == 1
        assert calls["tag_axis"] == {"scale": -0.1, "offset": 4400.0}
        assert vision["current_price"] == 4326.79
        assert vision["bid"] == 4326.79
        assert vision["ask"] == 4326.79
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_current_price_tag = original_tag
        ed.recognize_current_price_from_line = original_line
        ed.recognize_bid_ask_from_frame = original_bid_ask
        app.destroy()


def test_warmup_result_marks_market_ready_for_cache_reuse():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_market = ed.recognize_current_market_price
    try:
        app.current_frame_bgr = np.full((100, 100, 3), 255, dtype=np.uint8)
        app.current_frame_index = 7
        axis_calls = {"count": 0}
        market_calls = {"count": 0}

        def fake_axis(_frame):
            axis_calls["count"] += 1
            return {"scale": -0.1, "offset": 4400.0}

        def fake_market(_frame, axis_fit=None):
            market_calls["count"] += 1
            return 4326.79

        ed.fit_price_axis_from_ocr = fake_axis
        ed.recognize_current_market_price = fake_market
        app._vision_warmup_token = 10
        app.apply_frame_warmup_result(
            10,
            7,
            {
                "axis_fit": {"scale": -0.1, "offset": 4400.0},
                "axis_ready": True,
                "market_ready": True,
                "current_price": 4326.79,
                "bid": 4326.79,
                "ask": 4326.79,
            },
        )
        vision = app._cached_frame_vision(app.current_frame_bgr, 7, need_axis=True, need_market=True)
        assert vision["market_ready"] is True
        assert vision["bid"] == 4326.79
        assert axis_calls["count"] == 0
        assert market_calls["count"] == 0
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_current_market_price = original_market
        app.destroy()


def test_refresh_selected_label_fills_pending_prices_from_current_frame():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = app._create_item("BUY", 0.8, use_form_order_price=False)
        item.order_price_text = ""
        item.bid_price_start = ""
        item.ask_price_start = ""
        item.current_price_start = ""
        item.current_price_end = ""
        assert item.current_amount_text(0) == "待计算"

        app.refresh_selected_label()

        assert item.order_price_text == ""
        assert item.bid_price_start == ""
        assert item.current_amount_text(0) == "待计算"
        assert "待计算" in app.selected_label.cget("text")
    finally:
        app.destroy()


def test_current_frame_sync_anchors_existing_order_price_and_uses_live_price():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_market = ed.recognize_current_market_price
    try:
        app.current_frame_bgr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.current_frame_index = 22
        app.chart_bounds_norm = (0, 0, 1, 1)
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4400.0}
        ed.recognize_current_market_price = lambda _frame: 4326.79
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        item.order_price_text = "4084.93"
        item._visual_order_price_preferred = False
        item.bid_price_start = ""
        item.ask_price_start = ""
        app.select_item(item.item_id)

        assert app.sync_items_from_current_frame_quiet(force=True, sync_axis=True) is True

        assert item.order_price_text == "4084.93"
        assert item.y_norm == 1.0
        assert item.bid_price_start == "4326.79"
        assert item.current_amount_text(0) == "+1 451.16"
        assert "待计算" not in item.label(0)
        assert app.order_price_var.get() == "4084.93"
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_current_market_price = original_market
        app.destroy()


def test_existing_order_line_follows_price_axis_when_chart_scale_changes():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_market = ed.recognize_current_market_price
    try:
        frame = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.current_frame_bgr = frame
        app.chart_bounds_norm = (0, 0, 1, 1)
        ed.recognize_current_market_price = lambda _frame: 4326.79
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        item.order_price_text = "4300.00"
        item._visual_order_price_preferred = False
        item.bid_price_start = ""
        item.ask_price_start = ""
        app.items = [item]

        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4400.0}
        app.current_frame_index = 1
        app.sync_items_from_current_frame_quiet(force=True, sync_axis=True)
        first_y = item.y_norm

        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.2, "offset": 4400.0}
        app._frame_vision_cache.clear()
        app.current_frame_index = 2
        app.sync_items_from_current_frame_quiet(force=True, sync_axis=True)

        assert item.order_price_text == "4300.00"
        assert round(first_y, 3) == 1.0
        assert abs(item.y_norm - 0.5005) < 0.001
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_current_market_price = original_market
        app.destroy()


def test_live_current_price_overrides_old_keyframes_in_preview():
    item = make_item(
        "BUY",
        "4350.05",
        keyframes=[{"progress": 0.0, "bid": 4000.00, "ask": 4000.00, "created": 1}],
    )
    item._live_current_price = "4326.79"
    assert item.current_amount_text(0) == "-139.56"


def test_precomputed_export_keyframes_override_live_axis_estimate():
    item = make_item(
        "BUY",
        "4350.05",
        keyframes=[{"progress": 0.0, "bid": 4000.00, "ask": 4000.00, "created": 1}],
    )
    item._live_current_price = "4326.79"
    item._prefer_price_keyframes = True
    assert item.current_price_value(0) == 4000.00
    assert item.current_amount_text(0) == "-2 100.30"


def test_new_item_waits_for_detected_current_price_before_showing_profit():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        assert item.bid_price_start == ""
        assert item.ask_price_start == ""
        assert item.price_keyframes == []
        assert item.current_amount_text(0) == "待计算"
        assert "待计算" in item.label(0)
    finally:
        app.destroy()


def test_new_item_does_not_run_ocr_until_auto_detect():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_effective = ed.recognize_effective_bid_ask_from_frame
    calls = {"axis": 0, "market": 0}
    try:
        app.current_frame_bgr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.chart_bounds_norm = (0, 0, 1, 1)
        app._chart_display_rect = lambda: (0, 0, 1000, 1000)
        def fake_axis(_frame):
            calls["axis"] += 1
            return {"scale": -0.1, "offset": 4400.0}
        def fake_market(_frame):
            calls["market"] += 1
            return (4326.64, 4326.64)
        ed.fit_price_axis_from_ocr = fake_axis
        ed.recognize_effective_bid_ask_from_frame = fake_market
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        assert calls == {"axis": 1, "market": 0}
        assert item.bid_price_start == ""
        assert item.ask_price_start == ""
        assert item.current_amount_text(0) == "待计算"
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_effective_bid_ask_from_frame = original_effective
        app.destroy()


def test_add_item_ignores_stale_form_order_price_without_running_ocr():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    original_effective = ed.recognize_effective_bid_ask_from_frame
    calls = {"axis": 0, "market": 0}
    try:
        app.current_frame_bgr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.chart_bounds_norm = (0, 0, 1, 1)
        def fake_axis(_frame):
            calls["axis"] += 1
            return {"scale": -0.1, "offset": 4400.0}
        def fake_market(_frame):
            calls["market"] += 1
            return (4326.64, 4326.64)
        ed.fit_price_axis_from_ocr = fake_axis
        ed.recognize_effective_bid_ask_from_frame = fake_market
        app.order_price_var.set("4079.44")
        item = app.add_item("BUY")
        assert calls == {"axis": 1, "market": 0}
        assert item.order_price_text != "4079.44"
        assert item.current_amount_text(0) == "待计算"
        assert "待计算" in item.label(0)
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        ed.recognize_effective_bid_ask_from_frame = original_effective
        app.destroy()


def test_current_frame_axis_anchors_old_layout_order_price_to_price_axis():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    original_axis = ed.fit_price_axis_from_ocr
    try:
        app.current_frame_bgr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        app.chart_bounds_norm = (0, 0, 1, 1)
        ed.fit_price_axis_from_ocr = lambda _frame: {"scale": -0.1, "offset": 4400.0}
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        item.order_price_text = "4084.48"
        item.bid_price_start = "4326.64"
        item.ask_price_start = "4326.64"
        app.select_item(item.item_id)

        app.sync_chart_axis_from_current_frame()

        assert item.order_price_text == "4084.48"
        assert app.order_price_var.get() == "4084.48"
        assert item.y_norm == 1.0
        assert item.current_amount_text(0) == "+1 452.96"
    finally:
        ed.fit_price_axis_from_ocr = original_axis
        app.destroy()


def test_keyframe_interpolation_uses_bid_for_buy_ask_for_sell():
    keyframes = [
        {"progress": 0, "bid": 3985.57, "ask": 3985.70},
        {"progress": 0.5, "bid": 3990.57, "ask": 3990.70},
        {"progress": 1, "bid": 3979.11, "ask": 3979.26},
    ]
    buy = make_item("BUY", "4036.41", keyframes)
    sell = make_item("SELL", "4012.18", keyframes)
    assert buy.current_amount_text(0) == "-305.04"
    assert buy.current_amount_text(0.5) == "-275.04"
    assert buy.current_amount_text(1) == "-343.80"
    assert sell.current_amount_text(0) == "+158.88"
    assert sell.current_amount_text(0.5) == "+128.88"
    assert sell.current_amount_text(1) == "+197.52"


def test_non_finite_keyframe_progress_is_ignored():
    raw = [
        {"progress": "nan", "bid": 4100, "ask": 4100.2},
        {"progress": "inf", "bid": 4101, "ask": 4101.2},
        {"progress": "-inf", "bid": 4102, "ask": 4102.2},
        {"progress": "bad", "bid": 4103, "ask": 4103.2},
        {"progress": 0.25, "bid": 3990, "ask": 3990.2},
    ]
    normalized = ed.normalize_price_keyframes(raw)
    assert len(normalized) == 1
    assert normalized[0]["progress"] == 0.25
    assert normalized[0]["bid"] == 3990
    assert "created" in normalized[0]


def test_keyframe_interpolation_ignores_invalid_progress_points():
    keyframes = [
        {"progress": "nan", "bid": 4100, "ask": 4100.2},
        {"progress": 0, "bid": 3985.57, "ask": 3985.70},
        {"progress": 1, "bid": 3979.11, "ask": 3979.26},
    ]
    buy = make_item("BUY", "4036.41", keyframes)
    assert buy.current_amount_text(0) == "-305.04"
    assert buy.current_amount_text(1) == "-343.80"


def test_non_finite_display_progress_uses_start_price():
    item = make_item("BUY", "4036.41")
    assert item.current_amount_text(float("nan")) == "-305.04"
    assert item.current_amount_text(float("inf")) == "-305.04"


def test_legacy_keyframes_without_created_are_compatible():
    raw = [
        {"progress": 0.7, "bid": 3991, "ask": 3991.2},
        {"progress": 0.2, "bid": 3988, "ask": 3988.2},
    ]
    normalized = ed.normalize_price_keyframes(raw)
    assert [item["progress"] for item in normalized] == [0.2, 0.7]
    assert all("created" in item for item in normalized)
    buy = make_item("BUY", "4036.41", normalized)
    assert buy.current_amount_text(0.2) == "-290.46"
    assert buy.current_amount_text(0.7) == "-272.46"


def test_delete_recent_semantics_by_created_id():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.duration_sec = 100
        app.fps = 1
        app.current_frame_index = 70
        app.bid_price_start_var.set("3991")
        app.ask_price_start_var.set("3991.2")
        app.add_price_keyframe()
        app.current_frame_index = 20
        app.bid_price_start_var.set("3988")
        app.ask_price_start_var.set("3988.2")
        app.add_price_keyframe()
        assert [item["progress"] for item in app.price_keyframes] == [0.2, 0.7]
        app.delete_last_price_keyframe()
        assert len(app.price_keyframes) == 1
        assert app.price_keyframes[0]["progress"] == 0.7
    finally:
        app.destroy()


def test_price_keyframe_changes_do_not_overwrite_line_trade_specs():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        first = app._create_item("BUY", 0.5, use_form_order_price=False)
        app.symbol_var.set("BTCUSD")
        app.lot_var.set("0.05")
        app.contract_size_var.set("7")
        app.tick_size_var.set("1")
        app.tick_value_var.set("1")
        second = app._create_item("SELL", 0.6, use_form_order_price=False)

        app.select_item(first.item_id)
        app.symbol_var.set("XAUUSD")
        app.lot_var.set("1")
        app.contract_size_var.set("100")
        app.duration_sec = 100
        app.fps = 1
        app.current_frame_index = 50
        app.bid_price_start_var.set("3990")
        app.ask_price_start_var.set("3990.2")
        app.add_price_keyframe()

        assert first.symbol == "XAUUSD"
        assert first.lot == "1"
        assert first.contract_size == "100"
        assert second.symbol == "BTCUSD"
        assert second.lot == "0.05"
        assert second.contract_size == "7"
        assert second.price_keyframes == app.price_keyframes

        app.clear_price_keyframes()
        assert first.symbol == "XAUUSD"
        assert second.symbol == "BTCUSD"
        assert first.price_keyframes == []
        assert second.price_keyframes == []
    finally:
        app.destroy()


def test_sync_market_refreshes_selected_label():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = app._create_item("BUY", 0.5, use_form_order_price=False)
        app.select_item(item.item_id)
        before = app.selected_label.cget("text")
        app.bid_price_start_var.set("4100")
        app.sync_market_to_all()
        after = app.selected_label.cget("text")
        assert before != after
        assert "4100" not in after
        assert "品种、手数、合约量、Bid/Ask、显示时间和关键帧" in app.status_var.get()
    finally:
        app.destroy()


def test_sync_all_button_wording_is_not_price_only():
    source = (ROOT / "mt5_video_overlay_editor.py").read_text(encoding="utf-8")
    assert "同步当前参数到全部" in source
    assert "同步价格到全部" not in source


def test_export_font_cache_reuses_same_size():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        first = app._get_export_fonts(32)
        second = app._get_export_fonts(32)
        third = app._get_export_fonts(33)
        assert first is second
        assert first is not third
        assert set(app.export_font_cache.keys()) == {32, 33}
    finally:
        app.destroy()


def test_cancel_export_without_active_task_does_not_set_flag():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.export_cancel_requested = False
        app.is_exporting = False
        app.cancel_export()
        assert app.export_cancel_requested is False
        assert "没有正在导出的任务" in app.status_var.get()
    finally:
        app.destroy()


def test_close_during_export_requests_cancel_without_destroying_window():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.is_exporting = True
        app.export_cancel_requested = False
        app.on_close()
        assert app.export_cancel_requested is True
        assert app._close_after_current_task is True
        assert app.winfo_exists() == 1
        assert "取消导出" in app.status_var.get()
    finally:
        app.is_exporting = False
        app.destroy()


def test_close_during_quote_scan_requests_cancel_without_destroying_window():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.is_scanning_quotes = True
        app.scan_cancel_requested = False
        app.on_close()
        assert app.scan_cancel_requested is True
        assert app._close_after_current_task is True
        assert app.winfo_exists() == 1
        assert "取消扫描" in app.status_var.get()
    finally:
        app.is_scanning_quotes = False
        app.destroy()


def test_close_after_export_cancel_destroys_when_task_finishes():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = False
    try:
        app.is_exporting = True
        app.on_close()
        app.is_exporting = False
        assert app._close_after_task_if_requested() is True
        destroyed = True
    finally:
        if not destroyed:
            app.is_exporting = False
            app.destroy()


def test_close_after_quote_scan_cancel_destroys_when_task_finishes():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = False
    try:
        app.is_scanning_quotes = True
        app.on_close()
        app.is_scanning_quotes = False
        assert app._close_after_task_if_requested() is True
        destroyed = True
    finally:
        if not destroyed:
            app.is_scanning_quotes = False
            app.destroy()


def test_export_busy_guard_skips_dialogs():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.is_exporting = True
        app.export_video()
        assert "正在导出中" in app.status_var.get()
    finally:
        app.destroy()


def test_all_items_have_price_keyframes_requires_every_item():
    with_keyframes = make_item("BUY", "4036.41", [{"progress": 0.0, "bid": 3985.57, "ask": 3985.70}])
    without_keyframes = make_item("SELL", "4012.18")
    assert ed.all_items_have_price_keyframes([with_keyframes]) is True
    assert ed.all_items_have_price_keyframes([with_keyframes, without_keyframes]) is False
    assert ed.all_items_have_price_keyframes([]) is False


def test_fill_missing_item_keyframes_from_global_keeps_existing_custom_keyframes():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        global_keyframes = [{"progress": 0.0, "bid": 3985.57, "ask": 3985.70, "created": 1}]
        custom_keyframes = [{"progress": 0.5, "bid": 3990.00, "ask": 3990.20, "created": 9}]
        missing = make_item("BUY", "4036.41")
        custom = make_item("SELL", "4012.18", custom_keyframes)
        custom.item_id = 2
        app.price_keyframes = list(global_keyframes)
        app.items = [missing, custom]

        changed = app.fill_missing_item_keyframes_from_global()

        assert changed == 1
        assert missing.price_keyframes == global_keyframes
        assert custom.price_keyframes == custom_keyframes
    finally:
        app.destroy()


def test_fill_missing_item_keyframes_from_global_can_skip_ui_refresh():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("BUY", "4036.41")
        app.items = [item]
        app.price_keyframes = [{"progress": 0.0, "bid": 3985.57, "ask": 3985.70, "created": 1}]
        calls = {"selected": 0, "calc": 0, "list": 0}
        app.refresh_selected_label = lambda: calls.__setitem__("selected", calls["selected"] + 1)
        app.refresh_calc_check = lambda: calls.__setitem__("calc", calls["calc"] + 1)
        app.refresh_line_list = lambda: calls.__setitem__("list", calls["list"] + 1)

        assert app.fill_missing_item_keyframes_from_global(refresh=False) == 1

        assert item.price_keyframes == app.price_keyframes
        assert calls == {"selected": 0, "calc": 0, "list": 0}
    finally:
        app.destroy()


def test_fill_missing_item_keyframes_from_global_refreshes_by_default():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        item = make_item("BUY", "4036.41")
        app.items = [item]
        app.price_keyframes = [{"progress": 0.0, "bid": 3985.57, "ask": 3985.70, "created": 1}]
        calls = {"selected": 0, "calc": 0, "list": 0}
        app.refresh_selected_label = lambda: calls.__setitem__("selected", calls["selected"] + 1)
        app.refresh_calc_check = lambda: calls.__setitem__("calc", calls["calc"] + 1)
        app.refresh_line_list = lambda: calls.__setitem__("list", calls["list"] + 1)

        assert app.fill_missing_item_keyframes_from_global() == 1

        assert calls == {"selected": 1, "calc": 1, "list": 1}
    finally:
        app.destroy()


def test_export_rechecks_market_sync_even_when_all_lines_have_keyframes():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        item = make_item("BUY", "4036.41", [{"progress": 0.0, "bid": 3985.57, "ask": 3985.70}])
        app.items = [item]
        sync_market_values = []
        refresh_calls = {"count": 0}
        app.refresh_selected_label = lambda: refresh_calls.__setitem__("count", refresh_calls["count"] + 1)
        app.refresh_calc_check = lambda: refresh_calls.__setitem__("count", refresh_calls["count"] + 1)
        app.refresh_line_list = lambda: refresh_calls.__setitem__("count", refresh_calls["count"] + 1)
        written = {"count": 0}

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 3
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index >= 3:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                written["count"] += 1

            def release(self):
                pass

        def fake_draw(frame, progress=0.0, fallback_progress=None, absolute_sec=None, sync_axis=True, sync_market=True, frame_key=None):
            sync_market_values.append(sync_market)
            return frame

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_mux = ed.mux_original_audio
            original_info = ed.messagebox.showinfo
            original_draw = app._draw_overlay_on_frame
            original_encoder = ed.choose_export_video_encoder
            infos = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.mux_original_audio = lambda video_only, source, final, start_sec=0, duration_sec=None, **_kwargs: (True, "")
            ed.messagebox.showinfo = lambda title, message: infos.append((title, message))
            ed.choose_export_video_encoder = lambda: None
            app._draw_overlay_on_frame = fake_draw
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.mux_original_audio = original_mux
                ed.messagebox.showinfo = original_info
                ed.choose_export_video_encoder = original_encoder
                app._draw_overlay_on_frame = original_draw
            assert written["count"] == 3
            assert sync_market_values == [True, True, True]
            assert refresh_calls["count"] == 0
            assert infos and "已保存" in infos[0][1]
    finally:
        app.destroy()


def test_export_uses_global_keyframes_and_still_rechecks_market_sync():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app.price_keyframes = [{"progress": 0.0, "bid": 3985.57, "ask": 3985.70, "created": 1}]
        item = make_item("BUY", "4036.41")
        item.price_keyframes = []
        app.items = [item]
        sync_market_values = []
        refresh_calls = {"count": 0}
        app.refresh_selected_label = lambda: refresh_calls.__setitem__("count", refresh_calls["count"] + 1)
        app.refresh_calc_check = lambda: refresh_calls.__setitem__("count", refresh_calls["count"] + 1)
        app.refresh_line_list = lambda: refresh_calls.__setitem__("count", refresh_calls["count"] + 1)

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 2
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index >= 2:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                pass

            def release(self):
                pass

        def fake_draw(frame, progress=0.0, fallback_progress=None, absolute_sec=None, sync_axis=True, sync_market=True, frame_key=None):
            sync_market_values.append(sync_market)
            return frame

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_mux = ed.mux_original_audio
            original_info = ed.messagebox.showinfo
            original_draw = app._draw_overlay_on_frame
            original_encoder = ed.choose_export_video_encoder
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.mux_original_audio = lambda video_only, source, final, start_sec=0, duration_sec=None, **_kwargs: (True, "")
            ed.messagebox.showinfo = lambda *_args: None
            ed.choose_export_video_encoder = lambda: None
            app._draw_overlay_on_frame = fake_draw
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.mux_original_audio = original_mux
                ed.messagebox.showinfo = original_info
                ed.choose_export_video_encoder = original_encoder
                app._draw_overlay_on_frame = original_draw
            assert item.price_keyframes == app.price_keyframes
            assert sync_market_values == [True, True]
            assert refresh_calls["count"] == 0
    finally:
        app.destroy()


def test_line_active_time_controls_preview_and_export_visibility():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.current_frame_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        app.duration_sec = 10
        item = make_item("BUY", "4036.41")
        item.line_start_time = "2"
        item.line_end_time = "4"
        app.items = [item]
        assert item.active_at_time(1.99, app.duration_sec) is False
        assert item.active_at_time(2.0, app.duration_sec) is True
        assert item.active_at_time(4.0, app.duration_sec) is True
        assert item.active_at_time(4.01, app.duration_sec) is False

        labels = []
        app._draw_dashed_line_cv = lambda *_args, **_kwargs: None
        app._draw_labels_cv = lambda _frame, raw_labels, *_args, **_kwargs: labels.extend(raw_labels)
        app._draw_overlay_on_frame(np.zeros((100, 100, 3), dtype=np.uint8), progress=0.1, absolute_sec=1.0, sync_axis=False, sync_market=False)
        assert labels == []
        app._draw_overlay_on_frame(np.zeros((100, 100, 3), dtype=np.uint8), progress=0.3, absolute_sec=3.0, sync_axis=False, sync_market=False)
        assert labels and labels[0][0] is item
    finally:
        app.destroy()


def test_each_line_keeps_its_own_time_window():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        first = make_item("BUY", "4036.41")
        second = make_item("SELL", "4012.18")
        first.item_id = 1
        second.item_id = 2
        first.line_start_time = "1"
        first.line_end_time = "2"
        second.line_start_time = "3"
        second.line_end_time = "4"
        app.items = [first, second]
        app.duration_sec = 10
        assert first.active_at_time(1.5, app.duration_sec) is True
        assert first.active_at_time(3.5, app.duration_sec) is False
        assert second.active_at_time(1.5, app.duration_sec) is False
        assert second.active_at_time(3.5, app.duration_sec) is True
        app.select_item(first.item_id)
        app.line_start_time_var.set("5")
        app.line_end_time_var.set("6")
        app.apply_form()
        assert first.line_start_time == "5"
        assert first.line_end_time == "6"
        assert second.line_start_time == "3"
        assert second.line_end_time == "4"
    finally:
        app.destroy()


def test_cancel_export_remains_active_during_audio_mux():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        mux_seen = {"active": False, "cancelled": False}

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 1
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                pass

            def release(self):
                pass

        def fake_mux(video_only, _source, final, **kwargs):
            mux_seen["active"] = app.is_exporting
            app.cancel_export()
            mux_seen["cancelled"] = kwargs["should_cancel"]()
            Path(final).write_bytes(Path(video_only).read_bytes())
            return False, "音频合并已取消，已导出无声视频。"

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"video")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_mux = ed.mux_original_audio
            original_info = ed.messagebox.showinfo
            infos = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.mux_original_audio = fake_mux
            ed.messagebox.showinfo = lambda title, message: infos.append((title, message))
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.mux_original_audio = original_mux
                ed.messagebox.showinfo = original_info

        assert mux_seen == {"active": True, "cancelled": True}
        assert app.is_exporting is False
        assert app.export_cancel_requested is False
        assert infos and infos[0][0] == "导出已取消"
    finally:
        app.destroy()


def test_export_recovers_when_audio_mux_raises_unexpected_error():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 1
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                pass

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            final_path = Path(tmp) / "out.mp4"
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"video")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_mux = ed.mux_original_audio
            original_info = ed.messagebox.showinfo
            original_encoder = ed.choose_export_video_encoder
            infos = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(final_path)
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.mux_original_audio = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("ffmpeg died"))
            ed.messagebox.showinfo = lambda title, message: infos.append((title, message))
            ed.choose_export_video_encoder = lambda: None
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.mux_original_audio = original_mux
                ed.messagebox.showinfo = original_info
                ed.choose_export_video_encoder = original_encoder

            assert final_path.read_bytes() == b"video"
            assert infos and infos[0][0] == "导出完成"
            assert "音频合并失败" in infos[0][1]
            assert app.is_exporting is False
            assert app.export_cancel_requested is False
    finally:
        app.destroy()


def test_export_audio_move_failure_honors_pending_close_after_error():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = []
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app._close_after_current_task = True

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 1
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                pass

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"video")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_mux = ed.mux_original_audio
            original_error = ed.messagebox.showerror
            original_destroy = app.destroy
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.mux_original_audio = lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("move failed"))
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            app.destroy = lambda: destroyed.append(True)
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.mux_original_audio = original_mux
                ed.messagebox.showerror = original_error
                app.destroy = original_destroy

            assert errors and errors[0][0] == "移动文件失败"
            assert app.is_exporting is False
            assert app.export_cancel_requested is False
            assert Path(temp_path).exists()
            assert destroyed == [True]
    finally:
        app.destroy()


def test_export_overlay_exception_restores_state_and_removes_temp_file():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 1
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                raise AssertionError("writer should not receive failed frame")

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"partial")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            original_draw = app._draw_overlay_on_frame
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            app._draw_overlay_on_frame = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("overlay failed"))
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
                app._draw_overlay_on_frame = original_draw

            assert errors and "导出过程中出错" in errors[0][1]
            assert app.is_exporting is False
            assert app.export_cancel_requested is False
            assert not Path(temp_path).exists()
    finally:
        app.destroy()


def test_export_overlay_exception_honors_pending_close_after_cleanup():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = []
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app._close_after_current_task = True

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 1
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index:
                    return False, None
                self.index += 1
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                raise AssertionError("writer should not receive failed frame")

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"partial")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            original_draw = app._draw_overlay_on_frame
            original_destroy = app.destroy
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            app._draw_overlay_on_frame = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("overlay failed"))
            app.destroy = lambda: destroyed.append(True)
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
                app._draw_overlay_on_frame = original_draw
                app.destroy = original_destroy

            assert errors and "导出过程中出错" in errors[0][1]
            assert app.is_exporting is False
            assert app.export_cancel_requested is False
            assert not Path(temp_path).exists()
            assert destroyed == [True]
    finally:
        app.destroy()


def test_export_temp_creation_failure_restores_state():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"

        class FakeCap:
            def isOpened(self):
                return True

            def release(self):
                pass

        original_dialog = ed.filedialog.asksaveasfilename
        original_capture = ed.cv2.VideoCapture
        original_temp = ed.export_temp_path
        original_error = ed.messagebox.showerror
        errors = []
        ed.filedialog.asksaveasfilename = lambda **_kwargs: "out.mp4"
        ed.cv2.VideoCapture = lambda _path: FakeCap()
        ed.export_temp_path = lambda _path: (_ for _ in ()).throw(FileNotFoundError("保存目录不存在：x"))
        ed.messagebox.showerror = lambda title, message: errors.append((title, message))
        try:
            app.export_video()
        finally:
            ed.filedialog.asksaveasfilename = original_dialog
            ed.cv2.VideoCapture = original_capture
            ed.export_temp_path = original_temp
            ed.messagebox.showerror = original_error
        assert app.is_exporting is False
        assert app.export_cancel_requested is False
        assert errors and "临时导出文件" in errors[0][1]
    finally:
        app.destroy()


def test_export_temp_creation_failure_honors_pending_close():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = []
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app._close_after_current_task = True

        class FakeCap:
            def isOpened(self):
                return True

            def release(self):
                pass

        original_dialog = ed.filedialog.asksaveasfilename
        original_capture = ed.cv2.VideoCapture
        original_temp = ed.export_temp_path
        original_error = ed.messagebox.showerror
        original_destroy = app.destroy
        errors = []
        ed.filedialog.asksaveasfilename = lambda **_kwargs: "out.mp4"
        ed.cv2.VideoCapture = lambda _path: FakeCap()
        ed.export_temp_path = lambda _path: (_ for _ in ()).throw(FileNotFoundError("保存目录不存在：x"))
        ed.messagebox.showerror = lambda title, message: errors.append((title, message))
        app.destroy = lambda: destroyed.append(True)
        try:
            app.export_video()
        finally:
            ed.filedialog.asksaveasfilename = original_dialog
            ed.cv2.VideoCapture = original_capture
            ed.export_temp_path = original_temp
            ed.messagebox.showerror = original_error
            app.destroy = original_destroy
        assert errors and "临时导出文件" in errors[0][1]
        assert app.is_exporting is False
        assert app.export_cancel_requested is False
        assert destroyed == [True]
    finally:
        app.destroy()


def test_export_zero_frames_reports_failure_instead_of_complete():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1

        class FakeCap:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                return False, None

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                raise AssertionError("writer should not receive frames")

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            original_info = ed.messagebox.showinfo
            original_encoder = ed.choose_export_video_encoder
            errors = []
            infos = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            ed.messagebox.showinfo = lambda title, message: infos.append((title, message))
            ed.choose_export_video_encoder = lambda: None
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
                ed.messagebox.showinfo = original_info
                ed.choose_export_video_encoder = original_encoder
            assert errors and "没有读取到有效视频帧" in errors[0][1]
            assert not infos
            assert "导出失败" in app.status_var.get()
            assert not Path(temp_path).exists()
    finally:
        app.destroy()


def test_export_zero_frames_honors_pending_close_after_error_message():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = []
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app._close_after_current_task = True

        class FakeCap:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                return False, None

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def write(self, _frame):
                raise AssertionError("writer should not receive frames")

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            original_destroy = app.destroy
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            app.destroy = lambda: destroyed.append(True)
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
                app.destroy = original_destroy
            assert errors and "没有读取到有效视频帧" in errors[0][1]
            assert app.is_exporting is False
            assert not Path(temp_path).exists()
            assert destroyed == [True]
    finally:
        app.destroy()


def test_export_rejects_invalid_video_dimensions_before_writer():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        writer_called = {"value": False}

        class BadSizeCap:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return float("nan")
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 0
                return 0

            def set(self, *_args):
                pass

            def read(self):
                return False, None

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: BadSizeCap()
            ed.cv2.VideoWriter = lambda *_args: writer_called.__setitem__("value", True)
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
            assert errors and "没有读取到有效视频帧" in errors[0][1]
            assert writer_called["value"] is False
            assert app.is_exporting is False
            assert not Path(temp_path).exists()
    finally:
        app.destroy()


def test_export_invalid_video_dimensions_honors_pending_close_after_cleanup():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = []
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app._close_after_current_task = True
        writer_called = {"value": False}

        class BadSizeCap:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return float("nan")
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 0
                return 0

            def set(self, *_args):
                pass

            def read(self):
                return False, None

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            original_destroy = app.destroy
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: BadSizeCap()
            ed.cv2.VideoWriter = lambda *_args: writer_called.__setitem__("value", True)
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            app.destroy = lambda: destroyed.append(True)
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
                app.destroy = original_destroy
            assert errors and "没有读取到有效视频帧" in errors[0][1]
            assert writer_called["value"] is False
            assert app.is_exporting is False
            assert not Path(temp_path).exists()
            assert destroyed == [True]
    finally:
        app.destroy()


def test_export_invalid_time_range_honors_pending_close_after_cleanup():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = []
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app.export_start_var.set("1")
        app.export_end_var.set("1")
        app._close_after_current_task = True
        writer_called = {"value": False}

        class FakeCap:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            original_destroy = app.destroy
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: writer_called.__setitem__("value", True)
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            app.destroy = lambda: destroyed.append(True)
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
                app.destroy = original_destroy
            assert errors and "结束时间必须大于开始时间" in errors[0][1]
            assert writer_called["value"] is False
            assert app.is_exporting is False
            assert not Path(temp_path).exists()
            assert destroyed == [True]
    finally:
        app.destroy()


def test_export_uses_first_frame_size_even_if_metadata_differs():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app.items = [make_item("BUY", "4036.41")]
        writer_sizes = []

        class MismatchCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 2
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 200
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                if self.index == 0:
                    self.index += 1
                    return True, np.zeros((60, 100, 3), dtype=np.uint8)
                if self.index == 1:
                    self.index += 1
                    return True, np.zeros((90, 120, 3), dtype=np.uint8)
                return False, None

            def release(self):
                pass

        class FakeWriter:
            def __init__(self, _path, _fourcc, _fps, size):
                writer_sizes.append(tuple(size))

            def isOpened(self):
                return True

            def write(self, frame):
                assert frame.shape[:2] == (60, 100)

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_mux = ed.mux_original_audio
            original_info = ed.messagebox.showinfo
            original_choose = ed.choose_export_video_encoder
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: MismatchCap()
            ed.cv2.VideoWriter = lambda path, fourcc, fps, size: FakeWriter(path, fourcc, fps, size)
            ed.export_temp_path = lambda _path: temp_path
            ed.mux_original_audio = lambda video_only, source, final, start_sec=0, duration_sec=None, **_kwargs: (True, "")
            ed.messagebox.showinfo = lambda *_args, **_kwargs: None
            ed.choose_export_video_encoder = lambda: None
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.mux_original_audio = original_mux
                ed.messagebox.showinfo = original_info
                ed.choose_export_video_encoder = original_choose
            assert writer_sizes == [(100, 60)]
    finally:
        app.destroy()


def test_export_falls_back_to_mp4v_when_ffmpeg_write_fails():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app.items = [make_item("BUY", "4036.41")]
        write_shapes = []

        class FakeCap:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 2
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 60
                return 0

            def set(self, *_args):
                self.index = 0

            def read(self):
                if self.index >= 2:
                    return False, None
                self.index += 1
                return True, np.zeros((60, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class FailingFFWriter:
            def __init__(self, *_args, **_kwargs):
                self.released = False

            def isOpened(self):
                return True

            def write(self, _frame):
                raise RuntimeError("向 FFmpeg 写入视频帧失败。")

            def release(self):
                self.released = True

        class FakeWriter:
            def __init__(self, _path, _fourcc, _fps, size):
                assert tuple(size) == (100, 60)

            def isOpened(self):
                return True

            def write(self, frame):
                write_shapes.append(frame.shape[:2])

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_mux = ed.mux_original_audio
            original_info = ed.messagebox.showinfo
            original_choose = ed.choose_export_video_encoder
            original_ff_writer = ed.FFMpegVideoWriter
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda path, fourcc, fps, size: FakeWriter(path, fourcc, fps, size)
            ed.export_temp_path = lambda _path: temp_path
            ed.mux_original_audio = lambda video_only, source, final, start_sec=0, duration_sec=None, **_kwargs: (True, "")
            ed.messagebox.showinfo = lambda *_args, **_kwargs: None
            ed.choose_export_video_encoder = lambda: "h264_nvenc"
            ed.FFMpegVideoWriter = FailingFFWriter
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.mux_original_audio = original_mux
                ed.messagebox.showinfo = original_info
                ed.choose_export_video_encoder = original_choose
                ed.FFMpegVideoWriter = original_ff_writer
            assert write_shapes == [(60, 100), (60, 100)]
            assert app.export_video_encoder == "mp4v"
    finally:
        app.destroy()


def test_export_writer_open_failure_honors_pending_close_after_cleanup():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    destroyed = []
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1
        app._close_after_current_task = True

        class FakeCap:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                return True, np.zeros((100, 100, 3), dtype=np.uint8)

            def release(self):
                pass

        class ClosedWriter:
            def isOpened(self):
                return False

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_error = ed.messagebox.showerror
            original_destroy = app.destroy
            original_encoder = ed.choose_export_video_encoder
            errors = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: ClosedWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showerror = lambda title, message: errors.append((title, message))
            app.destroy = lambda: destroyed.append(True)
            ed.choose_export_video_encoder = lambda: None
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showerror = original_error
                app.destroy = original_destroy
                ed.choose_export_video_encoder = original_encoder
            assert errors and "无法创建导出视频" in errors[0][1]
            assert app.is_exporting is False
            assert not Path(temp_path).exists()
            assert destroyed == [True]
    finally:
        app.destroy()


def test_cancelled_export_with_zero_frames_does_not_claim_saved_file():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.capture = object()
        app.video_path = "dummy.mp4"
        app.duration_sec = 1

        class FakeCap:
            def isOpened(self):
                return True

            def get(self, prop):
                if prop == ed.cv2.CAP_PROP_FPS:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_COUNT:
                    return 30
                if prop == ed.cv2.CAP_PROP_FRAME_WIDTH:
                    return 100
                if prop == ed.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 100
                return 0

            def set(self, *_args):
                pass

            def read(self):
                app.export_cancel_requested = True
                return False, None

            def release(self):
                pass

        class FakeWriter:
            def isOpened(self):
                return True

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            temp_path = str(Path(tmp) / "temp.mp4")
            Path(temp_path).write_bytes(b"")
            original_dialog = ed.filedialog.asksaveasfilename
            original_capture = ed.cv2.VideoCapture
            original_writer = ed.cv2.VideoWriter
            original_temp = ed.export_temp_path
            original_info = ed.messagebox.showinfo
            infos = []
            ed.filedialog.asksaveasfilename = lambda **_kwargs: str(Path(tmp) / "out.mp4")
            ed.cv2.VideoCapture = lambda _path: FakeCap()
            ed.cv2.VideoWriter = lambda *_args: FakeWriter()
            ed.export_temp_path = lambda _path: temp_path
            ed.messagebox.showinfo = lambda title, message: infos.append((title, message))
            try:
                app.export_video()
            finally:
                ed.filedialog.asksaveasfilename = original_dialog
                ed.cv2.VideoCapture = original_capture
                ed.cv2.VideoWriter = original_writer
                ed.export_temp_path = original_temp
                ed.messagebox.showinfo = original_info
            assert "没有生成有效视频" in app.status_var.get()
            assert "已保存前 0 帧" not in app.status_var.get()
            assert infos and "没有生成有效视频" in infos[0][1]
            assert not Path(temp_path).exists()
    finally:
        app.destroy()


def test_cancel_export_sets_flag_and_status():
    app = ed.VideoOverlayEditor()
    app.withdraw()
    try:
        app.export_cancel_requested = False
        app.is_exporting = True
        app.cancel_export()
        assert app.export_cancel_requested is True
        assert "取消导出" in app.status_var.get()
    finally:
        app.destroy()


def test_ffplay_executable_prefers_bundled_runtime_binary():
    original_meipass = getattr(ed.sys, "_MEIPASS", None)
    had_meipass = hasattr(ed.sys, "_MEIPASS")
    original_which = ed.shutil.which
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / ("ffplay.exe" if ed.os.name == "nt" else "ffplay")
        binary.write_bytes(b"fake")
        ed.sys._MEIPASS = tmp
        ed.shutil.which = lambda _name: None
        try:
            assert ed.ffplay_executable() == str(binary)
        finally:
            ed.shutil.which = original_which
            if had_meipass:
                ed.sys._MEIPASS = original_meipass
            else:
                delattr(ed.sys, "_MEIPASS")


def test_ffmpeg_executable_prefers_bundled_runtime_binary():
    original_meipass = getattr(ed.sys, "_MEIPASS", None)
    had_meipass = hasattr(ed.sys, "_MEIPASS")
    original_which = ed.shutil.which
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / ("ffmpeg.exe" if ed.os.name == "nt" else "ffmpeg")
        binary.write_bytes(b"fake")
        ed.sys._MEIPASS = tmp
        ed.shutil.which = lambda _name: None
        try:
            assert ed.ffmpeg_executable() == str(binary)
        finally:
            ed.shutil.which = original_which
            if had_meipass:
                ed.sys._MEIPASS = original_meipass
            else:
                delattr(ed.sys, "_MEIPASS")


def run_all():
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"ok {name}")


if __name__ == "__main__":
    run_all()
