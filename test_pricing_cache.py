import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import models
import pricing


def make_item(rows, kind="MARKET", side="BUY"):
    return models.OverlayItem(
        1, side, "1", "10", "20", "USD", 0.5, contract_size="1",
        order_price_text="100", price_keyframes=rows, order_kind=kind,
    )


def test_cached_interpolation_keeps_duplicate_and_sparse_quote_rules():
    rows = [
        {"progress": 1, "bid": 110, "ask": 112},
        {"progress": 0.5, "bid": 102},
        {"progress": "nan", "bid": 300},
        {"progress": 0, "bid": 100, "ask": 102},
        {"progress": 0.5, "bid": 106},
    ]
    item = make_item(rows)
    for p, expected in [(-1, 100), (0.5, 102), (0.75, 108), (2, 110), (float("nan"), 100)]:
        assert item.keyframe_price(p) == models.interpolate_keyframes(rows, p, "BUY") == expected
    assert item.keyframe_price(0.5, "SELL") == 107
    assert item.price_keyframes[0]["progress"] == 1


def test_shared_middle_row_edits_invalidate_interpolation_profit_and_first_hit():
    rows = [
        {"progress": 0, "bid": 98, "ask": 102},
        {"progress": 0.5, "bid": 99, "ask": 98},
        {"progress": 1, "bid": 102, "ask": 102},
    ]
    item = make_item(list(rows), "BUY_LIMIT")
    assert item.pending_trigger_progress() == 0.25
    assert item.calculated_profit(0.5) == -1
    assert models.order_price_activation_progress(item) > 0.5
    rows[1]["bid"] = 102
    assert item.calculated_profit(0.5) == 2
    assert models.order_price_activation_progress(item) == 0.25
    rows[1]["progress"] = 0.75
    assert item.pending_trigger_progress() == 0.375
    rows[1]["ask"] = 101
    assert item.pending_trigger_progress() is None
    assert item.calculated_profit(0.5) is None
    assert item.label(0.5) == "BUY LIMIT 1"
    item.price_keyframes[1] = {"progress": 0.5, "bid": 95, "ask": 100}
    assert item.calculated_profit(0.5) == -5
    item.price_keyframes = [rows[0], rows[1], rows[2]]
    assert item.is_pending_at_progress(0.5)
    item.price_keyframes.clear()
    assert item.keyframe_price(0.5) is None
    item.price_keyframes.append({"progress": 0, "bid": 97, "ask": 99})
    assert item.calculated_profit(0.5) == -3


def test_normalize_once_and_cache_crossings_including_misses():
    item = make_item([{"progress": 0, "bid": 99}, {"progress": 1, "bid": 101}], "SELL_LIMIT", "SELL")
    with patch.object(pricing, "normalize_price_keyframes", wraps=pricing.normalize_price_keyframes) as norm, \
            patch.object(pricing, "_first_crossing", wraps=pricing._first_crossing) as scan:
        for p in (0.25, 0.75, 0.5):
            assert item.pending_trigger_progress() == 0.5
            assert item.is_pending_at_progress(p) == (p < 0.5)
            assert models.pending_order_trigger_price(item, p) == item.keyframe_price(p, "BUY")
        item.order_price_text = "102"
        assert item.pending_trigger_progress() is None
        assert item.is_pending_at_progress(1)
        assert (norm.call_count, scan.call_count) == (1, 2)
        item.price_keyframes[1]["bid"] = 102
        assert item.pending_trigger_progress() == 1
        assert (norm.call_count, scan.call_count) == (2, 3)


def test_same_frame_profit_reused_and_excluded_from_layout():
    item = make_item([{"progress": 0, "bid": 101, "ask": 99}], "BUY_LIMIT")
    layout = asdict(item)
    with patch.object(item, "value_per_price_move", wraps=item.value_per_price_move) as calculate:
        assert item.can_calculate_profit(0)
        assert item.current_amount_value(0) == 1
        assert item.label(0) == "BUY 1, +1.00 USD"
        assert item.current_amount_text(0) == "+1.00"
        assert item.amount_color(0) == models.DEFAULT_BUY_COLOR
        assert item.profit_breakdown(0)["profit"] == 1
        assert calculate.call_count == 1
        assert asdict(item) == layout
        item.lot = "2"
        assert item.calculated_profit(0) == 2
        assert calculate.call_count == 2


def test_live_priority_forced_fill_and_quote_fallback_change_on_same_frame():
    item = make_item([{"progress": 0, "bid": 98, "ask": 102}], "BUY_LIMIT")
    item._live_current_price = 101
    assert item.calculated_profit(0.5) is None
    item._forced_pending_trigger_progress = 0.5
    assert item.calculated_profit(0.5) == 1
    item._prefer_price_keyframes = True
    assert item.calculated_profit(0.5) == -2
    item._live_current_price_authoritative = True
    assert item.calculated_profit(0.5) == 1
    item._live_current_price = 103
    assert item.calculated_profit(0.5) == 3
    del item._forced_pending_trigger_progress
    item.price_keyframes[0]["ask"] = 100
    assert item.calculated_profit(0.5) == 3
    item.price_keyframes[0]["ask"] = 101
    assert item.calculated_profit(0.5) is None
    del item.price_keyframes[0]["ask"]
    item._live_ask = 99
    assert item.calculated_profit(0.5) == 3
    item._live_ask = 101
    assert item.calculated_profit(0.5) is None
    assert item.current_amount_value(0.5) == 15
    assert item.current_amount_text(0.5) == "待计算"


def test_repricing_changes_specs_side_internal_order_price_and_fallbacks():
    item = make_item([])
    item.current_price_start = "102"
    assert item.calculated_profit(0.5) == 2
    item.current_price_end = "104"
    assert item.calculated_profit(0.5) == 3
    item.contract_size = "2"
    assert item.calculated_profit(0.5) == 6
    item.side = "SELL"
    item.ask_price_start = "99"
    assert item.calculated_profit(0.5) == 2
    item.calc_mode = "跳动点值"
    item.tick_size = "0.25"
    item.tick_value = "3"
    assert item.calculated_profit(0.5) == 12
    item._locked_order_price = "100"
    item._locked_order_price_internal = 100.125
    assert item.calculated_profit(0.5) == 13.5
    item.tick_value = "0"
    assert item.calculated_profit(0.5) is None
