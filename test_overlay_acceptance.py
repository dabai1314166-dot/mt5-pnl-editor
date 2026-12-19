import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import mt5_video_overlay_editor as ed
from tag_reader import marker_center
from audit import ExportAudit


def order(index, side):
    return ed.OverlayItem(index,side,"1","0","0","USD",.5,order_price_text="4100.00",
        price_keyframes=[{"progress":p,"bid":4099.90,"ask":4100.10} for p in [0,1]])


@pytest.mark.parametrize("sides", [("SELL","BUY"), ("BUY","SELL")])
def test_mixed_order_quote_is_independent_of_insertion_order(sides):
    items = [order(i,s) for i,s in enumerate(sides)]
    app = SimpleNamespace(items=items,_export_frame_index=0,_export_live_price_trajectory=[4099.9])
    ed.VideoOverlayEditor._apply_export_live_price_trajectory(app)
    assert [item.calculated_profit(0) for item in items] == pytest.approx([-10,-10])
    assert all(item.bid_price_start == "" for item in items)


@pytest.mark.parametrize("pending", [False, True])
def test_order_tag_vertical_edges(pending):
    app = SimpleNamespace(show_order_price_tag=lambda:True, _tag_vertical_bounds=(244,2088),
                          item_side_color=lambda _:"#236ec7")
    app._order_price_tag_pil_font=lambda size: ed.VideoOverlayEditor._order_price_tag_pil_font(app,size)
    frame=np.zeros((2400,1080,3),np.uint8)
    ed.VideoOverlayEditor._draw_order_price_tags_cv(app,frame,[order(i,"BUY") for i in range(3)],
        [247,800,2085],axis_left=893,pending_flags=[pending]*3)
    assert len(app._last_order_price_tag_boxes)==1
    assert not frame[:244].any() and not frame[2089:].any()


def test_marker_with_or_without_clock():
    assert marker_center((834,590,217,42,6000),2400) == 611
    assert marker_center((834,590,217,84,12000),2400) == 611


def test_audit_flags_overflow_and_total():
    a=ExportAudit((1080,2400),15,300)
    item=order(1,"BUY")
    a.check(5,244,2088,[item],[300],[(900,220,1050,265,0)],[item],0,10,"双报价")
    assert a.counts=={"价格框越界":1,"合计不符":1}
