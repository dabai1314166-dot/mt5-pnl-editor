import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import *
from settings import *


def all_items_have_price_keyframes(items):
    items = list(items or [])
    return bool(items) and all(bool(normalize_price_keyframes(getattr(item, "price_keyframes", []))) for item in items)


def label_progress(item, video_progress, fallback_progress=None):
    if hasattr(item, "amount_progress_for_export"):
        return item.amount_progress_for_export(video_progress, fallback_progress)
    if getattr(item, "price_keyframes", None):
        return video_progress
    if fallback_progress is None:
        return video_progress
    return fallback_progress


def label_top_for_line(y, chart_top, chart_bottom, label_height, margin=4, line_gap=0):
    top_candidate = y - label_height - line_gap
    min_top = chart_top + margin
    max_top = chart_bottom - label_height - margin
    if max_top < min_top:
        return max(0, min_top)
    return max(min_top, min(max_top, top_candidate))


def arrange_label_tops(line_ys, chart_top, chart_bottom, label_height, margin=4, min_gap=2):
    if not line_ys:
        return []
    min_top = chart_top + margin
    max_top = chart_bottom - label_height - margin
    if max_top < min_top:
        return [min_top for _ in line_ys]
    indexed = sorted(enumerate(line_ys), key=lambda pair: label_top_for_line(pair[1], chart_top, chart_bottom, label_height, margin))
    tops = [0] * len(line_ys)
    step = label_height + min_gap
    capacity = max_top - min_top
    if len(indexed) > 1 and step * (len(indexed) - 1) > capacity:
        step = capacity / (len(indexed) - 1) if capacity > 0 else 0
        for offset, (index, _y) in enumerate(indexed):
            tops[index] = min_top + step * offset
        return tops
    next_top = min_top
    for index, y in indexed:
        desired = label_top_for_line(y, chart_top, chart_bottom, label_height, margin)
        top = min(max_top, max(desired, next_top))
        tops[index] = top
        next_top = top + step
    overflow = tops[indexed[-1][0]] - max_top
    if overflow > 0:
        for index, _y in indexed:
            tops[index] = max(min_top, tops[index] - overflow)
    return tops


def mt5_label_tops(line_ys, chart_top, chart_bottom, label_height, margin=4, line_gap=0):
    if MT5_LABELS_ALLOW_OVERLAP:
        return [
            label_top_for_line(y, chart_top, chart_bottom, label_height, margin, line_gap)
            for y in line_ys
        ]
    return arrange_label_tops(line_ys, chart_top, chart_bottom, label_height, margin, PREVIEW_LABEL_MIN_GAP)


def label_x_inside_chart(chart_left, chart_right, left_margin=LABEL_LEFT_MARGIN, min_screen_margin=LABEL_MIN_SCREEN_MARGIN):
    label_x = max(min_screen_margin, chart_left + left_margin)
    max_x = max(min_screen_margin, chart_right - left_margin)
    return int(round(min(label_x, max_x)))


def label_side_text(side, lot):
    return f"{safe_side(side)} {lot},"


def pending_label_text(item):
    return pending_order_label_text(item)


def label_side_advance_text(side, lot):
    return f"SELL {lot}, "


def order_price_tag_text(item):
    raw = str(getattr(item, "order_price_text", "") or "").strip().replace(",", "")
    price = item.order_price() if hasattr(item, "order_price") else parse_float(raw)
    if price is None:
        return ""
    if raw:
        if "." not in raw:
            return f"{price:.0f}"
        # Do not force BTCUSD order-price tags to integer text.  The order
        # line may be opened at 65764.15 / 65764.00 and the right-side MT5
        # tag must preserve that tail exactly as entered/recognized.  If the
        # user supplied an integer (e.g. native BTC screenshots such as 60058)
        # it still stays integer via the branch above.
        raw_tail = raw.split(".", 1)[1]
        decimals = max(0, min(2, len(raw_tail)))
        return f"{price:.{decimals}f}"
    symbol = canonical_symbol(getattr(item, "symbol", ""))
    return display_price_text(price)


def pil_text_advance(draw, text, font):
    try:
        return float(draw.textlength(text, font=font))
    except Exception:
        bbox = draw.textbbox((0, 0), text, font=font)
        return float(bbox[2] - bbox[0])


def pil_tracked_text_advance(draw, text, font, tracking=0.0):
    text = str(text or "")
    if not text:
        return 0.0
    tracking = float(parse_float(tracking, 0.0) or 0.0)
    return sum(pil_text_advance(draw, char, font) for char in text) + tracking * max(0, len(text) - 1)


def draw_pil_tracked_text(draw, xy, text, font, fill, tracking=0.0):
    x, y = xy
    tracking = float(parse_float(tracking, 0.0) or 0.0)
    for index, char in enumerate(str(text or "")):
        draw.text((x, y), char, font=font, fill=fill)
        x += pil_text_advance(draw, char, font)
        if index + 1 < len(text):
            x += tracking


def overlay_line_right_x(chart_left, chart_right):
    width = max(1, int(round(chart_right - chart_left)))
    inset = int(round(width * OVERLAY_LINE_RIGHT_INSET_RATIO))
    inset = max(OVERLAY_LINE_RIGHT_INSET_MIN, min(OVERLAY_LINE_RIGHT_INSET_MAX, inset))
    return max(int(round(chart_left)), int(round(chart_right)) - inset)


def overlay_line_draw_bounds_x(chart_left, chart_right):
    raw_left = int(round(chart_left))
    raw_right = overlay_line_right_x(chart_left, chart_right)
    inset = max(0, int(round(OVERLAY_LINE_EDGE_INSET_PX)))
    if inset <= 0:
        return raw_left, raw_right
    line_left = raw_left + inset
    line_right = raw_right - inset
    if line_right < line_left:
        mid = int(round((raw_left + raw_right) / 2))
        return mid, mid
    return line_left, line_right


def horizontal_dash_segments(x1, x2, dash_len, gap_len):
    x1 = int(round(x1))
    x2 = int(round(x2))
    if x2 < x1:
        x1, x2 = x2, x1
    if x2 <= x1:
        return []
    dash_len = max(1, int(round(dash_len)))
    gap_len = max(0, int(round(gap_len)))
    period = dash_len + gap_len
    anchor = int(round(OVERLAY_DASH_PHASE_ANCHOR_PX))
    # Anchor the dash phase to the frame instead of the changing line bounds.
    # Otherwise a one-pixel chart-boundary adjustment shifts every dash and
    # exposes a different background underneath, which reads as color flicker.
    start = anchor + ((x1 - anchor) // period) * period
    if start + dash_len <= x1:
        start += period
    segments = []
    while start <= x2:
        seg_start = max(x1, start)
        seg_end = min(x2, start + dash_len)
        if seg_end >= seg_start:
            segments.append((seg_start, seg_end))
        start += period
    # MT5 keeps a visible final rectangle against the chart's right border.
    # Only this terminal dash follows the boundary; all preceding dashes stay
    # phase-locked to the frame.
    if not segments or segments[-1][1] < x2:
        tail_start = max(x1, x2 - dash_len)
        if segments and tail_start <= segments[-1][1] + 1:
            segments[-1] = (segments[-1][0], x2)
        else:
            segments.append((tail_start, x2))
    return segments


def _hex_rgb(value):
    text = str(value or "").strip().lstrip("#")
    if len(text) != 6:
        return (255, 255, 255)
    try:
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    except Exception:
        return (255, 255, 255)


def _hex_bgr(value):
    r, g, b = _hex_rgb(value)
    return (b, g, r)


def tp_sl_color(kind):
    text = str(kind or "").strip().upper()
    if text in {"SL", "STOP", "STOP_LOSS", "止损"}:
        return STOP_LOSS_COLOR
    return TAKE_PROFIT_COLOR


def draw_trade_exit_line_cv(
    frame,
    chart_left,
    chart_right,
    axis_left,
    y,
    kind,
    price_text,
    label_text,
    chart_top=None,
    chart_bottom=None,
):
    """Draw MT5 edit-mode TP/SL line, label, hollow handle and right price tag.

    Native geometry measured from a reference frame:
    - 3px continuous horizontal line.
    - Text is above the line, left aligned at ~13px.
    - Hollow drag handle sits on the fixed chart-middle guide.  MT5 draws it
      over long label text instead of shifting it to the right.
    - Right-side price tag reuses the order-price black fill + colored outline.
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    y = parse_float(y)
    if y is None or not np.isfinite(y):
        return None
    color_hex = tp_sl_color(kind)
    color_rgb = _hex_rgb(color_hex)
    color_bgr = _hex_bgr(color_hex)
    chart_left = int(round(parse_float(chart_left, 0) or 0))
    chart_right = int(round(parse_float(chart_right, w - 1) or (w - 1)))
    axis_left = int(round(parse_float(axis_left, chart_right + 1) or (chart_right + 1)))
    # The price-axis separator is a hard clipping boundary.  TP/SL is called
    # from a second overlay pass, so never trust its incoming chart_right to
    # already be left of the white frame.
    chart_right = min(chart_right, axis_left - 1)
    chart_right = max(chart_left, chart_right)
    line_y = int(round(y))
    line_left, line_right = overlay_line_draw_bounds_x(chart_left, chart_right)

    # TP/SL lines in native MT5 edit mode are continuous solid strokes.
    # Do not reuse the order-line dash renderer here.
    thick = max(1, int(round(TP_SL_LINE_THICKNESS)))
    clip_top = parse_float(chart_top)
    clip_bottom = parse_float(chart_bottom)
    visible_top = 0
    visible_bottom = h - 1
    if clip_top is not None and clip_bottom is not None:
        clip_top = int(round(clip_top))
        clip_bottom = int(round(clip_bottom))
        if clip_bottom < clip_top:
            clip_top, clip_bottom = clip_bottom, clip_top
        # The white chart frame itself is source UI, not part of the overlay
        # canvas.  Leave one source pixel clear on either side of it.
        visible_top = max(0, clip_top + 1)
        visible_bottom = min(h - 1, clip_bottom - 1)
        # A target that has scrolled out of the chart is absent in native MT5;
        # do not clamp it onto the border or let any part enter the time axis.
        line_top = line_y - thick // 2
        line_bottom = line_top + thick - 1
        if line_top < visible_top or line_bottom > visible_bottom:
            return None

    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    try:
        label_font = ImageFont.truetype(
            ORDER_LABEL_FONT_PATH,
            max(18, min(46, int(round((chart_right - chart_left) * TP_SL_LABEL_FONT_SCALE)))),
        )
    except Exception:
        label_font = ImageFont.load_default()
    try:
        tag_font = ImageFont.truetype(
            ORDER_LABEL_FONT_PATH,
            max(18, min(42, int(round(w * ORDER_PRICE_TAG_FONT_SCALE)))),
        )
    except Exception:
        tag_font = ImageFont.load_default()

    handle_x = None
    label_text = str(label_text or "").strip()
    label_geometry = None
    if label_text:
        label_x = max(0, chart_left + int(round(TP_SL_LABEL_X_PAD_PX)))
        bbox = draw.textbbox((0, 0), label_text, font=label_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        text_y = line_y - text_h - int(round(TP_SL_LABEL_GAP_PX)) - bbox[1]
        text_y = int(round(text_y))
        ink_top = text_y + bbox[1]
        ink_bottom = text_y + bbox[3] - 1
        if ink_top < visible_top or ink_bottom > visible_bottom:
            return None
        label_geometry = (label_x, text_y)

        # MT5 keeps this handle fixed to the chart, even when a long TP/SL
        # caption passes beneath it.  Do not make handle placement depend on
        # label width: that was the source of the rightward style regression.
        handle_center_x = chart_left + (chart_right - chart_left) * TP_SL_HANDLE_CENTER_NORM
        handle_x = int(round(handle_center_x))
        handle_x = max(chart_left + TP_SL_HANDLE_RADIUS_PX, min(chart_right - TP_SL_HANDLE_RADIUS_PX, handle_x))
        handle_radius = int(round(TP_SL_HANDLE_RADIUS_PX))
        if line_y - handle_radius < visible_top or line_y + handle_radius > visible_bottom:
            return None

    price_text = str(price_text or "").strip()
    tag_box = None
    tag_geometry = None
    if price_text:
        tag_h = max(18, int(round(h * ORDER_PRICE_TAG_HEIGHT_NORM)))
        tag_w_base = max(40, int(round(w * ORDER_PRICE_TAG_WIDTH_NORM)))
        border = max(1, int(round(w * ORDER_PRICE_TAG_BORDER_PX_NORM)))
        pad_x = int(round(w * ORDER_PRICE_TAG_TEXT_X_PAD_NORM))
        tb = draw.textbbox((0, 0), price_text, font=tag_font)
        text_w = tb[2] - tb[0]
        text_h = tb[3] - tb[1]
        tag_w = max(tag_w_base, text_w + pad_x * 2 + border * 2)
        x1 = max(0, min(w - 1, axis_left + ORDER_PRICE_TAG_AXIS_GAP_PX))
        x2 = min(w - 1, x1 + tag_w - 1)
        tag_w = x2 - x1 + 1
        y1 = int(round(line_y - tag_h / 2))
        y2 = y1 + tag_h - 1
        if y1 < visible_top or y2 > visible_bottom:
            return None
        tag_geometry = (tag_w, tag_h, border, pad_x, text_h, tb, x1, x2, y1, y2)

    top = line_y - thick // 2
    bottom = top + thick - 1
    cv2.rectangle(frame, (line_left, top), (line_right, bottom), color_bgr, thickness=-1)
    # Start the text layer from the already-drawn line.  Reusing the measuring
    # image here would silently overwrite the CV line during final conversion.
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    if label_geometry is not None:
        # The caption can be wider than a narrow chart. Clip the caption
        # and drag ring together, without painting over the price axis.
        left, right = max(0, line_left), min(w, line_right + 1)
        if left < right:
            plot = pil_img.crop((left, visible_top, right, visible_bottom + 1))
            tx, ty = label_geometry
            ImageDraw.Draw(plot).text((tx - left, ty - visible_top), label_text,
                                      font=label_font, fill=color_rgb)
            roi = frame[visible_top:visible_bottom + 1, left:right]
            roi[:] = cv2.cvtColor(np.asarray(plot), cv2.COLOR_RGB2BGR)
            center = (handle_x - left, line_y - visible_top)
            cv2.circle(roi, center, int(round(TP_SL_HANDLE_RADIUS_PX - 3)), (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(roi, center, int(round(TP_SL_HANDLE_RADIUS_PX)), color_bgr, thickness=int(round(TP_SL_HANDLE_STROKE_PX)), lineType=cv2.LINE_AA)
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

    if tag_geometry is not None:
        tag_w, tag_h, border, pad_x, text_h, tb, x1, x2, y1, y2 = tag_geometry
        tag_img = Image.new("RGB", (tag_w, tag_h), "#000000")
        tag_draw = ImageDraw.Draw(tag_img)
        tag_draw.rectangle((0, 0, tag_w - 1, tag_h - 1), fill="#000000", outline=color_rgb, width=border)
        ty = (tag_h - text_h) / 2 - tb[1] + h * ORDER_PRICE_TAG_TEXT_Y_OFFSET_NORM
        tag_draw.text((pad_x - tb[0], ty), price_text, font=tag_font, fill=color_rgb)
        pil_img.paste(tag_img, (x1, y1))
        tag_box = (x1, y1, x2, y2)

    frame[:, :, :] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return {
        "line_y": line_y,
        "line_bounds": (line_left, line_right),
        "tag_box": tag_box,
        "handle_x": handle_x,
        "color": color_hex,
    }


def axis_gap_bridge_y(start_frame, end_frame, current_frame, start_y, target_y):
    """Bridge a short missing-axis interval and arrive at its end on time."""
    span = max(1, int(end_frame) - int(start_frame))
    phase = max(0.0, min(1.0, (int(current_frame) - int(start_frame) + 1) / span))
    return float(start_y) + (float(target_y) - float(start_y)) * phase


def detected_axis_line_right_x(fallback_right, detected_axis_left, visible_left, visible_width):
    fallback = int(round(fallback_right))
    axis = parse_float(detected_axis_left)
    if axis is None:
        return fallback
    visible_left = int(round(visible_left))
    visible_width = max(1, int(round(visible_width)))
    min_right = visible_left + max(1, int(round(visible_width * 0.55)))
    max_right = visible_left + visible_width - 1
    axis_x = int(round(axis))
    if axis_x < min_right or axis_x > max_right + 2:
        return fallback
    # Keep the colored MT5 order line strictly inside the chart area and
    # stop it just before the white price-axis separator.
    return max(visible_left + 1, min(max_right, axis_x - 1))


def stable_axis_left_for_line(previous, candidate, frame_width, force=False):
    candidate = parse_float(candidate)
    previous = parse_float(previous)
    frame_width = max(1, int(round(parse_float(frame_width, 1) or 1)))
    if candidate is None:
        return previous
    min_axis = frame_width * 0.55
    max_axis = frame_width - 1
    if candidate < min_axis or candidate > max_axis + 2:
        return previous
    if previous is None or force:
        return candidate
    delta = abs(candidate - previous)
    if delta <= AXIS_LEFT_STABLE_DEADBAND_PX:
        return previous
    max_jump = max(AXIS_LEFT_MAX_JUMP_MIN_PX, frame_width * AXIS_LEFT_MAX_JUMP_RATIO)
    if delta > max_jump:
        return previous
    return candidate



def fits_order_group(y, top, bottom, height, caption=0):
    """The outer price box and caption must fit within the chart vertically."""
    start = round(y - height / 2)
    return start >= top and start + height - 1 <= bottom and y - caption >= top
