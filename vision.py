import math
import os
import re
import warnings
from collections import OrderedDict as _OrderedDict
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
from copy import deepcopy as _deepcopy
from hashlib import sha256 as _sha256
from threading import RLock as _RLock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from settings import *
from models import *


def preload_nvidia_runtime_dlls():
    loaded = getattr(preload_nvidia_runtime_dlls, "_loaded", False)
    if loaded:
        return
    handles = getattr(preload_nvidia_runtime_dlls, "_handles", [])
    dlls = getattr(preload_nvidia_runtime_dlls, "_dlls", [])
    try:
        import ctypes
        import nvidia
        nvidia_root = os.path.dirname(nvidia.__file__)
        for child_name in ("cuda_runtime", "cublas", "cufft", "curand", "cuda_nvrtc", "nvjitlink", "cudnn"):
            bin_dir = os.path.join(nvidia_root, child_name, "bin")
            if not os.path.isdir(bin_dir):
                continue
            try:
                handle = os.add_dll_directory(bin_dir)
                handles.append(handle)
            except Exception:
                pass
            for dll_name in sorted(os.listdir(bin_dir)):
                if not dll_name.lower().endswith(".dll"):
                    continue
                dll_path = os.path.join(bin_dir, dll_name)
                try:
                    dlls.append(ctypes.WinDLL(dll_path))
                except Exception:
                    pass
    except Exception:
        pass
    preload_nvidia_runtime_dlls._handles = handles
    preload_nvidia_runtime_dlls._dlls = dlls
    preload_nvidia_runtime_dlls._loaded = True
def locate_quote_panels(frame):
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, QUOTE_BLUE_HSV_LOW, QUOTE_BLUE_HSV_HIGH)
    mask[int(h * 0.42) :, :] = 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    min_w = max(60, int(w * 0.08))
    min_h = max(30, int(h * 0.018))
    min_area = max(1000, int(w * h * 0.001))
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        if box_w >= min_w and box_h >= min_h and area >= min_area:
            boxes.append((int(x), int(y), int(box_w), int(box_h)))
    boxes.sort(key=lambda box: box[0])
    return boxes[:2]


def quote_digit_templates(width, height):
    key = (width, height)
    cache = getattr(quote_digit_templates, "_cache", {})
    if key in cache:
        return cache[key]
    templates = {}
    for digit in "0123456789":
        digit_templates = []
        for font_path in (ROBOTO_BOLD, ROBOTO_REGULAR):
            min_size = max(8, int(round(height * 0.8)))
            max_size = max(min_size + 1, int(round(height * 2.2)))
            for font_size in range(min_size, max_size + 1, 2):
                try:
                    font = ImageFont.truetype(font_path, font_size)
                except Exception:
                    continue
                image = Image.new("L", (width + 24, height + 24), 0)
                draw = ImageDraw.Draw(image)
                bbox = draw.textbbox((0, 0), digit, font=font)
                draw.text((12 - bbox[0], 12 - bbox[1]), digit, font=font, fill=255)
                arr = np.array(image)
                ys, xs = np.where(arr > 10)
                if len(xs) == 0:
                    continue
                arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
                digit_templates.append((arr > 80).astype(np.uint8))
        templates[digit] = digit_templates
    cache[key] = templates
    quote_digit_templates._cache = cache
    return templates


def match_quote_digit(mask_roi):
    if mask_roi is None or mask_roi.size == 0:
        return None, 0.0
    roi = (mask_roi > 0).astype(np.uint8)
    h, w = roi.shape[:2]
    templates = quote_digit_templates(w, h)
    best_digit = None
    best_score = 0.0
    for digit, digit_templates in templates.items():
        for template in digit_templates:
            inter = np.logical_and(roi, template).sum()
            union = np.logical_or(roi, template).sum()
            score = (inter / union) if union else 0.0
            if score > best_score:
                best_score = score
                best_digit = digit
    return best_digit, best_score


def recognize_quote_price(crop):
    if crop is None or crop.size == 0:
        return None
    mask = cv2.inRange(crop, (180, 180, 180), (255, 255, 255))
    mask[: max(1, int(crop.shape[0] * 0.28)), :] = 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    digits = []
    dots = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if area < 12:
            continue
        if box_h <= max(7, int(crop.shape[0] * 0.08)) and box_w <= max(10, int(crop.shape[1] * 0.04)):
            dots.append((x, y, box_w, box_h, area))
            continue
        if box_h < max(14, int(crop.shape[0] * 0.16)) or box_w < 7:
            continue
        roi = mask[y : y + box_h, x : x + box_w]
        digit, score = match_quote_digit(roi)
        if digit is not None and score >= 0.45:
            digits.append({"x": x, "y": y, "w": box_w, "h": box_h, "digit": digit, "score": score})
    if len(digits) < 2:
        return None
    digits.sort(key=lambda item: item["x"])
    text = "".join(item["digit"] for item in digits)
    if len(text) >= 5:
        text = text[:-2] + "." + text[-2:]
    elif dots:
        dot_x = max(dots, key=lambda item: item[4])[0]
        insert_at = sum(1 for item in digits if item["x"] < dot_x)
        text = text[:insert_at] + "." + text[insert_at:]
    elif len(digits) > 2:
        gaps = [
            (digits[idx + 1]["x"] - (digits[idx]["x"] + digits[idx]["w"]), idx + 1)
            for idx in range(len(digits) - 1)
        ]
        gap, insert_at = max(gaps, key=lambda item: item[0])
        if gap >= 4:
            text = text[:insert_at] + "." + text[insert_at:]
    return parse_float(text)


def recognize_price_from_green_tag_crop(crop):
    if crop is None or crop.size == 0:
        return None
    h, _w = crop.shape[:2]
    if h < 12:
        return None
    # MT5 current-price marker has price on the upper half and time on the lower half.
    # This template fallback keeps the packaged exe usable even when OCR resources fail.
    price_crop = crop[: max(1, int(round(h * 0.50))), :]
    price = recognize_quote_price(price_crop)
    if price is None or price < MIN_RECOGNIZED_MARKET_PRICE or price > 1000000:
        return None
    return price


def current_price_tag_box(frame):
    """Return the plausible MT5 current-price colour tag box on the price axis.

    Important: tall green candles can be larger than the actual right-side tag.
    MT5's current price label lives in the right price-axis strip, so candidates
    inside the candle chart must be rejected instead of being used as y anchors
    for order lines.
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH)
    # Only the right price-axis area can contain the label.  Keep a small left
    # tolerance for recordings where the chart/axis separator is slightly left,
    # but reject normal candle bodies and chart text.
    min_x = int(w * 0.76)
    mask[:, :min_x] = 0
    min_box_w = max(70, int(w * 0.055))
    min_box_h = max(20, int(h * 0.014))
    max_box_h = min(96, max(56, int(h * 0.075)))
    candidates = []

    # If a candle touches/overlaps the price tag, connected-components merges
    # them into one tall blob. MT5 tags are identifiable by several consecutive
    # rows with a wide right-axis green span, while the candle body remains
    # narrow. Extract those horizontal bands before the fallback component pass.
    row_spans = []
    for row in range(h):
        xs = np.flatnonzero(mask[row])
        if xs.size == 0:
            row_spans.append(None)
            continue
        x1 = int(xs[0])
        x2 = int(xs[-1]) + 1
        span_w = x2 - x1
        fill_ratio = float(xs.size) / max(1.0, float(span_w))
        if span_w >= min_box_w and fill_ratio >= 0.35 and x2 >= int(w * 0.82):
            row_spans.append((x1, x2))
        else:
            row_spans.append(None)
    start = None
    group_x1 = group_x2 = None
    for row, span in enumerate(row_spans + [None]):
        if span is not None:
            if start is None:
                start = row
                group_x1, group_x2 = span
            else:
                group_x1 = min(group_x1, span[0])
                group_x2 = max(group_x2, span[1])
            continue
        if start is None:
            continue
        box_h = row - start
        box_w = int(group_x2 - group_x1)
        if min_box_h <= box_h <= max_box_h:
            ratio = box_w / max(1.0, float(box_h))
            if 1.25 <= ratio <= 5.5:
                area = int(np.count_nonzero(mask[start:row, group_x1:group_x2]))
                candidates.append((int(group_x1), int(start), box_w, int(box_h), area))
        start = None
        group_x1 = group_x2 = None

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    for idx in range(1, count):
        x, y, box_w, box_h, area = (int(value) for value in stats[idx])
        if area < max(80, int(w * h * 0.00006)):
            continue
        # MT5 price tags are horizontal rectangles in the price axis. Candles
        # are narrow/tall; horizontal current-price lines are very flat. Reject
        # both shapes explicitly.
        if box_w < min_box_w:
            continue
        # Real 1080x2400 MT5 tags are only ~40-55 px high, but unit tests and
        # downscaled previews can have a much larger relative height.  Cap by
        # absolute pixels first and let the horizontal aspect-ratio check below
        # reject tall candle bodies.  The previous pure relative cap rejected a
        # valid tag in small frames, disabling the same-frame price anchor.
        if box_h < min_box_h or box_h > max_box_h:
            continue
        ratio = box_w / max(1.0, float(box_h))
        if ratio < 1.25 or ratio > 5.5:
            continue
        if x + box_w < int(w * 0.92):
            continue
        candidates.append((x, y, box_w, box_h, area))
    if not candidates:
        return None
    # Prefer the rightmost tag-like component; area is secondary so a large
    # nearby candle cannot win.
    return max(candidates, key=lambda box: (box[0] + box[2], box[4], -box[1]))


from tag_reader import read_marker, marker_center


def recognize_current_price_tag_template_only(frame):
    if frame is None or frame.size == 0:
        return None
    box = current_price_tag_box(frame)
    if box is None:
        return None
    direct = read_marker(frame, box)
    if direct is not None:
        return direct
    h, w = frame.shape[:2]
    x, y, box_w, box_h, _area = box
    for x, y, box_w, box_h, _area in [(x, y, box_w, box_h, _area)]:
        pad = 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + box_w + pad)
        y2 = min(h, y + box_h + pad)
        crop = frame[y1:y2, x1:x2]
        template_value = recognize_price_from_green_tag_crop(crop)
        if template_value is not None:
            return template_value
    return None


def recognize_dark_price_line(crop):
    if crop is None or crop.size == 0:
        return None, 0.0, 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, 120)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    digits = []
    dots = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if area < 3:
            continue
        if box_h <= max(6, int(crop.shape[0] * 0.35)) and box_w <= max(8, int(crop.shape[1] * 0.10)):
            dots.append((x, y, box_w, box_h, area))
            continue
        if box_h < 8 or box_w < 3:
            continue
        roi = mask[y : y + box_h, x : x + box_w]
        digit, score = match_quote_digit(roi)
        if digit is not None and score >= 0.35:
            digits.append({"x": x, "w": box_w, "digit": digit, "score": score})
    if len(digits) < 4:
        return None, 0.0, len(digits)
    digits.sort(key=lambda item: item["x"])
    text = "".join(item["digit"] for item in digits)
    if dots:
        dot_x = max(dots, key=lambda item: item[4])[0]
        insert_at = sum(1 for item in digits if item["x"] < dot_x)
        text = text[:insert_at] + "." + text[insert_at:]
    elif len(text) >= 5:
        text = text[:-2] + "." + text[-2:]
    value = parse_float(text)
    score = sum(item["score"] for item in digits) / max(1, len(digits))
    return value, score, len(digits)


def recognize_light_price_line(crop):
    """Recognize white MT5 price-axis text on the dark chart background."""
    if crop is None or crop.size == 0:
        return None, 0.0, 0
    mask = cv2.inRange(crop, (170, 170, 170), (255, 255, 255))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    digits = []
    dots = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if area < 5:
            continue
        if box_h <= 8 and box_w <= 8:
            dots.append((x, y, box_w, box_h, area))
            continue
        if box_h < 12 or box_h > 42 or box_w < 4 or box_w > 34:
            continue
        roi = mask[y : y + box_h, x : x + box_w]
        digit, score = match_quote_digit(roi)
        if digit is not None and score >= 0.35:
            digits.append({"x": x, "w": box_w, "digit": digit, "score": score})
    if len(digits) < 4:
        return None, 0.0, len(digits)
    digits.sort(key=lambda item: item["x"])
    text = "".join(item["digit"] for item in digits)
    if dots:
        dot_x = max(dots, key=lambda item: item[4])[0]
        insert_at = sum(1 for item in digits if item["x"] < dot_x)
        text = text[:insert_at] + "." + text[insert_at:]
    elif len(text) >= 5:
        text = text[:-2] + "." + text[-2:]
    value = parse_float(text)
    score = sum(item["score"] for item in digits) / max(1, len(digits))
    return value, score, len(digits)


def dark_axis_value_is_plausible(value, anchor_price=None):
    value = parse_float(value)
    if value is None or not math.isfinite(value):
        return False
    if value < MIN_RECOGNIZED_MARKET_PRICE or value > 1000000:
        return False
    integer_part = int(abs(value))
    if integer_part < 1000 or integer_part > 99999:
        return False
    decimals = abs(value - round(value, 2))
    if decimals > 0.011:
        return False
    if anchor_price is not None and math.isfinite(anchor_price):
        if abs(value - anchor_price) > max(12.0, anchor_price * 0.03):
            return False
    return True


def robust_price_axis_fit(points):
    if len(points) < 2:
        return None
    ys = np.array([point[0] for point in points], dtype=np.float64)
    prices = np.array([point[1] for point in points], dtype=np.float64)
    a = b = None
    for _ in range(4):
        try:
            a, b = np.polyfit(ys, prices, 1)
        except Exception:
            return None
        pred = a * ys + b
        residuals = np.abs(prices - pred)
        med = float(np.median(residuals)) if residuals.size else 0.0
        limit = max(0.8, med * 3.0)
        keep = residuals <= limit
        if keep.sum() == len(points) or keep.sum() < 2:
            break
        ys = ys[keep]
        prices = prices[keep]
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
        return None
    if abs(a) < 1e-9:
        return None
    fitted_points = list(zip(ys.tolist(), prices.tolist()))
    if len(fitted_points) < 2:
        return None
    return {"scale": float(a), "offset": float(b), "points": fitted_points}


def axis_fit_confidence(axis_fit):
    """Score a price-axis fit from point count, vertical coverage and residual."""
    if not axis_fit:
        return 0.0
    scale = parse_float(axis_fit.get("scale"))
    offset = parse_float(axis_fit.get("offset"))
    points = list(axis_fit.get("points") or [])
    if scale is None or offset is None or len(points) < 2 or abs(scale) < 1e-12:
        return 0.0
    ys = np.array([parse_float(point[0]) for point in points], dtype=np.float64)
    prices = np.array([parse_float(point[1]) for point in points], dtype=np.float64)
    if not np.all(np.isfinite(ys)) or not np.all(np.isfinite(prices)):
        return 0.0
    residual = float(np.median(np.abs((scale * ys + offset) - prices)))
    point_score = min(1.0, max(0.0, (len(points) - 1) / 4.0))
    coverage_score = min(1.0, max(0.0, (float(ys.max()) - float(ys.min())) / 320.0))
    residual_limit = max(0.8, abs(scale) * 4.0)
    residual_score = max(0.0, min(1.0, 1.0 - residual / residual_limit))
    return 0.45 * point_score + 0.30 * coverage_score + 0.25 * residual_score


def axis_fit_matches_symbol_price_range(axis_fit, symbol, chart_top, chart_bottom):
    """Reject OCR axes whose numeric scale cannot belong to the active symbol."""
    preset = SYMBOL_PRESETS.get(canonical_symbol(symbol), {})
    price_min = parse_float(preset.get("price_min"))
    price_max = parse_float(preset.get("price_max"))
    if price_min is None or price_max is None or price_max <= price_min:
        return True
    points = list((axis_fit or {}).get("points") or [])
    point_prices = [parse_float(point[1]) for point in points if point and len(point) >= 2]
    point_prices = [price for price in point_prices if price is not None and math.isfinite(price)]
    if not point_prices:
        return False
    symbol_key = canonical_symbol(symbol)
    scale_repair = 1.0
    if symbol_key == "BTCUSD":
        center_raw = float(np.median(point_prices))
        if center_raw < price_min * 0.6:
            candidates = []
            for factor in (10.0, 100.0, 1000.0):
                scaled_center = center_raw * factor
                if price_min * 0.6 <= scaled_center <= price_max * 1.4:
                    candidates.append((abs(scaled_center - (parse_float(preset.get("price_anchor")) or scaled_center)), factor))
            if candidates:
                scale_repair = min(candidates)[1]
                point_prices = [price * scale_repair for price in point_prices]
    center = float(np.median(point_prices))
    center_margin = max(25.0, (price_max - price_min) * 0.08)
    if center < price_min - center_margin or center > price_max + center_margin:
        return False
    top_price = price_from_axis_fit(axis_fit, chart_top)
    bottom_price = price_from_axis_fit(axis_fit, chart_bottom)
    if top_price is None or bottom_price is None:
        return False
    if scale_repair != 1.0:
        top_price *= scale_repair
        bottom_price *= scale_repair
    low, high = sorted((top_price, bottom_price))
    view_span = abs(high - low)
    point_span = max(point_prices) - min(point_prices) if point_prices else 0.0
    # A valid MT5 price axis for one chart view has a compact numeric span.
    # When OCR accidentally merges candle/time/noise digits into prices such as
    # 12800 or 8288 on an XAUUSD chart, robust fitting can still produce a
    # high-confidence line, but its view span becomes thousands of dollars and
    # the point prices become wildly inconsistent.  Reject that before it can
    # move an order line away from the real 4070.xx axis.
    max_view_span_by_symbol = {
        "XAUUSD": 450.0,
        "BTCUSD": 20000.0,
        "NAS100": 6000.0,
        "NAS100_X100": 6000.0,
        "SP500": 2500.0,
        "SP500_X100": 2500.0,
    }
    max_point_span_by_symbol = {
        "XAUUSD": 900.0,
        "BTCUSD": 30000.0,
        "NAS100": 9000.0,
        "NAS100_X100": 9000.0,
        "SP500": 4000.0,
        "SP500_X100": 4000.0,
    }
    max_view_span = max_view_span_by_symbol.get(symbol_key)
    if max_view_span is not None and view_span > max_view_span:
        return False
    max_point_span = max_point_span_by_symbol.get(symbol_key)
    if max_point_span is not None and point_span > max_point_span:
        return False
    view_margin = max(25.0, abs(high - low) * 0.40)
    return high >= price_min - view_margin and low <= price_max + view_margin


def filter_axis_points(points, anchor_price=None):
    cleaned = []
    for point in points or []:
        if not point or len(point) < 2:
            continue
        y, price = point[:2]
        y = parse_float(y)
        price = parse_float(price)
        if y is None or price is None or not math.isfinite(y) or not math.isfinite(price):
            continue
        cleaned.append((float(y), float(price)))
    if len(cleaned) < 2:
        return cleaned
    cleaned.sort(key=lambda item: item[0])

    if anchor_price is not None and math.isfinite(anchor_price):
        near_anchor = [item for item in cleaned if abs(item[1] - anchor_price) <= max(8.0, anchor_price * 0.02)]
        if len(near_anchor) >= 2:
            cleaned = near_anchor

    monotonic = []
    for item in cleaned:
        if not monotonic:
            monotonic.append(item)
            continue
        prev_y, prev_price = monotonic[-1]
        cur_y, cur_price = item
        if cur_y <= prev_y + 1:
            if abs(cur_price - prev_price) < 0.5:
                continue
            if cur_price < prev_price:
                monotonic[-1] = item
            continue
        if cur_price >= prev_price:
            continue
        delta_y = cur_y - prev_y
        delta_price = prev_price - cur_price
        if delta_price <= 0:
            continue
        if delta_price / max(1.0, delta_y) > 0.25:
            continue
        monotonic.append(item)

    if len(monotonic) >= 2:
        cleaned = monotonic

    if anchor_price is not None and math.isfinite(anchor_price) and len(cleaned) >= 2:
        cleaned.sort(key=lambda item: abs(item[1] - anchor_price))
        cleaned = cleaned[: max(2, min(6, len(cleaned)))]
        cleaned.sort(key=lambda item: item[0])
    return cleaned


def fit_price_axis_from_template(frame, x_start_ratio=0.78):
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(w * x_start_ratio))))
    crop = frame[:, x1:w]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, 100)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    components = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if area < 5 or box_h < 8 or box_h > 60 or box_w > 60:
            continue
        if y > h * 0.90:
            continue
        components.append((x, y, box_w, box_h, area, float(centroids[idx][1])))
    components.sort(key=lambda item: item[5])
    groups = []
    for comp in components:
        cy = comp[5]
        for group in groups:
            if abs(cy - group["cy"]) < 18:
                group["items"].append(comp)
                group["cy"] = sum(item[5] for item in group["items"]) / len(group["items"])
                break
        else:
            groups.append({"cy": cy, "items": [comp]})

    current_hint = recognize_current_price_tag_template_only(frame)
    # A cropped green tag can occasionally drop one digit (e.g. 4089.1 ->
    # 408.91).  Such a value is useful for PnL normalization elsewhere, but if
    # used as an axis anchor it rejects every real XAU/NAS/SP/BTC price label
    # and leaves the order line stuck on the previous frame.  Ignore it for
    # axis fitting unless it has the expected four-or-more digit magnitude.
    if current_hint is not None and current_hint < 1000:
        current_hint = None
    points = []
    for group in groups:
        xs = [item[0] for item in group["items"]]
        ys = [item[1] for item in group["items"]]
        x2s = [item[0] + item[2] for item in group["items"]]
        y2s = [item[1] + item[3] for item in group["items"]]
        gx1 = max(0, min(xs) - 4)
        gy1 = max(0, min(ys) - 3)
        gx2 = min(crop.shape[1], max(x2s) + 4)
        gy2 = min(crop.shape[0], max(y2s) + 3)
        if gx2 - gx1 < 30 or gy2 <= gy1:
            continue
        line_crop = crop[gy1:gy2, gx1:gx2]
        value, score, digit_count = recognize_light_price_line(line_crop)
        if value is None or digit_count < 5 or score < 0.58:
            value, score, digit_count = recognize_dark_price_line(line_crop)
        if not dark_axis_value_is_plausible(value, current_hint):
            continue
        if digit_count < 5 or score < 0.58:
            continue
        points.append((gy1 + (gy2 - gy1) / 2.0, value))
    points = filter_axis_points(points, current_hint)
    fit = robust_price_axis_fit(points)
    if not fit:
        return None
    # Two template hits always fit a line, even when both digits are wrong.
    # Without a tag to cross-check, let full OCR verify this sparse axis.
    if current_hint is None and len(fit.get("points", ())) < 3:
        return None
    if fit["scale"] >= 0 or abs(fit["scale"]) > 20:
        return None
    if current_hint is not None:
        mid_price = price_from_axis_fit(fit, h * 0.5)
        if mid_price is None or abs(mid_price - current_hint) > max(20.0, current_hint * 0.05):
            return None
    return fit


def price_axis_left_from_template(frame, x_start_ratio=0.70):
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH)
    green[:, : int(w * 0.40)] = 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(green, 8)
    xs = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if x < int(w * 0.70):
            continue
        if area >= max(40, int(w * h * 0.00004)) and box_w >= max(30, int(w * 0.025)) and box_h >= max(18, int(h * 0.025)):
            xs.append(x)

    x_start = max(0, min(w - 1, int(round(w * x_start_ratio))))
    crop = frame[:, x_start:w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, 100)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    components = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if area < 5 or box_h < 8 or box_h > 60 or box_w > 60:
            continue
        if y > h * 0.90:
            continue
        components.append((x, y, box_w, box_h, area, float(centroids[idx][1])))
    components.sort(key=lambda item: item[5])
    groups = []
    for comp in components:
        cy = comp[5]
        for group in groups:
            if abs(cy - group["cy"]) < 18:
                group["items"].append(comp)
                group["cy"] = sum(item[5] for item in group["items"]) / len(group["items"])
                break
        else:
            groups.append({"cy": cy, "items": [comp]})

    for group in groups:
        gx1 = max(0, min(item[0] for item in group["items"]) - 4)
        gy1 = max(0, min(item[1] for item in group["items"]) - 3)
        gx2 = min(crop.shape[1], max(item[0] + item[2] for item in group["items"]) + 4)
        gy2 = min(crop.shape[0], max(item[1] + item[3] for item in group["items"]) + 3)
        if gx2 - gx1 < 30 or gy2 <= gy1:
            continue
        line_crop = crop[gy1:gy2, gx1:gx2]
        value, score, digit_count = recognize_light_price_line(line_crop)
        if value is None or digit_count < 5 or score < 0.58:
            value, score, digit_count = recognize_dark_price_line(line_crop)
        if not dark_axis_value_is_plausible(value):
            continue
        if digit_count >= 5 and score >= 0.58:
            xs.append(x_start + gx1)
    if not xs:
        return None
    return int(round(min(xs)))


def price_axis_separator_x(frame, x_start_ratio=0.78):
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return None
    x_start = max(0, min(w - 1, int(round(w * x_start_ratio))))
    y1 = max(0, int(round(h * 0.10)))
    y2 = min(h, int(round(h * 0.92)))
    if y2 <= y1 or x_start >= w - 2:
        return None
    crop = frame[y1:y2, x_start:w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray_line_mask = (gray >= 145) & (gray <= 245) & (hsv[:, :, 1] < 45)
    column_ratio = np.mean(gray_line_mask, axis=0)
    smoothed = np.array(
        [
            float(np.mean(column_ratio[max(0, idx - 1) : min(len(column_ratio), idx + 2)]))
            for idx in range(len(column_ratio))
        ]
    )
    min_gray_x = int(round(w * 0.80)) - x_start
    peak_ratio = float(np.max(smoothed)) if smoothed.size else 0.0
    ratio_threshold = max(0.055, min(0.18, peak_ratio * 0.62))
    candidates = np.where(smoothed >= ratio_threshold)[0]
    candidates = [int(idx) for idx in candidates if idx >= min_gray_x]
    if candidates:
        groups = []
        start = candidates[0]
        prev = candidates[0]
        for idx in candidates[1:]:
            if idx <= prev + 2:
                prev = idx
            else:
                groups.append((start, prev))
                start = prev = idx
        groups.append((start, prev))
        best_group = None
        best_score = None
        for start, end in groups:
            right = gray[:, min(gray.shape[1], end + 3) : min(gray.shape[1], end + max(12, int(w * 0.12)))]
            dark_ratio = float(np.mean(right < 95)) if right.size else 0.0
            if dark_ratio >= 0.004:
                group_score = float(np.mean(smoothed[start : end + 1]))
                group_center = int(round(x_start + (start + end) / 2.0))
                candidate = (group_center, group_score)
                if best_group is None or group_score > best_score:
                    best_group = candidate
                    best_score = group_score
        if best_group is not None:
            return best_group[0]

    sobel = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    strength = np.mean(np.abs(sobel), axis=0)
    if strength.size == 0:
        return None
    min_x = int(round(w * 0.82)) - x_start
    max_x = int(round(w * 0.985)) - x_start
    lo = max(0, min(strength.size - 1, min_x))
    hi = max(lo + 1, min(strength.size, max_x))
    search = strength[lo:hi]
    if search.size == 0:
        return None
    best_offset = int(np.argmax(search)) + lo
    best_strength = float(strength[best_offset])
    if best_strength < 18:
        return None
    x = x_start + best_offset
    band = gray[:, max(0, best_offset - 1) : min(gray.shape[1], best_offset + 2)]
    dark_ratio = float(np.mean(band < 220)) if band.size else 0.0
    if dark_ratio < 0.08:
        return None
    return int(round(x))


def price_axis_left_from_dark_pixels(frame, x_start_ratio=0.62):
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x_start = max(0, min(w - 1, int(round(w * x_start_ratio))))
    crop = frame[:, x_start:w]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, 95)
    mask[: int(h * 0.10), :] = 0
    mask[int(h * 0.94) :, :] = 0
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    groups = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if area < 4 or box_h < 8 or box_h > 70 or box_w > 90:
            continue
        if x < crop.shape[1] * 0.18:
            continue
        cy = float(centroids[idx][1])
        for group in groups:
            if abs(cy - group["cy"]) < 22:
                group["items"].append((x, y, box_w, box_h, area))
                group["cy"] = sum(item[1] + item[3] / 2 for item in group["items"]) / len(group["items"])
                break
        else:
            groups.append({"cy": cy, "items": [(x, y, box_w, box_h, area)]})
    xs = []
    for group in groups:
        items = group["items"]
        gx1 = min(item[0] for item in items)
        gx2 = max(item[0] + item[2] for item in items)
        total_area = sum(item[4] for item in items)
        if gx2 - gx1 >= max(28, int(w * 0.025)) and total_area >= max(35, int(w * h * 0.00002)):
            xs.append(x_start + gx1)
    if len(xs) < 2:
        return None
    return int(round(min(xs)))


def price_axis_left_for_line(frame):
    separator = price_axis_separator_x(frame)
    axis_left = price_axis_left_from_template(frame)
    if axis_left is not None:
        if separator is not None and separator < axis_left:
            return separator
        return axis_left
    ocr_left = price_axis_left_from_ocr(frame)
    if ocr_left is not None:
        if separator is not None and separator < ocr_left:
            return separator
        return ocr_left
    axis_left = price_axis_left_from_dark_pixels(frame)
    if axis_left is not None:
        return axis_left
    return separator


def order_layer_chart_separator_x(frame):
    """Find the continuous chart-right separator used by MT5 order overlays.

    Price-label OCR/template positions are not separators: they can land on a
    digit or a candle. The actual separator is the most continuous muted-white
    vertical stroke in the chart's right-side band.
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(w * 0.72))))
    x2 = max(x1 + 1, min(w, int(round(w * 0.86))))
    y1 = max(0, min(h - 1, int(round(h * 0.12))))
    y2 = max(y1 + 1, min(h, int(round(h * 0.90))))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    continuity = np.mean(roi >= 42, axis=0)
    best_index = int(np.argmax(continuity))
    if float(continuity[best_index]) < 0.60:
        return None
    # The separator is usually 2-3 px wide. Use its leftmost equally strong
    # neighbor so the tag can be placed immediately after the full white line.
    threshold = max(0.60, float(continuity[best_index]) - 0.02)
    start = best_index
    while start > 0 and float(continuity[start - 1]) >= threshold:
        start -= 1
    return int(x1 + start)


def recognize_bid_ask_from_frame(frame):
    boxes = locate_quote_panels(frame)
    if len(boxes) < 2:
        return None, None
    prices = []
    for x, y, box_w, box_h in boxes[:2]:
        prices.append(recognize_quote_price(frame[y : y + box_h, x : x + box_w]))
    return prices[0], prices[1]


def recognize_effective_bid_ask_from_frame(frame, current_price=CURRENT_PRICE_NOT_PROVIDED, axis_fit=None):
    if current_price is CURRENT_PRICE_NOT_PROVIDED or current_price is None:
        current_tag_price = recognize_current_market_price(frame, axis_fit=axis_fit)
    else:
        current_tag_price = current_price
    bid, ask = recognize_bid_ask_from_frame(frame)
    if current_tag_price is not None:
        bid = current_tag_price
        ask = current_tag_price
    return bid, ask


_ocr_lock = _RLock()
_ocr_pool = _ThreadPoolExecutor(max_workers=2, thread_name_prefix="MT5-OCR")
_ocr_cache = _OrderedDict()
_ocr_cache_engine = None
_OCR_CACHE_LIMIT = 64


def get_ocr_engine():
    with _ocr_lock:
        return _get_ocr_engine_locked()


def _get_ocr_engine_locked():
    engine = getattr(get_ocr_engine, "_engine", None)
    if engine is not None:
        return engine
    try:
        import onnxruntime as ort
        from rapidocr_onnxruntime import RapidOCR
        from rapidocr_onnxruntime import utils as rapid_utils
        from rapidocr_onnxruntime.rapid_ocr_api import root_dir as rapid_root_dir
    except Exception:
        get_ocr_engine._engine = False
        return None
    try:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
    except Exception:
        pass
    preload_nvidia_runtime_dlls()
    available = []
    try:
        available = list(ort.get_available_providers())
    except Exception:
        available = []
    preferred_provider = "CPUExecutionProvider"
    if OCR_GPU_PREFERRED:
        for provider in OCR_PROVIDER_PRIORITY:
            if provider in available:
                preferred_provider = provider
                break
    use_cuda = preferred_provider == "CUDAExecutionProvider"
    original_init = getattr(rapid_utils.OrtInferSession, "__init__", None)
    if original_init is not None and not getattr(rapid_utils.OrtInferSession, "_mt5_gpu_patch", False):
        def patched_init(self, config):
            sess_opt = ort.SessionOptions()
            sess_opt.log_severity_level = 4
            sess_opt.enable_cpu_mem_arena = False
            sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            cpu_ep = "CPUExecutionProvider"
            cpu_provider_options = {"arena_extend_strategy": "kSameAsRequested"}
            cuda_ep = "CUDAExecutionProvider"
            cuda_provider_options = {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "do_copy_in_default_stream": True,
            }
            dml_ep = "DmlExecutionProvider"
            dml_provider_options = {}
            available_providers = list(ort.get_available_providers())
            ep_list = []
            if config.get("use_cuda") and cuda_ep in available_providers:
                ep_list.append((cuda_ep, cuda_provider_options))
            if OCR_GPU_PREFERRED and dml_ep in available_providers:
                ep_list.append((dml_ep, dml_provider_options))
            ep_list.append((cpu_ep, cpu_provider_options))

            self._verify_model(config["model_path"])
            self.session = ort.InferenceSession(
                config["model_path"],
                sess_options=sess_opt,
                providers=ep_list,
            )
        rapid_utils.OrtInferSession.__init__ = patched_init
        rapid_utils.OrtInferSession._mt5_gpu_patch = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            config_path = str(rapid_root_dir / "config.yaml")
            config = rapid_utils.read_yaml(config_path)
            config = rapid_utils.concat_model_path(config)
            config["Det"]["use_cuda"] = use_cuda
            config["Cls"]["use_cuda"] = use_cuda
            config["Rec"]["use_cuda"] = use_cuda
            engine = RapidOCR()
            engine.print_verbose = config["Global"]["print_verbose"]
            engine.text_score = config["Global"]["text_score"]
            engine.min_height = config["Global"]["min_height"]
            engine.width_height_ratio = config["Global"]["width_height_ratio"]
            engine.use_text_det = config["Global"]["use_text_det"]
            if engine.use_text_det:
                TextDetector = engine.init_module(config["Det"]["module_name"], config["Det"]["class_name"])
                engine.text_detector = TextDetector(config["Det"])
            TextRecognizer = engine.init_module(config["Rec"]["module_name"], config["Rec"]["class_name"])
            engine.text_recognizer = TextRecognizer(config["Rec"])
            engine.use_angle_cls = config["Global"]["use_angle_cls"]
            if engine.use_angle_cls:
                TextClassifier = engine.init_module(config["Cls"]["module_name"], config["Cls"]["class_name"])
                engine.text_cls = TextClassifier(config["Cls"])
    except Exception:
        try:
            engine = RapidOCR()
        except Exception:
            get_ocr_engine._engine = False
            return None
    provider_name = "CPUExecutionProvider"
    try:
        providers = []
        for attr_name in ("text_detector", "text_recognizer", "text_cls"):
            module = getattr(engine, attr_name, None)
            if module is None:
                continue
            for session_attr in ("infer", "session"):
                session = getattr(module, session_attr, None)
                if session is None:
                    continue
                infer_session = getattr(session, "session", None)
                if infer_session is not None:
                    active = infer_session.get_providers()
                    if active:
                        providers.extend(active)
        for provider in OCR_PROVIDER_PRIORITY:
            if provider in providers:
                provider_name = provider
                break
    except Exception:
        provider_name = "CPUExecutionProvider"
    # Only use concurrent Run calls on the tested RapidOCR/CUDA pipeline.
    # DirectML in particular requires serial Run calls on a shared session.
    get_ocr_engine._parallel = False
    if provider_name == "CUDAExecutionProvider":
        try:
            from importlib.metadata import version
            get_ocr_engine._parallel = (
                version("rapidocr-onnxruntime") == "1.2.3"
                and "DmlExecutionProvider" not in providers
            )
        except Exception:
            pass
    get_ocr_engine._provider = provider_name
    get_ocr_engine._available_providers = tuple(available)
    get_ocr_engine._engine = engine
    return engine


def ocr_runtime_info():
    get_ocr_engine()
    return {
        "provider": getattr(get_ocr_engine, "_provider", "CPUExecutionProvider"),
        "available_providers": list(getattr(get_ocr_engine, "_available_providers", ()) or ()),
        "gpu_preferred": bool(OCR_GPU_PREFERRED),
    }


def clear_ocr_cache():
    """Drop parsed results without unloading the OCR models."""
    global _ocr_cache_engine
    with _ocr_lock:
        _ocr_cache.clear()
        _ocr_cache_engine = None


def _infer_ocr(engine, frame):
    # None means failure (retryable). [] means successful detection of no text.
    try:
        result = engine(frame)
        if not isinstance(result, tuple) or not result:
            return None
        return _parse_ocr_rows(result[0])
    except Exception:
        return None


def _parse_ocr_rows(items):
    parsed = []
    for row in items or []:
        if not row or len(row) < 3:
            continue
        box, text, score = row[:3]
        try:
            score = float(score)
        except Exception:
            score = 0.0
        if box is None:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        parsed.append(
            {
                "box": box,
                "text": str(text or ""),
                "score": score,
                "x1": float(min(xs)),
                "y1": float(min(ys)),
                "x2": float(max(xs)),
                "y2": float(max(ys)),
            }
        )
    return parsed


def _infer_ocr_batch(engine, frames):
    # Keep detection, crop ordering and recognizer padding identical to single
    # calls. Merging text lines across images can change the recognized price.
    if len(frames) > 1 and getattr(get_ocr_engine, "_parallel", False) is True:
        try:
            results = list(_ocr_pool.map(lambda frame: _infer_ocr(engine, frame), frames))
        except Exception:
            results = [None] * len(frames)
        if None in results:
            get_ocr_engine._parallel = False
            for i, result in enumerate(results):
                if result is None:
                    results[i] = _infer_ocr(engine, frames[i])
        return results
    return [_infer_ocr(engine, frame) for frame in frames]


def run_ocr_batch(frames):
    """Return one independent run_ocr result per input, in input order.

    Pass a small batch of stable image arrays. Invalid or failed inputs yield [].
    Only exact pixel matches share results, including non-contiguous ROI views.
    """
    global _ocr_cache_engine
    frames = list(frames)
    output = [[] for _ in frames]
    if not frames:
        return output
    with _ocr_lock:
        engine = get_ocr_engine()
        if engine is not _ocr_cache_engine:
            _ocr_cache.clear()
            _ocr_cache_engine = engine
        if engine is None or engine is False:
            return output

        pending = {}
        for i, frame in enumerate(frames):
            if frame is None:
                continue
            if isinstance(frame, np.ndarray):
                if frame.size == 0 or frame.ndim not in (2, 3) or frame.dtype.hasobject:
                    continue
                digest = _sha256(np.ascontiguousarray(frame)).digest()
                key = (frame.shape, frame.dtype, digest)
                if key in _ocr_cache:
                    _ocr_cache.move_to_end(key)
                    output[i] = _deepcopy(_ocr_cache[key])
                    continue
            else:
                # RapidOCR also accepts paths and encoded bytes. Never cache paths.
                key = i
            pending.setdefault(key, []).append(i)

        unique = [frames[indices[0]] for indices in pending.values()]
        for (key, indices), rows in zip(pending.items(), _infer_ocr_batch(engine, unique)):
            if rows is None:
                continue
            if isinstance(key, tuple):
                _ocr_cache[key] = rows
                if len(_ocr_cache) > _OCR_CACHE_LIMIT:
                    _ocr_cache.popitem(last=False)
            for i in indices:
                output[i] = _deepcopy(rows)
    return output


def run_ocr(frame):
    return run_ocr_batch([frame])[0]


def normalize_ocr_text(text):
    text = str(text or "").upper()
    replacements = {
        "，": ",",
        "。": ".",
        "－": "-",
        "—": "-",
        "–": "-",
        "＋": "+",
        "_": "",
        "~": "",
        " ": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def symbol_candidates_from_text(text):
    compact = normalize_ocr_text(text)
    alnum = re.sub(r"[^A-Z0-9]", "", compact)
    candidates = []
    if not compact and not alnum:
        return candidates
    if any(key in alnum for key in ("US500X100", "SP500X100", "SPX500X100", "USA500X100")):
        candidates.append(("SP500_X100", 120))
    if any(key in alnum for key in ("SP500", "US500", "SPX500", "USA500")):
        candidates.append(("SP500", 100))
    if "S&P" in compact or any(key in alnum for key in ("SANDP", "SNP500", "SPINDEX", "INDEXCASHCFD")):
        candidates.append(("SP500", 88))
    if any(key in alnum for key in ("USTECX100", "NAS100X100", "US100X100", "NASDAQX100")):
        candidates.append(("NAS100_X100", 120))
    if any(key in alnum for key in ("NAS100", "US100", "USTEC", "NASDAQ")):
        candidates.append(("NAS100", 100))
    if any(key in alnum for key in ("BTCUSD", "BTCUSDT", "BITCOIN")):
        candidates.append(("BTCUSD", 100))
    elif "BTC" in alnum:
        candidates.append(("BTCUSD", 82))
    if any(key in alnum for key in ("XAUUSD", "GOLD")):
        candidates.append(("XAUUSD", 100))
    elif "XAU" in alnum:
        candidates.append(("XAUUSD", 82))
    return candidates


def recognize_chart_symbol(frame, chart_bounds=None):
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if chart_bounds and h >= 200 and w >= 300:
        cl, ct, cr, _cb = chart_bounds
        x1 = max(0, int(round(w * cl)))
        x2 = min(w, int(round(w * min(0.68, max(cr, cl + 0.45)))))
        y1 = max(0, int(round(h * max(0.0, ct - 0.05))))
        y2 = min(h, int(round(h * min(0.32, ct + 0.14))))
    else:
        x1 = 0
        x2 = min(w, int(round(w * 0.78)))
        y1 = 0
        y2 = min(h, max(40, int(round(h * 0.55))))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    variants = [crop]
    for scale in (2.0, 3.0):
        try:
            variants.append(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
        except Exception:
            pass
    scored = []
    seen_texts = set()
    for results in run_ocr_batch(variants):
        for item in results:
            text = str(item.get("text") or "")
            if not text or text in seen_texts:
                continue
            seen_texts.add(text)
            for symbol, base_score in symbol_candidates_from_text(text):
                score = base_score + min(10.0, float(item.get("score", 0.0)) * 10.0)
                scored.append((score, symbol, text))
    if not scored:
        return None
    scored.sort(reverse=True)
    return {"symbol": scored[0][1], "text": scored[0][2], "score": scored[0][0]}


def parse_axis_price_text(text):
    candidates = price_text_candidates(text)
    return candidates[0] if candidates else None


def price_text_candidates(text):
    compact = normalize_ocr_text(text)
    if not compact or ":" in compact:
        return []
    explicit = re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", compact)
    if explicit and "." in compact:
        value = parse_float(explicit.group(0))
        return [value] if value is not None else []
    digits = re.sub(r"\D", "", compact)
    if len(digits) < 5:
        if explicit:
            value = parse_float(explicit.group(0))
            return [value] if value is not None else []
        return []
    candidates = []
    for decimals in (2, 1, 3, 4):
        if len(digits) <= decimals:
            continue
        value = parse_float(f"{digits[:-decimals]}.{digits[-decimals:]}")
        if value is not None and value not in candidates:
            candidates.append(value)
    if explicit:
        value = parse_float(explicit.group(0))
        if value is not None and value not in candidates and len(digits) <= 4:
            candidates.insert(0, value)
    return candidates


def fit_price_axis_from_ocr(frame, x_start_ratio=0.78):
    if frame is None or frame.size == 0:
        return None
    template_fit = fit_price_axis_from_template(frame, x_start_ratio)
    if template_fit:
        return template_fit
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(w * x_start_ratio))))
    crop = frame[:, x1:w]
    if crop.size == 0:
        return None
    results = run_ocr(crop)
    current_hint = recognize_current_price_tag_template_only(frame)
    if current_hint is not None and current_hint < 1000:
        current_hint = None
    points = []
    for item in results:
        if item["score"] < 0.50:
            continue
        price = parse_axis_price_text(item["text"])
        if price is None:
            continue
        if not math.isfinite(price) or price <= 0 or price > 1000000:
            continue
        if item["x1"] < crop.shape[1] * 0.10:
            continue
        if item["y2"] - item["y1"] < max(11, int(h * 0.0115)):
            continue
        y_center = (item["y1"] + item["y2"]) / 2.0
        points.append((y_center, price))
    points = filter_axis_points(points, current_hint)
    fit = robust_price_axis_fit(points)
    if not fit:
        return None
    if fit["scale"] >= 0 or abs(fit["scale"]) > 20:
        return None
    if current_hint is not None:
        crop_mid_y = crop.shape[0] * 0.5
        mid_price = price_from_axis_fit(fit, crop_mid_y)
        if mid_price is None or abs(mid_price - current_hint) > max(20.0, current_hint * 0.05):
            return None
    # Convert crop-relative fit back into full-frame y coordinates.
    fit = dict(fit)
    fit["offset"] = fit["offset"] - fit["scale"] * 0.0
    fit["confidence"] = axis_fit_confidence(fit)
    return fit


def fit_symbol_price_axis_from_right_ocr(frame, symbol, x_start_ratio=0.78):
    """Fit a symbol-aware right price axis from OCR text.

    The generic axis reader intentionally treats 5 consecutive digits as a
    decimal price (e.g. ``65764`` -> ``657.64``), which is right for several
    MT5 labels after template cropping but wrong for BTCUSD integer axes.  This
    pass keeps the raw OCR text candidates and normalizes each one with the
    active symbol preset before fitting, so BTC labels such as 65764 become
    65764 instead of a drifting 657.xx/5888.xx surrogate axis.
    """
    crop = _right_axis_crop(frame, x_start_ratio)
    if crop is None:
        return None
    return _fit_symbol_axis_rows(crop, symbol, run_ocr(crop))


def fit_symbol_price_axis_from_right_ocr_batch(frames, symbol, x_start_ratio=0.78):
    """Same symbol-aware fits as the single-frame API, including None on misses."""
    crops = [_right_axis_crop(frame, x_start_ratio) for frame in frames]
    return [
        _fit_symbol_axis_rows(crop, symbol, rows) if crop is not None else None
        for crop, rows in zip(crops, run_ocr_batch(crops))
    ]


def _right_axis_crop(frame, x_start_ratio):
    if frame is None or frame.size == 0:
        return None
    w = frame.shape[1]
    x1 = max(0, min(w - 1, int(round(w * x_start_ratio))))
    return frame[:, x1:w]


def _fit_symbol_axis_rows(crop, symbol, rows):
    h = crop.shape[0]
    symbol_key = canonical_symbol(symbol)
    preset = symbol_preset(symbol_key) or {}
    price_min = parse_float(preset.get("price_min"))
    price_max = parse_float(preset.get("price_max"))
    price_anchor = parse_float(preset.get("price_anchor"))
    margin = None
    if price_min is not None and price_max is not None and price_max > price_min:
        margin = max(25.0, (price_max - price_min) * 0.08)
    points = []
    for item in rows:
        if item.get("score", 0) < 0.50:
            continue
        if item["x1"] < crop.shape[1] * 0.08:
            continue
        if item["y2"] - item["y1"] < max(11, int(h * 0.010)):
            continue
        candidates = price_text_candidates(item.get("text", ""))
        if not candidates:
            continue
        normalized = []
        for candidate in candidates:
            value = normalize_price_to_symbol_scale(
                candidate,
                symbol_key,
                previous=price_anchor,
            )
            value = parse_float(value)
            if value is None or not math.isfinite(value) or value <= 0:
                continue
            if margin is not None:
                if value < price_min - margin or value > price_max + margin:
                    continue
            if value not in normalized:
                normalized.append(value)
        if not normalized:
            continue
        reference = price_anchor if price_anchor is not None else float(np.median(normalized))
        price = min(normalized, key=lambda value: abs(value - reference))
        y_center = (item["y1"] + item["y2"]) / 2.0
        points.append((y_center, price))
    if len(points) < 3:
        return None
    fit = robust_price_axis_fit(points)
    if not fit:
        return None
    if fit["scale"] >= 0 or abs(fit["scale"]) > 2000:
        return None
    fit = dict(fit)
    fit["confidence"] = axis_fit_confidence(fit)
    if fit["confidence"] < 0.45:
        return None
    return fit


def price_axis_left_from_ocr(frame, min_score=0.45):
    if frame is None or frame.size == 0:
        return None
    template_left = price_axis_left_from_template(frame)
    if template_left is not None:
        return template_left
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(w * 0.70))))
    crop = frame[:, x1:w]
    results = run_ocr(crop)
    xs = []
    for item in results:
        if item["score"] < max(min_score, 0.50):
            continue
        price = parse_axis_price_text(item["text"])
        if price is None:
            continue
        absolute_x = x1 + item["x1"]
        if absolute_x >= w * 0.80:
            xs.append(absolute_x)
    if len(xs) < 2:
        return None
    return int(round(min(xs)))


def price_from_axis_fit(axis_fit, y):
    if not axis_fit:
        return None
    scale = axis_fit.get("scale")
    offset = axis_fit.get("offset")
    if scale is None or offset is None:
        return None
    price = scale * float(y) + offset
    return price if math.isfinite(price) else None


def y_from_axis_price(axis_fit, price):
    if not axis_fit:
        return None
    scale = axis_fit.get("scale")
    offset = axis_fit.get("offset")
    price = parse_float(price)
    if scale is None or offset is None or price is None:
        return None
    if abs(scale) < 1e-12:
        return None
    y = (price - offset) / scale
    return y if math.isfinite(y) else None


def y_norm_from_axis_price(axis_fit, price, chart_top, chart_bottom):
    y = y_from_axis_price(axis_fit, price)
    if y is None:
        return None
    chart_h = chart_bottom - chart_top
    if chart_h <= 0:
        return None
    return max(0.0, min(1.0, (y - chart_top) / chart_h))


def axis_fit_chart_prices(axis_fit, chart_top, chart_bottom):
    if not axis_fit:
        return None
    top_price = price_from_axis_fit(axis_fit, chart_top)
    bottom_price = price_from_axis_fit(axis_fit, chart_bottom)
    if top_price is None or bottom_price is None:
        return None
    return top_price, bottom_price


def stabilize_axis_fit(previous, current, chart_top, chart_bottom, snap_threshold=0.35, alpha=0.75):
    if not previous or not current:
        return current
    previous_prices = axis_fit_chart_prices(previous, chart_top, chart_bottom)
    current_prices = axis_fit_chart_prices(current, chart_top, chart_bottom)
    if previous_prices is None or current_prices is None:
        return current
    prev_top, prev_bottom = previous_prices
    cur_top, cur_bottom = current_prices
    prev_range = prev_top - prev_bottom
    cur_range = cur_top - cur_bottom
    chart_range = max(1.0, abs(prev_range))
    top_delta = cur_top - prev_top
    bottom_delta = cur_bottom - prev_bottom
    pan_delta = (top_delta + bottom_delta) / 2.0
    residual_delta = max(abs(top_delta - pan_delta), abs(bottom_delta - pan_delta))
    range_delta = abs(cur_range - prev_range)
    if range_delta > max(1.2, chart_range * 0.025) or residual_delta > max(0.8, chart_range * 0.012):
        return current
    prev_scale = parse_float(previous.get("scale"))
    prev_offset = parse_float(previous.get("offset"))
    cur_scale = parse_float(current.get("scale"))
    cur_offset = parse_float(current.get("offset"))
    if prev_scale is None or prev_offset is None or cur_scale is None or cur_offset is None:
        return current
    if max(abs(top_delta), abs(bottom_delta)) <= snap_threshold:
        alpha = min(alpha, 0.35)
    elif abs(pan_delta) <= max(8.0, chart_range * 0.08):
        alpha = min(alpha, 0.45)
    else:
        return current
    blended = dict(current)
    blended["scale"] = cur_scale * alpha + prev_scale * (1.0 - alpha)
    blended["offset"] = cur_offset * alpha + prev_offset * (1.0 - alpha)
    return blended


def should_update_line_y_norm(old_y_norm, new_y_norm, chart_height, deadband_px=AXIS_LINE_UPDATE_DEADBAND_PX):
    chart_height = max(1.0, parse_float(chart_height, 1.0) or 1.0)
    old_y = safe_y_norm(old_y_norm) * chart_height
    new_y = safe_y_norm(new_y_norm) * chart_height
    return abs(old_y - new_y) > max(0.0, parse_float(deadband_px, AXIS_LINE_UPDATE_DEADBAND_PX) or 0.0)


def recognize_current_market_price(frame, axis_fit=None):
    if frame is None or frame.size == 0:
        return None
    if axis_fit is None:
        axis_fit = fit_price_axis_from_ocr(frame)
    tag_price = recognize_current_price_tag(frame, axis_fit=axis_fit)
    line_price = recognize_current_price_from_line(frame, axis_fit=axis_fit)
    precise_price = align_line_price_to_visible_tag(tag_price, line_price)
    if precise_price is not None:
        return precise_price
    if tag_price is not None:
        return tag_price
    if line_price is not None:
        return line_price
    candidates = [item for item in price_candidates_from_right_ocr(frame, axis_fit=None) if item.get("green_bonus")]
    if candidates:
        return candidates[0]["value"]
    return None


def normalize_price_to_axis_view(value, axis_fit, y_center, max_abs_delta=None):
    value = parse_float(value)
    if value is None or not axis_fit:
        return value
    expected = price_from_axis_fit(axis_fit, y_center)
    if expected is None or not math.isfinite(expected) or expected <= 0:
        return value
    max_abs_delta = max_abs_delta if max_abs_delta is not None else max(8.0, abs(expected) * 0.0025)
    candidates = [value]
    for multiplier in (10, 100, 1000):
        candidates.append(value * multiplier)
    for divisor in (10, 100, 1000):
        candidates.append(value / divisor)
    best = min(candidates, key=lambda candidate: abs(candidate - expected))
    if abs(best - expected) <= max_abs_delta:
        return best
    return value


def normalize_price_to_symbol_scale(value, symbol, previous=None, axis_expected=None):
    value = parse_float(value)
    if value is None:
        return None
    preset = symbol_preset(symbol)
    if not preset:
        return value
    price_min = parse_float(preset.get("price_min"))
    price_max = parse_float(preset.get("price_max"))
    anchor = parse_float(preset.get("price_anchor"))
    candidates = []
    for scaled in (value, value * 10, value * 100, value * 1000, value / 10, value / 100, value / 1000):
        scaled = parse_float(scaled)
        if scaled is None:
            continue
        if price_min is not None and scaled < price_min * 0.6:
            continue
        if price_max is not None and scaled > price_max * 1.4:
            continue
        candidates.append(scaled)
    if not candidates:
        candidates = [value]
    reference = parse_float(previous)
    if reference is None:
        reference = parse_float(axis_expected)
    if reference is None:
        reference = anchor
    if reference is None:
        reference = value

    def score(candidate):
        penalty = abs(candidate - reference)
        if price_min is not None and candidate < price_min:
            penalty += (price_min - candidate) * 5.0
        if price_max is not None and candidate > price_max:
            penalty += (candidate - price_max) * 5.0
        return penalty

    return min(candidates, key=score)


def current_tag_color_score(frame, x1, y1, x2, y2):
    if frame is None or frame.size == 0:
        return 0.0
    h, w = frame.shape[:2]
    x1 = max(0, int(round(x1)) - 12)
    y1 = max(0, int(round(y1)) - 8)
    x2 = min(w, int(round(x2)) + 16)
    y2 = min(h, int(round(y2)) + 8)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH)
    red1 = cv2.inRange(hsv, (0, 45, 70), (12, 255, 255))
    red2 = cv2.inRange(hsv, (170, 45, 70), (179, 255, 255))
    colored = cv2.bitwise_or(green, cv2.bitwise_or(red1, red2))
    return float(np.count_nonzero(colored)) / max(1, colored.size)


def stable_market_price(previous, candidate):
    previous = parse_float(previous)
    candidate = parse_float(candidate)
    if candidate is None:
        return previous
    if previous is None:
        return candidate
    delta = abs(candidate - previous)
    max_jump = max(MARKET_PRICE_MAX_JUMP_MIN_ABS, abs(previous) * MARKET_PRICE_MAX_JUMP_RATIO)
    if delta > max_jump:
        return previous
    return candidate


def call_current_market_price(frame, axis_fit=None):
    try:
        return recognize_current_market_price(frame, axis_fit=axis_fit)
    except TypeError:
        return recognize_current_market_price(frame)


def call_effective_bid_ask(frame, current_price=None, axis_fit=None):
    try:
        return recognize_effective_bid_ask_from_frame(frame, current_price=current_price, axis_fit=axis_fit)
    except TypeError:
        return recognize_effective_bid_ask_from_frame(frame)


def align_line_price_to_visible_tag(tag_price, line_price, max_delta=0.35):
    tag_price = parse_float(tag_price)
    line_price = parse_float(line_price)
    if tag_price is None or line_price is None:
        return None
    if abs(line_price - tag_price) > max_delta:
        return None
    line_visible = parse_float(f"{line_price:.2f}")
    if line_visible is None:
        return None
    precise = line_price - (line_visible - tag_price)
    return precise if math.isfinite(precise) else None


def recognize_current_price_from_line(frame, axis_fit=None):
    if frame is None or frame.size == 0:
        return None
    if axis_fit is None:
        axis_fit = fit_price_axis_from_ocr(frame)
    if not axis_fit:
        return None
    h, w = frame.shape[:2]
    axis_left = price_axis_left_from_ocr(frame)
    chart_right = axis_left if axis_left is not None else int(w * CHART_RIGHT_NORM)
    chart_right = max(int(w * 0.55), min(w - 1, chart_right))
    chart_left = 0
    chart_top = int(round(h * CHART_TOP_NORM))
    chart_bottom = int(round(h * CHART_BOTTOM_NORM))
    if chart_bottom <= chart_top or chart_right <= chart_left:
        return None
    crop = frame[chart_top:chart_bottom, chart_left:chart_right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH)
    red1 = cv2.inRange(hsv, (0, 45, 70), (12, 255, 255))
    red2 = cv2.inRange(hsv, (170, 45, 70), (179, 255, 255))
    masks = [green, cv2.bitwise_or(red1, red2)]
    best_y = None
    for mask in masks:
        if mask.size == 0:
            continue
        row_counts = np.count_nonzero(mask, axis=1)
        min_run = max(40, int(mask.shape[1] * 0.28))
        best_count = 0
        for y, count in enumerate(row_counts):
            if count > best_count and count >= min_run:
                best_count = int(count)
                best_y = int(y)
        if best_y is not None:
            break
    if best_y is None:
        return None
    price = price_from_axis_fit(axis_fit, chart_top + best_y)
    if price is None or price < MIN_RECOGNIZED_MARKET_PRICE:
        return None
    return price


def price_candidates_from_right_ocr(frame, axis_fit=None):
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    results = run_ocr(frame)
    axis_left_hint = price_axis_left_for_line(frame)
    right_text_min_x = w * 0.40
    right_text_max_x = w * 0.98
    if axis_left_hint is not None:
        right_text_min_x = max(right_text_min_x, axis_left_hint - max(120, int(round(w * 0.16))))
        right_text_max_x = min(right_text_max_x, axis_left_hint + max(150, int(round(w * 0.20))))
    candidates = []
    for item in results:
        if item["score"] < 0.45:
            continue
        values = price_text_candidates(item["text"])
        if not values:
            continue
        if item["x1"] < right_text_min_x or item["x1"] > right_text_max_x:
            continue
        if item["y1"] > h * 0.85:
            continue
        text_h = max(1.0, item["y2"] - item["y1"])
        if text_h < max(10.0, h * 0.0115):
            continue
        y_center = (item["y1"] + item["y2"]) / 2.0
        expected = price_from_axis_fit(axis_fit, y_center) if axis_fit else None
        for value in values:
            if value < MIN_RECOGNIZED_MARKET_PRICE or value > 1000000:
                continue
            if expected is not None and math.isfinite(expected):
                axis_distance = abs(value - expected)
            else:
                axis_distance = 0.0
            green_bonus = 0
            color_score = 0.0
            x1 = max(0, int(item["x1"]) - 8)
            y1 = max(0, int(item["y1"]) - 8)
            x2 = min(w, int(item["x2"]) + 8)
            y2 = min(h, int(item["y2"]) + 8)
            if x2 > x1 and y2 > y1:
                color_score = current_tag_color_score(frame, x1, y1, x2, y2)
                if color_score > 0.06:
                    green_bonus = 1
            candidates.append(
                {
                    "value": value,
                    "score": float(item["score"]),
                    "x1": item["x1"],
                    "y1": item["y1"],
                    "axis_distance": axis_distance,
                    "green_bonus": green_bonus,
                    "color_score": color_score,
                }
            )
    candidates.sort(
        key=lambda item: (
            -item["green_bonus"],
            -item.get("color_score", 0.0),
            item["axis_distance"],
            item["y1"],
            -item["score"],
        )
    )
    return candidates


def recognize_current_price_tag(frame, axis_fit=None):
    if frame is None or frame.size == 0:
        return None
    box = current_price_tag_box(frame)
    direct = read_marker(frame, box)
    if direct is not None:
        expected = price_from_axis_fit(axis_fit, marker_center(box, frame.shape[0])) if axis_fit else None
        if expected is None or abs(direct-expected) <= max(.25, abs(axis_fit.get("scale", 0))*box[3]*.27):
            return direct
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH)
    mask[:, : int(w * 0.40)] = 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    for idx in range(1, count):
        x, y, box_w, box_h, area = stats[idx]
        x, y, box_w, box_h, area = int(x), int(y), int(box_w), int(box_h), int(area)
        if area < max(40, int(w * h * 0.00004)):
            continue
        if box_w < max(30, int(w * 0.025)) or box_h < max(18, int(h * 0.025)):
            continue
        if x < int(w * 0.40):
            continue
        candidates.append((x, y, box_w, box_h, area))
    candidates.sort(key=lambda box: (-box[4], box[1]))
    best_value = None
    best_score = None
    template_fallback = None
    tag_crops = []
    for x, y, box_w, box_h, _area in candidates[:3]:
        pad = 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + box_w + pad)
        y2 = min(h, y + box_h + pad)
        crop = frame[y1:y2, x1:x2]
        template_value = recognize_price_from_green_tag_crop(crop)
        if template_value is not None:
            expected = price_from_axis_fit(axis_fit, y + box_h / 2.0) if axis_fit else None
            template_value = normalize_price_to_axis_view(template_value, axis_fit, y + box_h / 2.0)
            if expected is None or abs(template_value - expected) <= max(8.0, abs(expected) * 0.0025):
                template_fallback = template_value
        tag_crops.append((y1, crop))
    # The last accepted template always had priority over every OCR candidate.
    if template_fallback is not None:
        return template_fallback
    for y1, crop in tag_crops:
        for item in run_ocr(crop):
            values = price_text_candidates(item["text"])
            if not values:
                continue
            y_center = (item["y1"] + item["y2"]) / 2.0
            expected = price_from_axis_fit(axis_fit, y1 + y_center) if axis_fit else None
            for value in values:
                value = normalize_price_to_axis_view(value, axis_fit, y1 + y_center)
                if value < MIN_RECOGNIZED_MARKET_PRICE or value > 1000000:
                    continue
                if expected is not None and math.isfinite(expected):
                    score = (abs(value - expected), -float(item["score"]), y_center)
                else:
                    score = (0.0, -float(item["score"]), y_center)
                if best_score is None or score < best_score:
                    best_score = score
                    best_value = value
    if best_value is not None:
        return best_value
    ocr_candidates = price_candidates_from_right_ocr(frame, axis_fit)
    ocr_candidates = [item for item in ocr_candidates if item.get("green_bonus") and item.get("color_score", 0.0) >= 0.06]
    if ocr_candidates:
        return ocr_candidates[0]["value"]
    return None


def detect_trade_label_candidates(frame, chart_bounds=None):
    if frame is None or frame.size == 0:
        return []
    h, w = frame.shape[:2]
    if chart_bounds is None:
        chart_bounds = (CHART_LEFT_NORM, CHART_TOP_NORM, CHART_RIGHT_NORM, CHART_BOTTOM_NORM)
    cl, ct, cr, cb = chart_bounds
    chart_left = int(round(w * cl))
    chart_top = int(round(h * ct))
    chart_right = int(round(w * cr))
    chart_bottom = int(round(h * cb))
    results = run_ocr(frame)
    candidates = []
    for item in results:
        if item["score"] < 0.40:
            continue
        compact = normalize_ocr_text(item["text"])
        if "USD" not in compact:
            continue
        side = None
        if "BUY" in compact:
            side = "BUY"
        elif "SELL" in compact:
            side = "SELL"
        if side is None:
            continue
        if item["x1"] > w * 0.58:
            continue
        if item["y2"] < chart_top - 10 or item["y1"] > chart_bottom + 10:
            continue
        candidates.append(
            {
                "side": side,
                "text": item["text"],
                "compact": compact,
                "score": item["score"],
                "x1": item["x1"],
                "y1": item["y1"],
                "x2": item["x2"],
                "y2": item["y2"],
                "line_y": int(round((item["y1"] + item["y2"]) / 2.0)),
                "chart_top": chart_top,
                "chart_bottom": chart_bottom,
                "chart_left": chart_left,
                "chart_right": chart_right,
            }
        )
    candidates.sort(key=lambda item: (item["line_y"], -item["score"]))
    return candidates


def auto_detect_trade_state(frame, side_hint="BUY", lot="0.01", symbol="XAUUSD", chart_bounds=None):
    axis_fit = fit_price_axis_from_ocr(frame)
    current_tag_price = call_current_market_price(frame, axis_fit=axis_fit)
    if current_tag_price is not None:
        bid, ask = current_tag_price, current_tag_price
    else:
        bid, ask = call_effective_bid_ask(frame, current_price=current_tag_price, axis_fit=axis_fit)
    candidates = detect_trade_label_candidates(frame, chart_bounds=chart_bounds)
    if not candidates:
        return {
            "bid": bid,
            "ask": ask,
            "current_tag_price": current_tag_price,
            "axis_fit": axis_fit,
            "candidates": [],
            "items": [],
        }
    preset = symbol_preset(symbol) or SYMBOL_PRESETS["XAUUSD"]
    items = []
    default_side = safe_side(side_hint)
    for candidate in candidates:
        side = safe_side(candidate["side"], default_side)
        open_price = price_from_axis_fit(axis_fit, candidate["line_y"]) if axis_fit else None
        if open_price is None:
            continue
        current_price = bid if side == "BUY" else ask
        chart_top = candidate.get("chart_top", 0)
        chart_bottom = candidate.get("chart_bottom", 1)
        chart_h = max(1, chart_bottom - chart_top)
        y_norm = safe_y_norm((candidate["line_y"] - chart_top) / chart_h)
        item = OverlayItem(
            item_id=0,
            side=side,
            lot=str(lot).strip() or "0.01",
            amount="0",
            end_amount="0",
            currency=preset.get("currency", "USD"),
            y_norm=y_norm,
            symbol=canonical_symbol(symbol),
            contract_size=str(preset.get("contract_size", "1")),
            chart_price_top="",
            chart_price_bottom="",
            current_price_start=format_visible_price(current_price),
            current_price_end=format_visible_price(current_price),
            bid_price_start=format_visible_price(bid),
            bid_price_end=format_visible_price(bid),
            ask_price_start=format_visible_price(ask),
            ask_price_end=format_visible_price(ask),
            calc_mode=str(preset.get("calc_mode", "合约量")),
            tick_size=str(preset.get("tick_size", "1")),
            tick_value=str(preset.get("tick_value", "1")),
            order_price_text=format_visible_price(open_price),
            price_keyframes=[],
        )
        if item.calc_mode == "跳动点值" and not parse_positive_float(item.tick_size):
            item.calc_mode = "合约量"
        items.append(
            {
                "candidate": candidate,
                "item": item,
                "open_price": open_price,
                "current_price": current_price,
                "profit": item.current_amount_value(0),
            }
        )
    return {
        "bid": bid,
        "ask": ask,
        "current_tag_price": current_tag_price,
        "axis_fit": axis_fit,
        "candidates": candidates,
        "items": items,
    }


def neighbor_frame_offsets(radius=6, step=2):
    offsets = [0]
    radius = safe_nonnegative_int(radius)
    step = max(1, safe_nonnegative_int(step, 1))
    for offset in range(step, radius + 1, step):
        offsets.extend((-offset, offset))
    return offsets


def recognize_bid_ask_near_frame(
    cap,
    frame_idx,
    frame_count,
    neighbor_radius=6,
    neighbor_step=2,
    frame_cache=None,
    should_cancel=None,
):
    if frame_cache is None:
        frame_cache = {}
    tried = set()
    for offset in neighbor_frame_offsets(neighbor_radius, neighbor_step):
        if should_cancel and should_cancel():
            break
        candidate = max(0, min(frame_count - 1, int(frame_idx + offset)))
        if candidate in tried:
            continue
        tried.add(candidate)
        if candidate in frame_cache:
            bid, ask = frame_cache[candidate]
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, candidate)
            ok, frame = cap.read()
            if not ok or frame is None:
                frame_cache[candidate] = (None, None)
                continue
            bid, ask = recognize_effective_bid_ask_from_frame(frame)
            frame_cache[candidate] = (bid, ask)
        if bid is not None and ask is not None:
            return bid, ask, candidate, len(tried)
    return None, None, frame_idx, len(tried)


def scan_target_frame_count(start_sec, end_sec, interval_sec, fps, frame_count):
    fps = parse_float(fps, 0.0)
    frame_count = safe_nonnegative_int(frame_count)
    if fps <= 0 or frame_count <= 0:
        return 0
    duration = frame_count / fps
    interval_sec = max(0.1, parse_positive_float(interval_sec, 0.5))
    start_sec = max(0.0, min(parse_float(0.0 if start_sec is None else start_sec, 0.0), duration))
    end_sec = max(0.0, min(parse_float(duration if end_sec is None else end_sec, duration), duration))
    if end_sec <= start_sec:
        return 0
    frames = set()
    current_sec = start_sec
    while current_sec <= end_sec + 1e-9:
        frames.add(min(frame_count - 1, int(round(current_sec * fps))))
        current_sec += interval_sec
    frames.add(min(frame_count - 1, int(round(end_sec * fps))))
    return len(frames)


def estimated_quote_scan_reads(target_count, frame_count, neighbor_radius=6, neighbor_step=2):
    target_count = safe_nonnegative_int(target_count)
    frame_count = safe_nonnegative_int(frame_count)
    per_target = len(neighbor_frame_offsets(neighbor_radius, neighbor_step))
    if frame_count <= 0:
        return target_count * per_target
    return min(frame_count, target_count * per_target)


def scan_quote_keyframes_from_capture(
    cap,
    frame_count,
    fps,
    start_sec,
    end_sec,
    interval_sec,
    progress_duration=None,
    should_cancel=None,
    on_progress=None,
    neighbor_radius=6,
    neighbor_step=2,
):
    fps = parse_float(fps, 0.0)
    frame_count = safe_nonnegative_int(frame_count)
    interval_sec = max(0.1, parse_positive_float(interval_sec, 0.5))
    if cap is None or not getattr(cap, "isOpened", lambda: False)() or fps <= 0 or frame_count <= 0:
        return [], 0, False
    frame_cache = {}
    duration = (frame_count / fps) if fps else 0.0
    progress_duration = duration if progress_duration is None else max(0.0, parse_float(progress_duration, duration))
    start_sec = max(0.0, min(parse_float(0.0 if start_sec is None else start_sec, 0.0), duration))
    end_sec = max(0.0, min(parse_float(duration if end_sec is None else end_sec, duration), duration))
    if end_sec <= start_sec:
        return [], 0, False
    frames = []
    current_sec = start_sec
    end_frame = min(frame_count - 1, int(round(end_sec * fps)))
    while current_sec <= end_sec + 1e-9:
        frame_idx = min(frame_count - 1, int(round(current_sec * fps)))
        if frame_idx not in frames:
            frames.append(frame_idx)
        current_sec += interval_sec
    if end_frame not in frames:
        frames.append(end_frame)
    keyframes = []
    attempts = 0
    last_bid = None
    last_ask = None
    created = 1
    total = len(frames)
    cancelled = False
    for scan_index, frame_idx in enumerate(frames, start=1):
        if should_cancel and should_cancel():
            cancelled = True
            break
        bid, ask, used_frame_idx, tried_count = recognize_bid_ask_near_frame(
            cap, frame_idx, frame_count, neighbor_radius, neighbor_step, frame_cache, should_cancel=should_cancel
        )
        attempts += tried_count
        if should_cancel and should_cancel():
            cancelled = True
            break
        if on_progress:
            on_progress(scan_index, total, attempts, len(keyframes))
        if bid is None or ask is None:
            continue
        if last_bid is not None and last_ask is not None and abs(bid - last_bid) < 1e-9 and abs(ask - last_ask) < 1e-9:
            continue
        progress = used_frame_idx / max(1, int(round(progress_duration * fps)) - 1)
        keyframes.append({"progress": clamp_progress(progress), "bid": bid, "ask": ask, "created": created})
        last_bid = bid
        last_ask = ask
        created += 1
    return keyframes, attempts, cancelled
