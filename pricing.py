"""Price parsing and per-item indexes for editable quote keyframes."""

import math
from bisect import bisect_left


def parse_float(value, default=None):
    try:
        parsed = float(str(value).strip())
    except Exception:
        return default
    if not math.isfinite(parsed):
        return default
    return parsed


def parse_positive_float(value, default=None):
    parsed = parse_float(value, default)
    if parsed is None or parsed <= 0:
        return default
    return parsed


def clamp_progress(value, default=0.0):
    parsed = parse_float(value)
    if parsed is None:
        parsed = default
    return max(0.0, min(1.0, parsed))


def safe_side(value, default="BUY"):
    text = str(value or "").strip().upper()
    if text in ("BUY", "SELL"):
        return text
    default = str(default or "BUY").strip().upper()
    return default if default in ("BUY", "SELL") else "BUY"


def normalize_price_keyframes(raw_keyframes):
    result = []
    if not raw_keyframes:
        return result
    next_created = 1
    for raw in raw_keyframes:
        try:
            progress = parse_float(raw.get("progress"))
            if progress is None:
                continue
            progress = clamp_progress(progress)
            bid = parse_float(raw.get("bid"))
            ask = parse_float(raw.get("ask"))
        except Exception:
            continue
        if bid is None and ask is None:
            continue
        created = raw.get("created")
        try:
            created = int(created)
        except Exception:
            created = next_created
        next_created = max(next_created + 1, created + 1)
        result.append({"progress": progress, "bid": bid, "ask": ask, "created": created})
    result.sort(key=lambda item: item["progress"])
    return result


class KeyframeIndex:
    """One normalized snapshot. Keep only the last crossing per quote/direction."""

    def __init__(self, keyframes):
        rows = normalize_price_keyframes(keyframes)
        self.points = {
            key: [(row["progress"], row[key]) for row in rows if row[key] is not None]
            for key in ("bid", "ask")
        }
        self._crossings = {}

    def quote(self, key, progress):
        points = self.points[key]
        if not points:
            return None
        progress = clamp_progress(progress)
        if progress <= points[0][0]:
            return points[0][1]
        if progress >= points[-1][0]:
            return points[-1][1]
        # At an interior duplicate, the original linear scan used the first
        # matching endpoint. Just after it, interpolate from the last duplicate.
        right = bisect_left(points, (progress,))
        p0, v0 = points[right - 1]
        p1, v1 = points[right]
        return v0 + (v1 - v0) * ((progress - p0) / (p1 - p0))

    def has_exact(self, progress):
        for points in self.points.values():
            pos = bisect_left(points, (progress-1e-9,))
            if pos < len(points) and abs(points[pos][0]-progress) <= 1e-9:
                return True
        return False

    def interpolate(self, progress, side):
        return self.quote("ask" if safe_side(side) == "SELL" else "bid", progress)

    def first_crossing(self, key, price, *, rising):
        cached = self._crossings.get((key, rising))
        if cached is not None and cached[0] == price:
            return cached[1]
        result = _first_crossing(self.points[key], price, rising)
        self._crossings[key, rising] = (price, result)
        return result


def _first_crossing(points, price, rising):
    for i, (progress, value) in enumerate(points):
        if (value >= price if rising else value <= price):
            if i == 0:
                return progress
            p0, v0 = points[i - 1]
            ratio = (price - v0) / (value - v0)
            return p0 + (progress - p0) * max(0.0, min(1.0, ratio))
    return None


def _snapshot_value(value):
    # Compare immutable scalars. In particular True == 1, but parse_float
    # rejects True. Other inputs use the same text conversion as parse_float.
    if type(value) in (float, int, str) or value is None:
        return value
    return str(value)


def keyframe_index(item):
    """Validate all price inputs, including edits via shared list/dict aliases."""
    frozen = getattr(item, "_export_index", None)
    if frozen is not None:
        return frozen
    rows = getattr(item, "price_keyframes", None) or []
    if not isinstance(rows, (list, tuple)) or not hasattr(item, "__dict__"):
        return KeyframeIndex(rows)
    try:
        snapshot = [
            (_snapshot_value(row.get("progress")), _snapshot_value(row.get("bid")),
             _snapshot_value(row.get("ask")))
            for row in rows
        ]
    except Exception:
        # Preserve the normalizer's handling of malformed rows.
        return KeyframeIndex(rows)
    cached = getattr(item, "_price_index_cache", None)
    if cached is not None and cached[0] == snapshot:
        return cached[1]
    index = KeyframeIndex(rows)
    item._price_index_cache = (snapshot, index)
    return index


def interpolate_keyframes(keyframes, progress, side):
    """Compatibility API for raw lists. For repeated reads use item.keyframe_price()."""
    return KeyframeIndex(keyframes).interpolate(progress, side)
