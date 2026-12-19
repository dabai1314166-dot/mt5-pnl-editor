"""MT5 order execution and line activation rules."""

from pricing import clamp_progress, keyframe_index, parse_float, safe_side


ORDER_KIND_MARKET = "MARKET"
ORDER_KIND_BUY_LIMIT = "BUY_LIMIT"
ORDER_KIND_SELL_LIMIT = "SELL_LIMIT"
PENDING_ORDER_KINDS = (ORDER_KIND_BUY_LIMIT, ORDER_KIND_SELL_LIMIT)


def safe_order_kind(value, default=ORDER_KIND_MARKET):
    text = str(value or "").strip().upper().replace(" ", "_").replace("-", "_")
    aliases = {
        "MARKET": ORDER_KIND_MARKET,
        "现价成交": ORDER_KIND_MARKET,
        "市价": ORDER_KIND_MARKET,
        "BUY_LIMIT": ORDER_KIND_BUY_LIMIT,
        "BUYLIMIT": ORDER_KIND_BUY_LIMIT,
        "BUY_限价委托": ORDER_KIND_BUY_LIMIT,
        "BUY限价委托": ORDER_KIND_BUY_LIMIT,
        "SELL_LIMIT": ORDER_KIND_SELL_LIMIT,
        "SELLLIMIT": ORDER_KIND_SELL_LIMIT,
        "SELL_限价委托": ORDER_KIND_SELL_LIMIT,
        "SELL限价委托": ORDER_KIND_SELL_LIMIT,
    }
    if text in aliases:
        return aliases[text]
    fallback = str(default or ORDER_KIND_MARKET).strip().upper()
    return fallback if fallback in (ORDER_KIND_MARKET, *PENDING_ORDER_KINDS) else ORDER_KIND_MARKET


def order_kind_display_name(value):
    kind = safe_order_kind(value)
    return {
        ORDER_KIND_MARKET: "现价成交",
        ORDER_KIND_BUY_LIMIT: "BUY 限价委托",
        ORDER_KIND_SELL_LIMIT: "SELL 限价委托",
    }[kind]


def pending_order_label_text(item):
    kind = safe_order_kind(getattr(item, "order_kind", ORDER_KIND_MARKET))
    if kind == ORDER_KIND_BUY_LIMIT:
        return f"BUY LIMIT {getattr(item, 'lot', '')}".rstrip()
    if kind == ORDER_KIND_SELL_LIMIT:
        return f"SELL LIMIT {getattr(item, 'lot', '')}".rstrip()
    return f"{safe_side(getattr(item, 'side', 'BUY'))} {getattr(item, 'lot', '')}".rstrip()


def _open_price(item):
    return parse_float(item.order_price() if hasattr(item, "order_price") else getattr(item, "order_price_text", ""))


def _trigger_key(kind):
    # Execution uses Ask for BUY LIMIT and Bid for SELL LIMIT, opposite to PnL.
    return "ask" if kind == ORDER_KIND_BUY_LIMIT else "bid"


def fallback_price(item, quote_key, progress):
    start = parse_float(getattr(item, f"{quote_key}_price_start", ""))
    end = parse_float(getattr(item, f"{quote_key}_price_end", ""))
    if start is None:
        start = parse_float(getattr(item, "current_price_start", ""))
        end = parse_float(getattr(item, "current_price_end", ""))
    if start is None:
        return None
    if end is None:
        return start
    progress = clamp_progress(progress)
    return start + (end - start) * progress


def _trigger_price(item, progress, kind, index):
    key = _trigger_key(kind)
    price = index.quote(key, progress)
    if price is not None:
        return price
    live = parse_float(getattr(item, f"_live_{key}", None))
    return live if live is not None else fallback_price(item, key, progress)


def pending_order_trigger_price(item, progress=0.0):
    kind = safe_order_kind(getattr(item, "order_kind", ORDER_KIND_MARKET))
    if kind not in PENDING_ORDER_KINDS:
        return None
    return _trigger_price(item, progress, kind, keyframe_index(item))


def _trigger_progress(kind, open_price, index):
    if open_price is None:
        return None
    return index.first_crossing(_trigger_key(kind), open_price, rising=kind == ORDER_KIND_SELL_LIMIT)


def pending_order_trigger_progress(item):
    """Locate the first historical frame at which a pending limit executes."""
    kind = safe_order_kind(getattr(item, "order_kind", ORDER_KIND_MARKET))
    if kind not in PENDING_ORDER_KINDS:
        return None
    # Verified export events take priority even when OCR prices are missing.
    forced = parse_float(getattr(item, "_forced_pending_trigger_progress", None))
    if forced is not None:
        return clamp_progress(forced)
    return _trigger_progress(kind, _open_price(item), keyframe_index(item))


def is_pending(item, progress, kind, open_price, index):
    if kind not in PENDING_ORDER_KINDS:
        return False
    forced = parse_float(getattr(item, "_forced_pending_trigger_progress", None))
    trigger = clamp_progress(forced) if forced is not None else _trigger_progress(kind, open_price, index)
    if trigger is not None:
        return clamp_progress(progress) + 1e-9 < trigger
    current = _trigger_price(item, progress, kind, index)
    if current is None or open_price is None:
        return True
    return current > open_price if kind == ORDER_KIND_BUY_LIMIT else current < open_price


def pending_order_is_active(item, progress=0.0):
    kind = safe_order_kind(getattr(item, "order_kind", ORDER_KIND_MARKET))
    if kind not in PENDING_ORDER_KINDS:
        return False
    return is_pending(item, progress, kind, _open_price(item), keyframe_index(item))


def order_price_activation_progress(item):
    open_price = _open_price(item)
    if open_price is None:
        return None
    sell = safe_side(getattr(item, "side", "BUY")) == "SELL"
    return keyframe_index(item).first_crossing("ask" if sell else "bid", open_price, rising=not sell)


def order_price_activation_time(item, duration_sec):
    progress = order_price_activation_progress(item)
    duration = parse_float(duration_sec)
    if progress is None or duration is None or duration <= 0:
        return None
    return max(0.0, min(duration, progress * duration))
