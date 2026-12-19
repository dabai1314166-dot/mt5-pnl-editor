import os
APP_TITLE = "MT5 视频虚线浮盈编辑器"
MAX_QUOTE_SCAN_TARGETS = 5000
EXPORT_STATUS_INTERVAL_SEC = 1.0
EXPORT_UI_PUMP_INTERVAL_SEC = 0.2
AXIS_LINE_UPDATE_DEADBAND_PX = 1.6
AXIS_LOCKED_LINE_UPDATE_DEADBAND_PX = 2.4
AXIS_LEFT_STABLE_DEADBAND_PX = 1.25
AXIS_LEFT_MAX_JUMP_RATIO = 0.025
AXIS_LEFT_MAX_JUMP_MIN_PX = 18
# An order price is fixed, but OCR-derived price-axis fits have small per-frame
# noise. Keep that noise from visibly shaking the corresponding order line.
ORDER_LINE_JITTER_DEADBAND_PX = 2.0
ORDER_LINE_SINGLE_FRAME_JUMP_PX = 24.0
ORDER_LINE_OUTLIER_CONFIRM_DISTANCE_PX = 14.0
ORDER_LINE_HISTORY_SIZE = 5
# Keep the line fixed through small axis OCR drift. This matches MT5's sparse
# order-line remapping much better than continuously chasing every axis sample.
ORDER_LINE_REMAP_DEADBAND_PX = 16.0
ORDER_LINE_MAX_STEP_PX = 12.0
ORDER_LINE_AXIS_REMAP_RATIO = 0.14
ORDER_LINE_AXIS_REMAP_MIN_PRICE = 4.0
ORDER_LINE_AXIS_REMAP_CONFIRM_FRAMES = 3
ORDER_LINE_REMAP_COOLDOWN_SEC = 0.8
# An order line is anchored to its opening price on the right price axis, not
# to a fixed screen y. The temporal axis validation decides when to remap it.
ORDER_LINE_SCREEN_POSITION_LOCKED = False
ORDER_LINE_FOLLOW_AXIS_CONTINUOUS = True
# Zero-latency order-line mode: a visible order is rendered at the current
# frame's price-axis coordinate. OCR validation belongs to the vision layer;
# the render layer must not delay, interpolate, or rate-limit the line.
ORDER_LINE_FOLLOW_ZERO_LATENCY = False
# This is a spatial render quantization threshold, not a temporal delay. It
# prevents sub-two-pixel OCR fit noise from visibly moving a 3px dash.
ORDER_LINE_ZERO_LATENCY_MICRO_JITTER_PX = 2.0
ORDER_LINE_FOLLOW_SMALL_MOVE_PX = 8.0
ORDER_LINE_FOLLOW_MEDIUM_MOVE_PX = 30.0
ORDER_LINE_FOLLOW_MEDIUM_ALPHA = 0.70
ORDER_LINE_FOLLOW_LARGE_ALPHA = 0.35
# A green current-price tag is a useful physical anchor only when its decoded
# price agrees with the value implied by its own y position on the price axis.
ORDER_LINE_GREEN_ANCHOR_MAX_AXIS_DELTA_PX = 6.0
GREEN_TAG_AXIS_PRICE_MAX_ABS_ERROR = 6.0
GREEN_TAG_AXIS_PRICE_MAX_RATIO_ERROR = 0.0003
# Export-time MT5 axis trajectory:
# MT5 stores an order as a price object and renders it through the chart's
# current price-to-y transform.  For recorded video we pre-read that transform,
# reject one-frame OCR spikes, and render from the stable trajectory instead of
# letting each frame's noisy OCR result directly move the order layer.
ORDER_LINE_EXPORT_TRAJECTORY_ENABLED = True
ORDER_LINE_EXPORT_TRAJECTORY_SMOOTH_RADIUS = 0
ORDER_LINE_EXPORT_TRAJECTORY_OUTLIER_RADIUS = 2
ORDER_LINE_EXPORT_TRAJECTORY_OUTLIER_PX = 18.0
ORDER_LINE_EXPORT_TRAJECTORY_MAX_INTERPOLATE_FRAMES = 18
ORDER_LINE_EXPORT_TRAJECTORY_AXIS_STRIDE_FRAMES = 1
ORDER_LINE_EXPORT_TRAJECTORY_USE_CURRENT_TAG = False
ORDER_LINE_EXPORT_GAP_BACKFILL_TAG_JUMP_PX = 45.0
# Export-only visual stabilization.  A chart zoom/pan can legitimately move
# a fixed-price order line by dozens of pixels in one source frame; spreading
# that remap over a few output frames removes the visible "teleport" while
# retaining the same final price-axis position.  Tiny OCR-fit noise is held.
# Do not animate a price-axis remap.  A multi-frame transition creates a
# synthetic line displacement that is not present in the source MT5 frame.
# The line remains pixel-stable between remaps and commits to the new
# integer scanline only after the transform is confirmed.
ORDER_LINE_EXPORT_LARGE_JUMP_TRANSITION_FRAMES = 1
# Keep a stable integer scanline until a confirmed axis remap is large enough
# to justify moving the order object.  This is intentionally wider than the
# 1-3px OCR noise band because a visible 1px shimmer is still distracting.
ORDER_LINE_EXPORT_SMALL_JITTER_DEADBAND_PX = 12.0
# Bridge only short export-time runs where price-axis OCR is absent. The next
# reliable axis frame is pre-read, so recognition recovery has no delayed snap.
ORDER_LINE_AXIS_GAP_BRIDGE_ENABLED = True
ORDER_LINE_AXIS_GAP_BRIDGE_MAX_FRAMES = 12
ORDER_LINE_AXIS_GAP_BRIDGE_MIN_DELTA_PX = 4.0
ORDER_LINE_AXIS_MIN_CONFIDENCE = 0.45
OVERLAY_AXIS_CONFIRM_FRAMES = 3
OVERLAY_AXIS_PENDING_TOLERANCE_PX = 4.0
OVERLAY_AXIS_MIN_NORM = 0.78
OVERLAY_AXIS_MAX_NORM = 0.90
AXIS_PRICE_VISIBLE_MARGIN_NORM = 0.025
MARKET_PRICE_MAX_JUMP_RATIO = 0.02
MARKET_PRICE_MAX_JUMP_MIN_ABS = 100.0
SMART_MARKET_OCR_ENABLED = True
SMART_MARKET_OCR_MIN_INTERVAL_FRAMES = 2
SMART_MARKET_OCR_FORCE_INTERVAL_FRAMES = 12
SMART_MARKET_OCR_DIFF_THRESHOLD = 1.8
SMART_MARKET_OCR_GREEN_DIFF_THRESHOLD = 0.0035
OCR_GPU_PREFERRED = True
OCR_PROVIDER_PRIORITY = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
EXPORT_GPU_PREFERRED = True
EXPORT_ENCODER_PRIORITY = ("h264_nvenc", "h264_amf", "h264_qsv", "libx264")
# Fine MT5 dashed lines need a little more chroma detail than the fastest
# NVENC preset preserves. OCR remains the export bottleneck, so this quality
# increase has negligible end-to-end impact while keeping GPU encoding.
EXPORT_NVENC_PRESET = "p4"
EXPORT_NVENC_TUNE = "ll"
EXPORT_NVENC_QP = "18"
EXPORT_FFMPEG_STDIN_BUFSIZE = 64 * 1024 * 1024
PREVIEW_MARKET_SYNC_FPS = 15.0
FULL_MARKET_SYNC_FPS = 12.0
LIGHT_AXIS_SYNC_FPS = 2.0
DARK_EXPORT_AXIS_SYNC_FPS = 4.0
LIGHT_EXPORT_AXIS_SYNC_FPS = 12.0
MT5_LABELS_ALLOW_OVERLAP = True
AUTO_EXTREME_DEFAULT_LOT = "1"
AUTO_EXTREME_BTC_LOT = "3"
# Native MT5 chart/order-layer colors sampled from the user's reference
# screenshots:
# - BUY line/tag:  RGB(56,135,255)  => #3887ff
# - SELL line/tag: RGB(239,83,80)   => #ef5350
# Keep the normal MT5 preset bright; darker variants remain in the explicit
# "MT5 深色" preset only.  Do not darken these defaults for export, otherwise
# the order line and right-side price tag lose contrast.
DEFAULT_BUY_COLOR = "#3887ff"
DEFAULT_SELL_COLOR = "#ef5350"
# MT5 pending limit orders use a neutral light-gray line and price box.  Keep
# these separate from the locked BUY/SELL palette so market-order visuals do
# not change when pending orders are introduced.
# Measured from the native unselected BUY LIMIT line in MT5(53).  These are
# deliberately darker than the market-order palette and only apply to pending
# limits; the post-fill BUY/SELL visual baseline stays untouched.
PENDING_ORDER_COLOR = "#707274"
PENDING_ORDER_TEXT_COLOR = "#686b6e"
PENDING_ORDER_TAG_BG = "#000000"
PENDING_ORDER_LABEL_LEFT_OFFSET_PX = 4
PENDING_ORDER_LABEL_TRACKING_PX = 1.0
DEFAULT_BG = "#0f1620"
DEFAULT_PANEL = "#151f2b"
DEFAULT_TEXT = "#e5e7eb"
DEFAULT_GRID = "#253244"
LINE_DASH = (12, 9)
EXPORT_LINE_DASH = (12, 9)
LINE_THICKNESS = 3
EXPORT_LINE_THICKNESS = 3
PREVIEW_FONT_SCALE = 0.037
EXPORT_FONT_SCALE = 0.041
LABEL_LEFT_MARGIN = 10
LABEL_MIN_SCREEN_MARGIN = 4
PREVIEW_LABEL_VERTICAL_MARGIN = 4
EXPORT_LABEL_VERTICAL_MARGIN = 4
MT5_LABEL_LINE_GAP = 2
PREVIEW_LABEL_MIN_GAP = 1
EXPORT_LABEL_MIN_GAP = 1
OVERLAY_LINE_RIGHT_INSET_RATIO = 0.0
OVERLAY_LINE_RIGHT_INSET_MIN = 0
OVERLAY_LINE_RIGHT_INSET_MAX = 0
OVERLAY_LINE_EDGE_INSET_PX = 2
OVERLAY_DASH_PHASE_ANCHOR_PX = 2
CHART_LEFT_NORM = 0.0
CHART_RIGHT_NORM = 0.832
CHART_CONTENT_RIGHT_NORM = 0.824
CHART_TOP_NORM = 0.12
CHART_BOTTOM_NORM = 0.90
BOTTOM_PNL_BADGE_Y_NORM = 0.9598
BOTTOM_PNL_BADGE_WIDTH_NORM = 0.179
BOTTOM_PNL_BADGE_HEIGHT_NORM = 0.0196
BOTTOM_PNL_BADGE_MIN_WIDTH_NORM = 0.166
BOTTOM_PNL_BADGE_TEXT_WIDTH_PAD_NORM = 0.012
BOTTOM_PNL_BADGE_MIN_FONT = 16
BOTTOM_PNL_BADGE_MAX_FONT = 28
BOTTOM_PNL_BADGE_EXPORT_MIN_FONT = 33
BOTTOM_PNL_BADGE_EXPORT_MAX_FONT = 41
BOTTOM_PNL_BADGE_PREVIEW_FONT_SCALE = 0.032
BOTTOM_PNL_BADGE_EXPORT_FONT_SCALE = 0.0412
BOTTOM_PNL_BADGE_LETTER_SPACING = 0
BOTTOM_PNL_BADGE_NEG_BG = "#502826"
BOTTOM_PNL_BADGE_NEG_TEXT = "#eb6565"
BOTTOM_PNL_BADGE_POS_BG = "#173a63"
BOTTOM_PNL_BADGE_POS_TEXT = "#8ec8ff"
BOTTOM_PNL_BADGE_HIDE_CENTER_LABEL = True
BOTTOM_PNL_BADGE_CLEAR_WIDTH_NORM = 0.20
BOTTOM_PNL_BADGE_CLEAR_TOP_NORM = 0.968
BOTTOM_PNL_BADGE_CLEAR_BOTTOM_NORM = 1.0
BOTTOM_PNL_BADGE_TEXT_Y_OFFSET = -1
BOTTOM_PNL_BADGE_ALIGN_TO_NAV_TEXT = True
BOTTOM_PNL_BADGE_DEFAULT_ENABLED = True
REMOVE_SOURCE_WHITE_CURSOR_ARTIFACTS = True
WHITE_CURSOR_MIN_BRIGHTNESS = 185
WHITE_CURSOR_MAX_CHANNEL_SPREAD = 48
WHITE_CURSOR_MIN_LINE_RATIO = 0.015
WHITE_CURSOR_MIN_LINE_PX = 30
WHITE_CURSOR_TITLE_PROTECT_RATIO = 0.12
WHITE_CURSOR_MAX_THICKNESS_PX = 8
BOTTOM_NAV_REMOVE_SELECTED_BG = False
BOTTOM_NAV_SELECTED_BG_X1_NORM = 0.22
BOTTOM_NAV_SELECTED_BG_X2_NORM = 0.40
BOTTOM_NAV_SELECTED_BG_Y1_NORM = 0.907
BOTTOM_NAV_SELECTED_BG_Y2_NORM = 0.943
CURRENT_PRICE_NOT_PROVIDED = object()
VISUAL_STYLE_PRESETS = {
    "MT5 原版": {
        "buy_color": DEFAULT_BUY_COLOR,
        "sell_color": DEFAULT_SELL_COLOR,
        "profit_color": DEFAULT_BUY_COLOR,
        "loss_color": DEFAULT_SELL_COLOR,
        "line_dash": LINE_DASH,
        "export_line_dash": EXPORT_LINE_DASH,
        "line_thickness": LINE_THICKNESS,
        "export_line_thickness": EXPORT_LINE_THICKNESS,
        "preview_font_scale": PREVIEW_FONT_SCALE,
        "export_font_scale": EXPORT_FONT_SCALE,
    },
    "MT5 深色": {
        "buy_color": "#1f5fae",
        "sell_color": "#8f1818",
        "profit_color": "#1f5fae",
        "loss_color": "#b00000",
        "line_dash": (13, 8),
        "export_line_dash": (13, 8),
        "line_thickness": 4,
        "export_line_thickness": 4,
        "preview_font_scale": PREVIEW_FONT_SCALE,
        "export_font_scale": EXPORT_FONT_SCALE,
    },
    "粗线清晰": {
        "buy_color": "#236ec7",
        "sell_color": "#a21c1c",
        "profit_color": "#236ec7",
        "loss_color": "#d60000",
        "line_dash": (14, 8),
        "export_line_dash": (14, 8),
        "line_thickness": 4,
        "export_line_thickness": 4,
        "preview_font_scale": PREVIEW_FONT_SCALE,
        "export_font_scale": EXPORT_FONT_SCALE,
    },
}
# Portable font lookup: optional custom directory, then local fonts.
_SOURCE_PARENT = os.path.dirname(os.path.abspath(__file__))
_FONT_DIRS = (os.environ.get("MT5_FONT_DIR"), os.path.join(_SOURCE_PARENT, "fonts"))
FONT_DIR = next((folder for folder in _FONT_DIRS if folder and
                 all(os.path.isfile(os.path.join(folder, f"Roboto-{weight}.ttf"))
                     for weight in ("Regular", "Bold"))), os.path.join(_SOURCE_PARENT, "fonts"))
ROBOTO_REGULAR = os.path.join(FONT_DIR, "Roboto-Regular.ttf")
ROBOTO_BOLD = os.path.join(FONT_DIR, "Roboto-Bold.ttf")
_HAS_ROBOTO = os.path.isfile(ROBOTO_REGULAR) and os.path.isfile(ROBOTO_BOLD)
if not _HAS_ROBOTO:
    _SYS_FONTS = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
    ROBOTO_REGULAR = os.path.join(_SYS_FONTS, "arial.ttf")
    ROBOTO_BOLD = os.path.join(_SYS_FONTS, "arialbd.ttf")
ROBOTO_COND_BOLD = os.path.join(FONT_DIR, "RobotoCondensed-Bold.ttf")
ROBOTO_COND_REGULAR = os.path.join(FONT_DIR, "RobotoCondensed-Regular.ttf")
AVENIR_COND_DEMIBOLD = os.path.join(FONT_DIR, "Avenir-Condensed-DemiBold.ttf")
ORDER_LABEL_FONT_PATH = ROBOTO_REGULAR
ORDER_LABEL_FALLBACK_FONT_PATH = ROBOTO_REGULAR
ORDER_LABEL_PREVIEW_FONT_FAMILY = "Roboto" if _HAS_ROBOTO else "Arial"
ORDER_LABEL_PREVIEW_FONT_WEIGHT = "normal"
ORDER_PRICE_TAG_DEFAULT_ENABLED = True
ORDER_PRICE_TAG_ENABLED = True
ORDER_PRICE_TAG_LEFT_NORM = 0.849
# MT5 places the order-price tag in the price-axis area, immediately to the
# right of the chart's white separator. It must never be shifted back inside
# the chart merely because the tag is close to the screen edge.
# The detected separator denotes the first pixel of MT5's 3 px white stroke.
# Put the tag border directly after that stroke: x = separator + 3.
ORDER_PRICE_TAG_AXIS_GAP_PX = 3
ORDER_PRICE_TAG_WIDTH_NORM = 0.1185
ORDER_PRICE_TAG_HEIGHT_NORM = 0.01875
ORDER_PRICE_TAG_BORDER_PX_NORM = 0.00185
ORDER_PRICE_TAG_FONT_SCALE = 0.0315
ORDER_PRICE_TAG_TEXT_X_PAD_NORM = 0.012
ORDER_PRICE_TAG_TEXT_Y_OFFSET_NORM = -0.001

# MT5 TP/SL edit-mode horizontal lines.  Sampled from
# reference frame:
#   TP RGB median = (56,168,75)  -> #38a84b
#   SL RGB median = (236,112,21) -> #ec7015
# Geometry at 1080x2400: 3px solid line, 45px right-side price tag,
# ~30px hollow drag handle centered on the price line, label text above line.
TAKE_PROFIT_COLOR = "#38a84b"
STOP_LOSS_COLOR = "#ec7015"
# Native MT5 TP/SL edit objects are continuous solid lines.  Only market and
# pending order objects use the rectangular dash renderer.
TP_SL_LINE_STYLE = "solid"
TP_SL_LINE_THICKNESS = 3
TP_SL_LABEL_FONT_SCALE = 0.041
TP_SL_LABEL_X_PAD_PX = 13
TP_SL_LABEL_GAP_PX = 9
TP_SL_HANDLE_RADIUS_PX = 15
TP_SL_HANDLE_STROKE_PX = 4
TP_SL_HANDLE_TEXT_GAP_PX = 11
# MT5 keeps the TP/SL drag ring on a fixed middle guide.  The text is drawn
# first and the ring is then drawn over it when necessary; moving the ring to
# avoid a long profit string produces the visibly wrong right-shifted label.
# Measured from reference frame at approximately x=456 on a
# 912px chart span.
TP_SL_HANDLE_CENTER_NORM = 0.50
BOTTOM_PNL_BADGE_FONT_PATH = AVENIR_COND_DEMIBOLD
QUOTE_BLUE_HSV_LOW = (90, 80, 80)
QUOTE_BLUE_HSV_HIGH = (125, 255, 255)
CURRENT_PRICE_GREEN_HSV_LOW = (72, 35, 45)
CURRENT_PRICE_GREEN_HSV_HIGH = (99, 255, 255)
MIN_RECOGNIZED_MARKET_PRICE = 100.0
SYMBOL_PRESETS = {
    "XAUUSD": {
        "calc_mode": "合约量",
        "contract_size": "100",
        "tick_size": "0.01",
        "tick_value": "1",
        "currency": "USD",
        "price_min": "1500",
        "price_max": "5000",
        "price_anchor": "2500",
        "price_step_hint": "0.01",
        "note": "黄金常见规格：1手=100盎司；价格动1.00，0.01手约1 USD，0.05手约5 USD，1手约100 USD。",
    },
    "BTCUSD": {
        "calc_mode": "合约量",
        "contract_size": "1",
        "tick_size": "0.1",
        "tick_value": "0.1",
        "currency": "USD",
        "price_min": "10000",
        "price_max": "200000",
        "price_anchor": "60000",
        "price_step_hint": "0.1",
        "note": "Exness BTCUSD：1手=1 BTC；价格动1.00，1手约1 USD；pip size 0.1。",
    },
    "NAS100": {
        "calc_mode": "合约量",
        "contract_size": "100",
        "tick_size": "0.1",
        "tick_value": "10",
        "currency": "USD",
        "price_min": "5000",
        "price_max": "50000",
        "price_anchor": "20000",
        "price_step_hint": "0.1",
        "note": "默认使用 Exness USTEC_x100 / NAS100_x100：1手=100 contracts；指数动1.00，1手约100 USD；pip size 0.1。",
    },
    "NAS100_X100": {
        "calc_mode": "合约量",
        "contract_size": "100",
        "tick_size": "0.1",
        "tick_value": "10",
        "currency": "USD",
        "price_min": "5000",
        "price_max": "50000",
        "price_anchor": "20000",
        "price_step_hint": "0.1",
        "note": "Exness USTEC_x100：1手=100 contracts；指数动1.00，1手约100 USD；pip size 0.1。",
    },
    "SP500": {
        "calc_mode": "合约量",
        "contract_size": "100",
        "tick_size": "0.1",
        "tick_value": "10",
        "currency": "USD",
        "price_min": "3000",
        "price_max": "12000",
        "price_anchor": "5000",
        "price_step_hint": "0.1",
        "note": "SP500 默认使用 Exness US500_x100：1手=100 contracts；指数动1.00，1手约100 USD；pip size 0.1。",
    },
    "SP500_X100": {
        "calc_mode": "合约量",
        "contract_size": "100",
        "tick_size": "0.1",
        "tick_value": "10",
        "currency": "USD",
        "price_min": "3000",
        "price_max": "12000",
        "price_anchor": "5000",
        "price_step_hint": "0.1",
        "note": "Exness US500_x100：1手=100 contracts；指数动1.00，1手约100 USD；pip size 0.1。",
    },
}
SYMBOL_ALIASES = {
    "XAU": "XAUUSD",
    "XAUUSD": "XAUUSD",
    "GOLD": "XAUUSD",
    "BTC": "BTCUSD",
    "BTCUSD": "BTCUSD",
    "BTCUSDC": "BTCUSD",
    "BTCUSDT": "BTCUSD",
    "NAS": "NAS100",
    "NAS100": "NAS100",
    "NASDAQ": "NAS100",
    "US100": "NAS100",
    "USTEC": "NAS100",
    "USTECX100": "NAS100_X100",
    "NAS100X100": "NAS100_X100",
    "US100X100": "NAS100_X100",
    "SP": "SP500",
    "SP500": "SP500",
    "SPX": "SP500",
    "SPX500": "SP500",
    "US500": "SP500",
    "USA500": "SP500",
    "US500X100": "SP500_X100",
    "SP500X100": "SP500_X100",
    "SPX500X100": "SP500_X100",
}
