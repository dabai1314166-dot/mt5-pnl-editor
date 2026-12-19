# MT5 P&L Editor for Windows

[中文首页](README.md) · [Illustrated calculation](examples/replay.svg) · [Source ZIP](https://github.com/dabai1314166-dot/mt5-pnl-editor/archive/refs/heads/main.zip)

Annotate an existing MetaTrader 5 mobile screen recording with simulated positions, price tags and floating profit or loss. The editor works locally and has a **Chinese interface**. It does not connect to a trading account, stream live prices or execute trades. Label shared videos as simulations.

## Install

Use 64-bit Python 3.13 for Windows with Tcl/Tk and pip. Extract the ZIP and open PowerShell in the folder with `requirements.txt`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples\check_pnl.py
.\.venv\Scripts\python.exe mt5_video_overlay_editor.py
```

- For digit recognition, place [Roboto Regular and Bold](https://github.com/googlefonts/roboto-2/tree/main/src/hinted) in `fonts` as `Roboto-Regular.ttf` and `Roboto-Bold.ttf`. Alternatively set `MT5_FONT_DIR`. The fallback font changes text metrics.
- Install [FFmpeg](https://ffmpeg.org/download.html) and put ffmpeg, ffplay and ffprobe on PATH for audio export, playback and inspection. The dependency list targets CPU inference. CUDA inference and NVENC encoding are optional and independent.

## First replay

1. Choose **导入视频** (Import). Start with a portrait 1080 × 2400 clip at a constant frame rate. Keep the chart borders, full price scale and bottom navigation visible.
2. Pause where the quote is legible. Use **自动识别当前画面** (Detect current frame) and check the symbol and right-hand quote. OCR is sensitive to compression, changes in scale and missing decimal digits.
3. Select BUY or SELL and enter the lot size (**手数**). Double-click inside the chart to place a line. Drag to adjust or enter a price under **下单价**. Each line has independent start and end times relative to the source.
4. A BUY limit triggers when Ask reaches or falls below the limit. A SELL limit triggers when Bid reaches or exceeds it. A position outside the visible scale can still count toward the total. **自动区间开平仓** uses future extrema in the selected interval; it is for retrospective illustration only.
5. Set the export range to 0–5 seconds and choose **导出 MP4**. Use a new filename. Compare the result with the original, including the audio track, then review estimated frames in the adjacent `.audit.json` before exporting a longer section.

## Check the numbers

In contract mode, BUY uses (Bid − entry) × lots × contract size. SELL uses (entry − Ask) × lots × contract size. A single on-screen quote substitutes for both sides when no spread is available. The [example](examples/check_pnl.py) checks six results using fictional quotes, including +6.25 USD for BUY and −7.25 USD for SELL at the final quote.

Defaults: XAUUSD 100, BTCUSD 1, NAS100 and SP500 100 (×100 variants). Verify symbol specifications, tick value and currency with your own broker before interpreting results. Fees, financing and execution costs can differ.

For bug reports, include the video dimensions, frame rate and reproduction steps. Remove account information and local paths from any layout, log or audit data before posting. This is an independent video editor, not an official MetaTrader product.
