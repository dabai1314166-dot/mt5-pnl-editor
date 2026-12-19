# MT5 视频浮盈编辑器 · MetaTrader 5 P&L Overlay

把 MT5 手机行情录屏做成交易复盘视频。双击 K 线图放置模拟订单，编辑器识别右侧报价，计算每笔浮盈浮亏和持仓合计，再将开仓线、价格标签和原声一起导出为 MP4。

**Windows · Python 3.13 · 中文桌面界面**　｜　[下载源码 ZIP](https://github.com/dabai1314166-dot/mt5-pnl-editor/archive/refs/heads/main.zip) · [中文手册](使用指南.md) · [English guide](README.en.md) · [测试与维护](测试与维护.md)

![模拟计算示意：黄金 BUY 0.05 手，价格从 4000.00 到 4001.25，浮盈 6.25 美元](examples/replay.svg)

*示意图使用虚构报价，不是软件截图或成交记录。工具离线处理视频，不登录账户、不发送交易指令。分享成片时请明确标注“模拟复盘”。*

**English:** A Windows desktop editor for MetaTrader 5 screen recordings. Track on-screen quotes with OCR, annotate simulated BUY/SELL orders and floating P&L, and export a trade replay with audio. Built with Python, Tkinter, OpenCV, RapidOCR and FFmpeg.

## 可以做什么

| 场景 | 操作与结果 |
| --- | --- |
| 复盘一段行情 | 识别品种、右侧价格标签和刻度；支持手动校正与报价关键帧 |
| 对比多笔订单 | 分别设置 BUY / SELL、手数、价格、起止时间，查看单笔与底部合计 |
| 演示挂单 | BUY / SELL 限价单触价后切换为开仓线；止盈止损线绘制函数见 [overlay.py](overlay.py)，桌面界面暂无独立设置项 |
| 寻找区间高低点 | “自动区间开平仓”使用区间内的后续价格，只适合事后回看 |
| 检查成片 | 保存布局 JSON，导出 MP4，按 `.audit.json` 的帧号核对估算报价和异常位移 |

## 第一次运行

1. 安装 [Windows 64 位 Python 3.13](https://www.python.org/downloads/windows/)，保留 Tcl/Tk、pip 和 Python 启动器。
2. 解压 ZIP，在包含 `requirements.txt` 的文件夹打开 PowerShell，逐行运行：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples\check_pnl.py
.\.venv\Scripts\python.exe mt5_video_overlay_editor.py
```

第三行会用虚构报价检查六个 BUY / SELL 金额，不需要录屏。以后可直接双击 `启动浮盈工具.cmd`。仓库发布的是源码，不含 EXE、字体和真实录像。

- **字体：** 按[手册第 1.4 节](使用指南.md)准备 Roboto Regular 和 Bold，放进项目的 `fonts` 目录。缺少字体会影响数字识别和文字宽度。
- **声音：** 建议安装 [FFmpeg](https://ffmpeg.org/download.html)，将含有 `ffmpeg`、`ffplay`、`ffprobe` 的目录加入 Path。三者分别用于导出、预览和检查音轨。
- **显卡：** 默认安装 CPU 版 OCR。CUDA 识别与 NVENC 编码是两项独立的可选功能。

## 先导出 5 秒

推荐 **1080 × 2400 竖屏**、恒定帧率（例如 15 fps）。保留品种、图表白框、右侧完整价格轴和底部导航。其他分辨率、裁切和快速变焦都可能影响定位。

1. 导入视频，暂停在报价清晰的一帧。点“自动识别当前画面”，核对品种和绿色报价。
2. 选方向和手数，在图表内部双击放线，拖动微调。需要准确价格时，在高级设置里填“下单价”。
3. 将导出范围设为 0–5 秒，点“导出 MP4”并另取文件名。对照原片检查首帧、触价帧和末帧的金额、位置与声音。长录屏可先扫描报价关键帧。

## 金额怎么算

合约量模式下，BUY 用 **Bid − 开仓价**，SELL 用 **开仓价 − Ask**，再乘手数与每手合约量。只有单一绿标时，两边使用同一参考价，无法还原真实点差。

| 内置品种 | 默认每手合约量 | 1 手价格变动 1.00 的模拟金额 |
| --- | ---: | ---: |
| XAUUSD 黄金 | 100 | 100 USD |
| BTCUSD 比特币 | 1 | 1 USD |
| SP500 / US500、NAS100 / USTEC | 100（×100 模板） | 100 USD |

**示例：** [模拟脚本](examples/check_pnl.py)中，黄金 BUY 0.05 手，开仓价 4000.00，Bid 4001.25，结果为 `(4001.25 − 4000.00) × 0.05 × 100 = +6.25 USD`。同一时刻 Ask 为 4001.45，若改为 SELL，结果为 −7.25 USD。

模板不是统一券商规格。请按实际合约量、点值和结算币种校准。OCR 可能误读小数位，模拟结果也未必包含手续费、隔夜费和滑点。

## 遇到问题

- **金额不对：** 先核对品种、合约量、下单价和 Bid/Ask，再查估算帧。不要用手数直接代替仓位金额。
- **开仓线不见了：** 检查起止时间、是否已经触价，以及开仓价是否仍在可见价格轴内。出屏时隐藏线条是预期行为。
- **报告问题：** [提交 Issue](https://github.com/dabai1314166-dot/mt5-pnl-editor/issues) 时请写明分辨率、帧率、主题和复现步骤。布局和报告可能包含本地路径，请先脱敏。不要发布账户截图或个人信息。

这是独立的视频标注工具，与 MetaQuotes 及券商无隶属关系。
