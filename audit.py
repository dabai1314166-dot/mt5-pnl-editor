"""Bounded-memory checks on the actual draw plan and saved container."""
import json
import math
from pathlib import Path
import subprocess


class ExportAudit:
    def __init__(self, size, fps, expected):
        self.size = tuple(size)
        self.fps = fps
        self.expected = expected
        self.counts = {}
        self.events = []
        self.frames = self.visible = self.badges = self.tags = 0
        self.previous = {}
        self.quotes = {}
        self.estimated = []

    def flag(self, code, frame, detail=""):
        self.counts[code] = self.counts.get(code, 0) + 1
        if len(self.events) < 200:
            self.events.append(dict(frame=frame, seconds=round(frame/self.fps, 4), code=code, detail=detail))

    def check(self, index, top, bottom, items, ys, boxes, active, progress, badge, source):
        self.frames += 1
        self.visible += bool(items)
        self.badges += badge is not None
        self.tags += len(boxes)
        if active:
            if "价格轴" in source and len(self.estimated)<200:
                self.estimated.append(index)
            self.quotes[source] = self.quotes.get(source, 0) + 1
        for _, y1, _, y2, *_ in boxes:
            if y1 < top or y2 > bottom:
                self.flag("价格框越界", index)
        for item, y in zip(items, ys):
            if not top < y < bottom:
                self.flag("线越界", index, item.item_id)
            last = self.previous.get(item.item_id)
            if last and last[0] == index-1 and abs(last[1]-y) > (bottom-top)*.15:
                self.flag("大幅位移待核对缩放", index, item.item_id)
            self.previous[item.item_id] = index, y
        total = 0.
        for item in active:
            if item.is_pending_at_progress(progress):
                continue
            amount = item.calculated_profit(progress)
            price = item.current_price_value(progress)
            entry = item.order_price()
            if amount is None or price is None or entry is None:
                self.flag("缺少计算数据", index, item.item_id)
                continue
            if not math.isfinite(amount) or amount * (price-entry) * (-1 if item.side=="SELL" else 1) < 0:
                self.flag("盈亏方向", index, item.item_id)
            total += amount
        if badge is not None and abs(total-badge) > .005:
            self.flag("合计不符", index)

    def save(self, video, original, cancelled=False):
        from export import ffprobe_executable, source_has_audio_stream
        report = dict(size=self.size, fps=self.fps, expected=self.expected, rendered=self.frames,
                      visible_frames=self.visible, badge_frames=self.badges, tags=self.tags,
                      quotes=self.quotes, estimated_frames=self.estimated, cancelled=cancelled, counts=self.counts, events=self.events)
        if not cancelled and self.frames != self.expected:
            self.flag("写入帧数不符", self.frames)
        tool = ffprobe_executable()
        if tool:
            result = subprocess.run([tool, "-v", "error", "-show_entries",
                "stream=codec_type,codec_name,width,height,nb_frames,duration", "-of", "json", str(video)],
                capture_output=True, timeout=20, check=True, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            streams = json.loads(result.stdout)["streams"]
            report["streams"] = streams
            stream = next((s for s in streams if s["codec_type"]=="video"), {})
            if (stream.get("width"),stream.get("height")) != self.size:
                self.flag("输出尺寸", self.frames)
            if stream.get("nb_frames","").isdigit() and int(stream["nb_frames"]) != self.frames:
                self.flag("封装帧数", self.frames)
            if not any(s["codec_type"]=="audio" for s in streams) and source_has_audio_stream(original):
                self.flag("缺少音轨", self.frames)
        else:
            self.flag("缺少ffprobe", self.frames)
        output = Path(str(video)+".audit.json")
        if output.is_symlink() or output.resolve() == Path(original).resolve():
            raise ValueError("报告路径冲突")
        import tempfile
        with tempfile.NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", delete=False) as file:
            json.dump(report,file,ensure_ascii=False,indent=2)
        Path(file.name).replace(output)
        return output
