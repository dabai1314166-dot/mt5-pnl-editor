"""Read digits from the upper half of a green MT5 quote marker only."""
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from settings import ROBOTO_REGULAR, ROBOTO_BOLD


def _glyph(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return cv2.resize(mask[y:y+h, x:x+w], (16, 24), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def _templates():
    samples, labels = [], []
    for path in (ROBOTO_REGULAR, ROBOTO_BOLD):
        for size in (26, 32, 36, 42):
            try:
                font = ImageFont.truetype(path, size)
            except OSError:
                continue
            for digit in "0123456789":
                im = Image.new('L', (70, 70))
                ImageDraw.Draw(im).text((4, 4), digit, font=font, fill=255)
                for t in (70, 145):
                    samples.append(_glyph((np.array(im) > t).astype('uint8') * 255))
                    labels.append(digit)
    return np.array(samples, dtype=np.float32), labels


def read_marker(frame, box):
    if box is None:
        return None
    x, y, w, h, _ = box
    if h < frame.shape[0]*.025 and w >= h*3:
        h *= 2  # Price only, no countdown row.
    # Red channel separates white text from teal even with compressed chroma.
    roi = frame[y:y+round(h*.49), x:x+w, 2]
    if not roi.size or h < 30:
        return None
    templates, labels = _templates()
    if not labels:
        return None
    for threshold in (125, 155, 105):
        mask = cv2.threshold(roi, threshold, 255, cv2.THRESH_BINARY)[1]
        boxes = sorted(cv2.connectedComponentsWithStats(mask, 8)[2][1:].tolist())
        digits = []
        decimal = None
        for left, top, width, height, area in boxes:
            if .02*h <= height < .10*h and .02*h <= width < .10*h and top > h*.27:
                decimal = len(digits)
            if not (.21*h <= height <= .42*h and .052*h <= width <= .29*h):
                continue
            glyph = _glyph(mask[top:top+height, left:left+width])
            scores = np.mean(np.abs(templates - glyph), axis=(1, 2))
            best = int(scores.argmin())
            if scores[best] > 65:
                break
            digits.append(labels[best])
        else:
            if decimal and 3 <= decimal <= 7 and len(digits) - decimal in (1, 2, 3):
                return float(''.join(digits[:decimal]) + '.' + ''.join(digits[decimal:]))
    return None

def marker_center(box, image_height):
    _, y, width, height, _ = box
    single = height < image_height*.025 and width >= height*3
    return y + height * (.5 if single else .25)


def green_line_y(frame, top, bottom, right):
    """Fallback for edge frames where the chart still shows the horizontal Bid."""
    from settings import CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH
    roi = frame[top:bottom, :right]
    if not roi.size:
        return None
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV),
                       CURRENT_PRICE_GREEN_HSV_LOW, CURRENT_PRICE_GREEN_HSV_HIGH)
    rows = np.flatnonzero(np.count_nonzero(mask, axis=1) >= right*.45)
    if not len(rows) or rows[-1]-rows[0] > max(5, frame.shape[0]*.003):
        return None
    return top + float(np.mean(rows))
