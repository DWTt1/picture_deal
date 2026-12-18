from dataclasses import dataclass, field
import re
import unicodedata

import cv2
import numpy as np

from modules.text_detector import color_fraction

DATE = re.compile(r"(?<!\d)(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])(?!\d)")
TIME = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!\d)")
WEEK = re.compile(r"(?:星期|周)[一二三四五六日天]")
PARAMETER = re.compile(r"[-+]?\d+(?:\.\d+)?\s*(?:mV|V|伏|摄氏度|°?C|℃|%|天|小时|h|分钟|min|dBm|dB|格)(?![A-Za-z])", re.I)
NUMBER = re.compile(r"\d")
STATE = re.compile(r"[:：]\s*(?:正常|开启|关闭|是|否|进行中|未开启|充电中|浮充中)\s*$")
JOINED_TIMESTAMP = re.compile(
    r"((?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2})(?=(?:[01]\d|2[0-3]):)"
)
DEFAULT_KEYWORDS = ("电压", "工作温度", "电量", "浮充", "充电", "工作时长", "信号强度")
DEFAULT_STANDALONE_KEYWORDS = ("工作温度", "工作时长", "信号强度")


@dataclass
class TelemetryResult:
    groups: list = field(default_factory=list)

    @property
    def accepted(self):
        return [item for group in self.groups for item in group]


def white_pixels(image, settings):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    bright = cv2.inRange(hsv, (0, 0, settings["white_min_value"]),
                         (180, settings["white_max_saturation"], 255))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    local_dark = cv2.erode(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contrast = cv2.compare(cv2.subtract(gray, local_dark),
                           settings["min_local_contrast"], cv2.CMP_GE)
    return cv2.bitwise_and(bright, contrast)


def semantics(text, keywords):
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"(?<=\d)\s*([/:.\-])\s*(?=\d)", r"\1", text)
    text = JOINED_TIMESTAMP.sub(r"\1 ", text)
    keyword = next((word for word in keywords if word in text), None)
    date, time, week, unit = (bool(pattern.search(text)) for pattern in (DATE, TIME, WEEK, PARAMETER))
    return keyword, bool(keyword and (NUMBER.search(text) or STATE.search(text))), date, time, week, unit


def related(first, second, settings):
    x, y, w, h = first.bounds
    ox, oy, ow, oh = second.bounds
    height = max(h, oh)
    if height > min(h, oh) * settings["max_height_ratio"]:
        return False
    y_gap = max(y, oy) - min(y + h, oy + oh)
    x_gap = max(x, ox) - min(x + w, ox + ow)
    same_line = (abs((y + h / 2) - (oy + oh / 2)) < 0.55 * height
                 and -0.20 * height <= x_gap <= settings["inline_gap_in_heights"] * height)
    aligned = min(abs(x - ox), abs(x + w - ox - ow)) <= settings["align_in_heights"] * height
    stacked = -0.15 * height <= y_gap <= settings["row_gap_in_heights"] * height and aligned
    return same_line or stacked


def classify(detections, white, settings, threshold):
    result = TelemetryResult()
    vocabulary = settings.get("keywords", DEFAULT_KEYWORDS)
    standalone = settings.get("standalone_keywords", DEFAULT_STANDALONE_KEYWORDS)
    candidates = []
    for item in detections:
        fields = semantics(item.text, vocabulary)
        fraction = color_fraction(white, item.polygon)
        verified = (settings["min_white_fraction"] <= fraction <= settings["max_white_fraction"]
                    and item.confidence >= threshold)
        if any(fields) and verified:
            candidates.append((item, fields))

    groups = []
    while candidates:
        group = [candidates.pop(0)]
        for item, _ in group:
            if settings["use_spatial_grouping"]:
                neighbors = [pair for pair in candidates if related(item, pair[0], settings)]
                neighbor_ids = {id(pair[0]) for pair in neighbors}
                candidates = [pair for pair in candidates if id(pair[0]) not in neighbor_ids]
                group.extend(neighbors)
        keywords = {keyword for item, _ in group for keyword in vocabulary
                    if keyword in item.text}
        has_strong_keyword = any(fields[1] for _, fields in group)
        has_date = any(fields[2] for _, fields in group)
        has_time = any(fields[3] for _, fields in group)
        has_week = any(fields[4] for _, fields in group)
        anchored = (len(keywords) >= 2 or has_strong_keyword and (
            bool(keywords.intersection(standalone)) or has_date and has_time
        ))
        timestamp_group = has_date and has_time and has_week
        accepted = []
        for item, fields in group:
            keyword, strong, date, time, week, unit = fields
            reliable = (anchored and (keyword or strong or date or time or week or unit)
                        or timestamp_group and (date or time or week))
            if reliable:
                accepted.append(item)
        if accepted:
            groups.append(accepted)
    result.groups = groups
    return result
