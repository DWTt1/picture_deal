import cv2
import numpy as np

from core.config import ROOT, load_settings
from modules.telemetry_classifier import classify, semantics
from modules.text_detector import TextDetection


def detected(text, x, y, confidence=0.9):
    return TextDetection(text, [[x, y], [x + 115, y], [x + 115, y + 22], [x, y + 22]],
                         confidence)


def test_semantics():
    assert semantics("２０２５/１２/１１  14:26 星期四", [])[2:5] == (True, True, True)
    assert semantics("2025-12-1114:26:08星期四", [])[2:5] == (True, True, True)
    assert semantics("信号强度：-75dBm", ["信号强度"])[:2] == ("信号强度", True)
    assert semantics("电站入口 30m", []) == (None, False, False, False, False, False)


def test_groups_anywhere_and_preserves_natural_text():
    cfg = load_settings(ROOT / "config.yaml")["telemetry"]
    words = [detected("2025-12-11", 730, 365), detected("14:26:09", 730, 399),
             detected("工作温度 30.8C", 730, 432), detected("森林防火", 150, 70),
             detected("2025-12-11", 410, 300), detected("电量 20%", 520, 550, 0.15)]
    white = np.zeros((720, 1280), np.uint8)
    for word in words[:-1]:
        x, y, _, _ = word.bounds
        cv2.putText(white, "BRIGHT", (x, y + 20), cv2.FONT_HERSHEY_SIMPLEX, .55, 255, 2)
    result = classify(words, white, cfg, 0.5)
    assert result.groups == [words[:3]]


def test_generic_telemetry_parameter_without_context_is_ignored():
    cfg = load_settings(ROOT / "config.yaml")["telemetry"]
    item = detected("电压：12.8V", 30, 65)
    white = np.zeros((200, 400), np.uint8)
    cv2.putText(white, "12.8V", (32, 85), cv2.FONT_HERSHEY_SIMPLEX, .6, 255, 2)
    result = classify([item], white, cfg, 0.50)
    assert not result.accepted
