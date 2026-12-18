import cv2
import numpy as np

from core.config import ROOT, load_settings
from modules.mask_generator import generate, red_masks
from modules.mask_validator import box_interior, within_mask_limits
from modules.red_overlay_detector import Box, RedResult
from modules.telemetry_classifier import TelemetryResult
from modules.text_detector import TextDetection

SETTINGS = load_settings(ROOT / "config.yaml")


def test_color_seed_local_and_dilation_bounded():
    white = np.zeros((720, 1280), np.uint8)
    cv2.line(white, (841, 366), (852, 366), 255, 2)
    white[70:90, 30:50] = 255
    item = TextDetection("电压 12V", [[835, 355], [880, 355], [880, 377], [835, 377]], 0.95)
    result = generate(white, white * 0, TelemetryResult([[item]]), RedResult(), SETTINGS["mask"])
    mask = result.final
    assert mask.shape == white.shape
    assert mask[366, 845] == 255
    assert mask[80, 35] == 0
    assert mask[374, 870] == 0
    assert not np.any(result.edges)
    assert np.array_equal(mask, result.text)


def test_automatic_limit_rejects_large_or_box_interior():
    mask = np.zeros((500, 550), np.uint8)
    quality, config = SETTINGS["quality"], SETTINGS["mask"]
    assert within_mask_limits(mask.shape, mask, [], quality, config)
    mask[50:100, 50:100] = 255
    assert within_mask_limits(mask.shape, mask, [], quality, config)
    assert not within_mask_limits(mask.shape, mask, [Box((30, 30, 120, 120), .99, 2)], quality, config)
    mask[100:390, 50:150] = 255
    assert not within_mask_limits(mask.shape, mask, [], quality, config)


def test_red_label_polygon_does_not_cover_scene_inside_box():
    red = np.zeros((180, 240), np.uint8)
    red[35:48, 50:65] = 255
    red[76:90, 50:65] = 255
    box = Box((32, 48, 128, 150), .99, 4)
    label = TextDetection("fire 0.8", [[36, 30], [95, 30], [95, 105], [36, 105]], .99)
    _, labels = red_masks(red, RedResult(boxes=[box], labels=[label]), SETTINGS["mask"])
    assert labels[41, 56] == 255
    assert not labels[box_interior(box, SETTINGS["mask"])].any()
