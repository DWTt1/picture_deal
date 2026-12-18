import cv2
import numpy as np
import pytest

from core.config import ROOT, load_settings
from modules.mask_generator import generate
from modules.mask_validator import box_interior, within_mask_limits
from modules.red_overlay_detector import Box, detect, labelled_boxes, matches, red_pixels
from modules.telemetry_classifier import TelemetryResult
from modules.text_detector import TextDetection

SETTINGS = load_settings(ROOT / "config.yaml")


@pytest.mark.parametrize("width,height,thickness", [(1280, 720, 2), (1920, 1080, 3),
    (2560, 1440, 4), (3840, 2160, 7)])
def test_partial_box_preserves_interior_and_red_objects(width, height, thickness):
    image = np.zeros((height, width, 3), np.uint8)
    x1, y1, x2, y2 = width // 4, height // 3, 3 * width // 4, 2 * height // 3
    red = (5, 20, 245)
    cv2.rectangle(image, (x1, y1), (x2, y2), red, thickness, cv2.LINE_AA)
    cv2.rectangle(image, (width // 2 - 40, y2 - 10), (width // 2 + 40, y2 + 10), 0, -1)
    cv2.circle(image, (width // 2, height // 2), 36, red, -1)
    cv2.ellipse(image, (width // 7, height // 4), (33, 42), 11, 0, 360, red, -1)
    candidate = red_pixels(image, SETTINGS["red_overlay"])
    result = detect(candidate, [], SETTINGS["red_overlay"])
    assert len(result.boxes) == 1
    assert max(abs(a - b) for a, b in zip(result.boxes[0].xyxy, (x1, y1, x2, y2))) <= 3
    mask = generate(candidate * 0, candidate, TelemetryResult(), result, SETTINGS["mask"]).final
    assert np.count_nonzero(mask[y1 + 16:y2 - 16, x1 + 16:x2 - 16]) == 0
    assert mask[height // 4, width // 7] == 0
    assert mask[y1, width // 2] == 255
    assert mask[y2, width // 2] == 0


def test_filled_red_rectangle_and_unassociated_label():
    image = np.zeros((400, 650, 3), np.uint8)
    cv2.rectangle(image, (70, 60), (360, 270), (4, 9, 230), -1)
    cv2.putText(image, "Fire 0.8", (440, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (4, 9, 230), 2)
    word = TextDetection("fire 0.8", [[436, 168], [532, 168], [532, 193], [436, 193]], .93)
    result = detect(red_pixels(image, SETTINGS["red_overlay"]), [word], SETTINGS["red_overlay"])
    assert not result.boxes
    assert not result.labels


@pytest.mark.parametrize("height", [42, 66])
def test_box_with_category_text_joined_to_top_edge(height):
    red = np.zeros((1200, 1600), np.uint8)
    x, y, right, bottom = 430, 565, 534, 565 + height
    cv2.rectangle(red, (x, y), (right, bottom), 255, 6)
    cv2.rectangle(red, (x + 3, y - 14), (right - 3, y), 255, -1)
    cv2.putText(red, "Fire 0.53", (x + 70, y - 8), cv2.FONT_HERSHEY_SIMPLEX, .65, 255, 3)
    word = TextDetection("fire 0.53", [[x - 3, y - 45], [x + 195, y - 45],
                                       [x + 195, y + 12], [x - 3, y + 12]], .99)
    result = detect(red, [word], SETTINGS["red_overlay"])
    assert len(result.boxes) == 1
    assert max(abs(a - b) for a, b in zip(result.boxes[0].xyxy, (x, y, right, bottom))) <= 2
    assert result.labels == [word]
    mask = generate(red * 0, red, TelemetryResult(), result, SETTINGS["mask"]).red_box
    assert mask[y, x + 25] == mask[bottom, x + 25] == 255
    assert not mask[y + 16:bottom - 16, x + 16:right - 16].any()


@pytest.mark.parametrize("height", [32, 34, 36])
def test_short_frame_with_label_strokes_inside_the_opening(height):
    red = np.zeros((1200, 1600), np.uint8)
    x, y, right, bottom = 430, 565, 526, 565 + height
    cv2.rectangle(red, (x, y), (right, bottom), 255, 6)
    # The stroke obscures about one fifth of the opening across the top.
    cv2.rectangle(red, (x + 12, y - 16), (right - 14, y + 9), 255, -1)
    cv2.putText(red, "Fire 0.53", (x + 82, y - 8), cv2.FONT_HERSHEY_SIMPLEX, .65, 255, 3)
    word = TextDetection("fire 0.53", [[427, 520], [625, 520], [625, 577], [427, 577]], .99)
    config = SETTINGS["red_overlay"]
    assert not detect(red, [], config).boxes
    result = detect(red, [word], config)
    assert len(result.boxes) == 1 and result.labels == [word]
    assert max(abs(a - b) for a, b in zip(result.boxes[0].xyxy, (x, y, right, bottom))) <= 2
    mask = generate(red * 0, red, TelemetryResult(), result, SETTINGS["mask"]).red_box
    assert mask[y, x + 40] == mask[bottom, x + 40] == 255
    assert not mask[y + 13:bottom - 12, x + 12:right - 12].any()


def thin_frame(x, *, all_purple=False, broken=False):
    hsv = np.zeros((480, 640, 3), np.uint8)
    red, shifted = (0, 200, 200), (166, 180, 165)
    color = shifted if all_purple else red
    hsv[169:171, x:x + 34] = color
    hsv[169:221, x:x + 2] = color
    hsv[169:221, x + 32:x + 34] = shifted
    hsv[219:221, x:x + 34] = color
    if broken:
        hsv[187:216, x + 32:x + 34] = 0
    cv2.putText(hsv, "Fire 0.84", (x, 160), cv2.FONT_HERSHEY_SIMPLEX, .85, red, 3)
    word = TextDetection("fire 0.84", [[x, 125], [x + 150, 125], [x + 150, 176], [x, 176]], .95)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), word


@pytest.mark.parametrize("x", [0, 150])
def test_shifted_thin_edge_with_label_and_real_red_sides(x):
    image, word = thin_frame(x)
    config = SETTINGS["red_overlay"]
    red = red_pixels(image, config)
    assert not detect(red, [word], config).boxes
    assert not detect(red, [], config, image=image).boxes
    result = detect(red, [word], config, image=image)
    assert len(result.boxes) == 1 and result.labels == [word]
    assert result.boxes[0].xyxy == (x, 169, x + 32, 219)
    masks = generate(red * 0, red, TelemetryResult(), result, SETTINGS["mask"])
    assert not red[200, x + 32]
    assert masks.edges[200, x + 32:x + 35].all()
    assert not masks.red_box[180:210, x + 6:x + 26].any()


@pytest.mark.parametrize("case", [{"all_purple": True}, {"broken": True}])
def test_label_does_not_authorize_a_nonred_or_open_frame(case):
    image, word = thin_frame(150, **case)
    config = SETTINGS["red_overlay"]
    result = detect(red_pixels(image, config), [word], config, image=image)
    assert not result.boxes and not result.labels


def test_duplicate_frame_has_three_shared_sides_and_large_overlap():
    true = Box((110, 190, 290, 360), 1.0, 6)
    false = Box((110, 162, 290, 360), .88, 8)
    different = Box((110, 90, 290, 360), .90, 8)
    assert matches(true, false)
    assert not matches(true, different)


@pytest.mark.parametrize("baseline", [77, 344])
def test_associated_label_gets_its_own_mask(baseline):
    image = np.zeros((420, 690, 3), np.uint8)
    color = (4, 9, 230)
    cv2.rectangle(image, (70, 90), (360, 310), color, 3)
    cv2.putText(image, "Fire 0.8", (74, baseline), cv2.FONT_HERSHEY_SIMPLEX, .9, color, 2)
    word = TextDetection("fire 0.8", [[72, baseline - 22], [185, baseline - 22],
                                     [185, baseline + 5], [72, baseline + 5]], .93)
    red = red_pixels(image, SETTINGS["red_overlay"])
    result = detect(red, [word], SETTINGS["red_overlay"])
    assert len(result.boxes) == 1
    assert result.labels == [word]
    masks = generate(red * 0, red, TelemetryResult(), result, SETTINGS["mask"])
    assert cv2.countNonZero(masks.labels)
    assert cv2.countNonZero(masks.edges)
    assert not np.any(masks.red_box[110:290, 90:340])


def test_compact_frame_requires_an_associated_label():
    red = np.zeros((600, 800), np.uint8)
    cv2.putText(red, "Fire 0.71", (100, 145), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 3)
    cv2.rectangle(red, (100, 148), (140, 171), 255, 3)
    label = TextDetection("Fire 0.71", [[97, 117], [255, 117], [255, 155], [97, 155]], .98)
    config = SETTINGS["red_overlay"]
    assert not detect(red, [], config).boxes
    result = detect(red, [label], config)
    assert len(result.boxes) == 1 and result.labels == [label]
    assert result.boxes[0].xyxy[3] == 171


def test_crane_polygon_can_include_a_small_frame_below_the_glyphs():
    red = np.zeros((480, 640), np.uint8)
    cv2.rectangle(red, (444, 106), (492, 146), 255, 4)
    cv2.rectangle(red, (524, 113), (570, 143), 255, 4)
    cv2.rectangle(red, (435, 147), (459, 188), 255, 4)
    red[120:149, -4:] = 255
    label = TextDetection("吊车", [[420, 80], [610, 80], [610, 205], [420, 205]], .94)
    result = detect(red, [label], SETTINGS["red_overlay"])
    assert len(result.boxes) == 1 and result.labels == [label]
    assert result.boxes[0].xyxy[3] == 188
    masks = generate(red * 0, red, TelemetryResult(), result, SETTINGS["mask"])
    assert masks.labels[125, -1] and masks.edges[172, 435]
    assert not masks.red_box[170, 447]


def test_tiny_gap_is_reconnected_locally():
    red = np.zeros((480, 640), np.uint8)
    cv2.putText(red, "Fire 0.52", (200, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 3)
    cv2.rectangle(red, (200, 154), (270, 194), 255, 1)
    red[174:178, 270] = 0
    label = TextDetection("fire 0.52", [[190, 119], [355, 119], [355, 164], [190, 164]], .99)
    matches = list(labelled_boxes(None, red, label, 26, 6, SETTINGS["red_overlay"]))
    assert len(matches) == 1
    box, ((ys, xs), seed) = matches[0]
    assert max(abs(a - b) for a, b in zip(box.xyxy, (200, 154, 270, 194))) <= 1
    assert seed[175 - ys.start, 270 - xs.start]
    red[170:180, 270] = 0
    assert not list(labelled_boxes(None, red, label, 26, 6, SETTINGS["red_overlay"]))


@pytest.mark.parametrize("offset", [12, 65])
def test_nested_frames_preserve_label_and_check_both_interiors(offset):
    red = np.zeros((1300, 1900), np.uint8)
    cv2.rectangle(red, (510 - offset, 410 - offset), (760 + offset, 565 + offset), 255, 2)
    cv2.rectangle(red, (510, 410), (760, 565), 255, 4)
    cv2.putText(red, "Fire 0.83", (520, 404), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 3)
    label = TextDetection("fire 0.83", [[515, 375], [690, 375], [690, 418], [515, 418]], .99)
    result = detect(red, [label], SETTINGS["red_overlay"])
    assert len(result.boxes) == 2 and result.labels == [label]
    masks = generate(red * 0, red, TelemetryResult(), result, SETTINGS["mask"])
    assert masks.labels[380:405, 520:680].any()
    assert masks.edges[480, 510] and masks.edges[480, 510 - offset]
    assert masks.edges[480, 760] and masks.edges[480, 760 + offset]
    inner = max(result.boxes, key=lambda b: b.xyxy[0])
    assert not masks.red_box[box_interior(inner, SETTINGS["mask"])].any()
    mask = masks.red_box

    def safe():
        return within_mask_limits(red.shape, mask, result.boxes, SETTINGS["quality"],
                                  SETTINGS["mask"], labels=result.labels)

    assert safe()
    mask[455:510, 590:680] = 255
    assert not safe()
