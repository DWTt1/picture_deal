from dataclasses import dataclass, field
from itertools import combinations
import re
import unicodedata

import cv2
import numpy as np

from modules.text_detector import color_fraction

SCORE = re.compile(r"(?<!\d)(?:0[.,]\d+|1[.,]0+|\d{1,3}\s*%)(?!\d)")


@dataclass(frozen=True)
class Box:
    xyxy: tuple
    confidence: float
    thickness: int


@dataclass
class RedResult:
    boxes: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    edge_seeds: list = field(default_factory=list)


def red_pixels(image, settings, *, hue_padding=0):
    if not settings["use_hsv"]:
        return np.zeros(image.shape[:2], np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    ranges = settings["red_hsv"]
    upper = ranges["upper1"]
    lower = ranges["lower2"]
    upper = (min(180, upper[0] + hue_padding), *upper[1:])
    lower = (max(0, lower[0] - hue_padding), *lower[1:])
    return cv2.bitwise_or(cv2.inRange(hsv, tuple(ranges["lower1"]), upper),
                          cv2.inRange(hsv, lower, tuple(ranges["upper2"])))


def axis_lines(mask, minimum, tolerance):
    # Interpret each directional mask as horizontal, transposing vertical evidence at the caller.
    _, _, stats, centers = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask), 8)
    straight = [(round(centers[i, 1]), x, x + w - 1) for i, (x, _, w, h, _) in
                enumerate(stats) if i and w >= minimum and w >= max(2 * h, minimum)]
    if not np.any(mask):
        return straight
    segments = cv2.HoughLinesP(mask, 1, np.pi / 180, max(8, minimum // 2),
                               minLineLength=minimum, maxLineGap=max(4, minimum // 2))
    if segments is not None:
        for x1, y1, x2, y2 in segments[:, 0]:
            if abs(y2 - y1) <= max(2, abs(x2 - x1) * 0.05):
                line = (round((int(y1) + int(y2)) / 2), int(min(x1, x2)), int(max(x1, x2)))
                if not any(abs(line[0] - y) <= tolerance and
                           start - tolerance <= line[1] and line[2] <= end + tolerance
                           for y, start, end in straight):
                    straight.append(line)
    return sorted(straight, key=lambda line: line[2] - line[1], reverse=True)


def candidates_from_pairs(parallel, cross, minimum, tolerance, limit):
    for (row_a, a0, a1), (row_b, b0, b1) in combinations(parallel[:limit], 2):
        y1, y2 = sorted((row_a, row_b))
        if y2 - y1 < minimum:
            continue
        overlap = min(a1, b1) - max(a0, b0)
        if overlap < minimum * 0.45:
            continue
        crossing = [x for x, start, end in cross[:limit]
                    if min(a0, b0) - tolerance <= x <= max(a1, b1) + tolerance
                    and min(end, y2) - max(start, y1) >= 0.43 * (y2 - y1)]
        left_hint, right_hint = (min(a0, b0), max(a1, b1))
        left = [x for x in crossing if abs(x - left_hint) <= 2 * tolerance]
        right = [x for x in crossing if abs(x - right_hint) <= 2 * tolerance]
        if left or right:
            x1 = min(left, key=lambda x: abs(x - left_hint)) if left else left_hint
            x2 = min(right, key=lambda x: abs(x - right_hint)) if right else right_hint
            yield x1, y1, x2, y2


def opened_axes(mask, minimum):
    kernel = np.ones((1, max(7, minimum // 3)), np.uint8)
    return [cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
            for candidate in (mask, np.ascontiguousarray(mask.T))]


def rectangular_opening(contour, y, w, h, max_thickness):
    if cv2.contourArea(contour) >= 0.85 * (w - 1) * (h - 1):
        return True
    # Glyphs can intrude into the upper quarter of a short opening. The rest must
    # be rectangular, and score_from_interior still checks all four actual lines.
    trim = min(max_thickness, (h - 1) // 4)
    core = contour.copy()
    core[:, :, 1] = np.maximum(core[:, :, 1], y + trim)
    return cv2.contourArea(core) >= 0.90 * (w - 1) * (h - 1 - trim)


def contour_rectangles(axes, minimum, max_thickness):
    outline = cv2.bitwise_or(axes[0], np.ascontiguousarray(axes[1].T))
    contours, hierarchy = cv2.findContours(outline, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    proposals, interiors = set(), set()
    parents = hierarchy[0, :, 3] if hierarchy is not None else ()
    for contour, parent in zip(contours, parents):
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) >= minimum:
            bounds = (x, y, x + w - 1, y + h - 1)
            proposals.add(bounds)
            if parent >= 0 and rectangular_opening(contour, y, w, h, max_thickness):
                interiors.add(bounds)
    return proposals, interiors


def rectangle_proposals(mask, minimum, max_thickness, limit):
    axes = opened_axes(mask, minimum)
    kernel = np.ones((1, max(3, minimum // 4)), np.uint8)
    lines = [axis_lines(cv2.morphologyEx(axis, cv2.MORPH_CLOSE, kernel),
                        max(9, minimum // 2), max_thickness) for axis in axes]
    proposals, interiors = contour_rectangles(axes, minimum, max_thickness)
    tolerance = max(5, 2 * max_thickness)
    proposals.update(candidates_from_pairs(*lines, minimum, tolerance, limit))
    proposals.update((y1, x1, y2, x2) for x1, y1, x2, y2 in
                     candidates_from_pairs(lines[1], lines[0], minimum, tolerance, limit))
    return proposals, axes, interiors


def inspect_edge(axis, coarse, left, right, radius, origin_tolerance, min_weak):
    height = axis.shape[0]
    top, bottom = max(0, coarse - origin_tolerance), min(height, coarse + origin_tolerance + 1)
    margin = min(max(2, radius), max(2, (right - left) // 10))
    start, end = left + margin, right - margin + 1
    area = axis[top:bottom, start:end] > 0
    profile = area.mean(axis=1)
    strongest = int(np.argmax(profile))
    peak = float(profile[strongest])
    if peak < min_weak:
        return coarse, 0.0, 1
    supported = profile >= max(min_weak, peak * 0.55)
    low = high = strongest
    while low > 0 and supported[low - 1]:
        low -= 1
    while high + 1 < len(profile) and supported[high + 1]:
        high += 1
    thickness = high - low + 1
    wide_top, wide_bottom = max(0, top + low - radius), min(height, top + high + radius + 1)
    full_profile = (axis[wide_top:wide_bottom, start:end] > 0).mean(axis=1)
    if thickness > radius or np.count_nonzero(full_profile >= max(min_weak, peak * 0.55)) > radius * 1.5:
        return coarse, 0.0, thickness
    centers = area[low:high + 1].any(axis=0)
    continuity = sum(chunk.any() for chunk in np.array_split(centers, 6)) / 6
    return top + (low + high) // 2, peak * (0.75 + 0.25 * continuity), thickness


def score_rectangle(bounds, axes, minimum, thickness, settings):
    x1, y1, x2, y2 = bounds
    w, h = x2 - x1, y2 - y1
    if min(w, h) < minimum or max(w, h) / min(w, h) > settings["max_aspect_ratio"]:
        return None
    weak = settings["min_weak_line_coverage"]
    top, bottom = (inspect_edge(axes[0], y, x1, x2, thickness, thickness + 2, weak)
                   for y in (y1, y2))
    left, right = (inspect_edge(axes[1], x, y1, y2, thickness, thickness + 2, weak)
                   for x in (x1, x2))
    edges = (top, bottom, left, right)
    scores = sorted(edge[1] for edge in edges)
    if scores[1] < settings["min_line_coverage"] or scores[0] < weak:
        return None
    refined = tuple(int(edge[0]) for edge in (left, top, right, bottom))
    line_width = max(edge[2] for edge in edges)
    if min(refined[2] - refined[0], refined[3] - refined[1]) < max(
            minimum, line_width * settings["min_span_in_line_widths"]):
        return None
    score = 0.28 * scores[0] + 0.72 * sum(scores[1:]) / 3
    return Box(refined, score, line_width)


def score_from_interior(bounds, axes, minimum, thickness, settings, *, compact=False):
    # Text can merge with the top stripe while leaving the rectangular opening and the other sides intact.
    x1, y1, x2, y2 = bounds
    if min(x2 - x1, y2 - y1) < minimum:
        return None
    if compact:
        # Do not let the search for one edge snap to the opposite side.
        thickness = min(thickness, min(x2 - x1, y2 - y1) // 2)
    weak = settings["min_weak_line_coverage"]
    bottom = inspect_edge(axes[0], y2, x1, x2, thickness, thickness + 2, weak)
    left, right = (inspect_edge(axes[1], x, y1, y2, thickness, thickness + 2, weak)
                   for x in (x1, x2))
    support = min(bottom[1], left[1], right[1])
    if support < settings["geometry_threshold"]:
        return None
    line_width = max(bottom[2], left[2], right[2])
    top = max(0, y1 - (line_width + 1) // 2)
    band = axes[0][top:y1 + 1, x1:x2 + 1]
    top_support = np.count_nonzero(band, axis=1).max() / band.shape[1]
    width, height = right[0] - left[0], bottom[0] - top
    if (top_support < settings["geometry_threshold"]
            or min(width, height) < max(minimum, (3 if compact else 4) * line_width)
            or max(width, height) / min(width, height) > settings["max_aspect_ratio"]):
        return None
    return Box((left[0], top, right[0], bottom[0]), min(0.99, support, top_support), line_width)


def matches(first, second):
    tolerance = 2 * max(first.thickness, second.thickness) + 3
    shared_sides = sum(abs(a - b) <= tolerance for a, b in zip(first.xyxy, second.xyxy))
    if shared_sides == 4:
        return True
    if shared_sides < 3:
        return False
    x1, y1, x2, y2 = first.xyxy
    ox1, oy1, ox2, oy2 = second.xyxy
    intersection = max(0, min(x2, ox2) - max(x1, ox1)) * max(0, min(y2, oy2) - max(y1, oy1))
    return intersection >= 0.70 * max((x2 - x1) * (y2 - y1), (ox2 - ox1) * (oy2 - oy1))


def label_position(item, box, config):
    x1, y1, x2, y2 = box.xyxy
    x, y, w, h = item.bounds
    x_overlap = min(x + w, x2) - max(x, x1)
    allowed = config["label_distance_in_heights"] * h
    if x_overlap >= 0.25 * min(w, x2 - x1):
        if abs(y + h / 2 - y1) <= allowed:
            return "top"
        if abs(y + h / 2 - y2) <= allowed:
            return "bottom"
    y_overlap = min(y + h, y2) - max(y, y1)
    if y_overlap >= 0.5 * min(h, y2 - y1):
        if x < x1 and abs(x + w - x1) <= allowed:
            return "left"
        if x + w > x2 and abs(x - x2) <= allowed:
            return "right"
    return None


def box_crosses_label(box, item):
    x1, y1, x2, y2 = box.xyxy
    x, y, w, h = item.bounds
    intersection = max(0, min(x2, x + w) - max(x1, x)) * max(0, min(y2, y + h) - max(y1, y))
    return intersection / ((x2 - x1) * (y2 - y1)) >= 0.35


def label_strength(item, config, red):
    fraction = color_fraction(red, item.polygon)
    if not config["min_label_red_fraction"] <= fraction <= config["max_label_red_fraction"]:
        return 0
    text = unicodedata.normalize("NFKC", item.text).lower().strip()
    known = any(label.lower() in text for label in config["classes"])
    confidence = item.confidence >= config["label_confidence_threshold"]
    score_match = SCORE.search(text)
    if confidence and (known or score_match and re.search(r"[A-Za-z\u4e00-\u9fff]", text)):
        return 3
    if confidence and score_match:
        return 2
    return 1


def edge_seed(axes, box, red):
    x1, y1, x2, y2 = box.xyxy
    radius = max(2, (box.thickness + 1) // 2 + 1)
    height, width = red.shape
    left, top = max(0, x1 - radius), max(0, y1 - radius)
    right, bottom = min(width, x2 + radius + 1), min(height, y2 + radius + 1)
    local = np.zeros((bottom - top, right - left), np.uint8)
    for y in (y1, y2):
        band = slice(max(top, y - radius), min(bottom, y + radius + 1))
        out = local[band.start - top:band.stop - top, :]
        out |= axes[0][band, left:right]
    for x in (x1, x2):
        band = slice(max(left, x - radius), min(right, x + radius + 1))
        out = local[:, band.start - left:band.stop - left]
        out |= axes[1][band, top:bottom].T
    return (slice(top, bottom), slice(left, right)), local


def adjacent_label(item, box, opening_top, config):
    _, y, _, h = item.bounds
    return (abs(y + h - opening_top) <= max(2 * box.thickness, h / 3)
            and label_position(item, box, config) == "top")


def label_searches(image, red, minimum, config):
    if image is not None:
        shifted = red_pixels(image, config, hue_padding=6)
        if not np.array_equal(shifted, red):
            yield opened_axes(shifted, minimum), minimum, False
    small = min(minimum, config.get("min_labelled_side_px", 16))
    yield opened_axes(red, small), small, True
    # Bridge at most four missing pixels along a line. Require normal frame
    # dimensions and measure real red support again below the text.
    kernel = np.ones((1, 5), np.uint8)
    yield [cv2.morphologyEx(axis, cv2.MORPH_CLOSE, kernel)
           for axis in opened_axes(red, minimum)], minimum, False


def labelled_boxes(image, red, item, minimum, thickness, config):
    x, y, w, h = item.bounds
    left, top = max(0, x - h), max(0, y)
    roi = np.s_[top:y + 3 * h, left:x + w + h]
    local = red[roi]
    crop = image[roi] if image is not None else None
    # Use the rest of the label as a baseline so a hollow glyph itself
    # cannot qualify as a frame embedded in the OCR polygon.
    other_ink = local[:h, x - left + w // 2:x - left + w]
    ink_rows = np.flatnonzero(np.any(other_ink, axis=1))
    for axes, limit, compact in label_searches(crop, local, minimum, config):
        _, interiors = contour_rectangles(axes, limit, thickness)
        for bounds in sorted(interiors, key=lambda b: -b[3]):
            local_box = score_from_interior(bounds, axes, limit, thickness, config, compact=compact)
            if local_box is None:
                continue
            x1, y1, x2, y2 = local_box.xyxy
            box = Box((left + x1, top + y1, left + x2, top + y2),
                      local_box.confidence, local_box.thickness)
            # OCR sometimes includes the entire small frame in the first glyph.
            # In that case require an opening at the lower left and very strong sides.
            embedded = (compact and box.confidence >= .95 and abs(left + x1 - x) <= h / 2
                        and .5 * h <= bounds[1] <= h and y2 >= .80 * h
                        and ink_rows.size and abs(bounds[1] - ink_rows[-1]) <= h / 4
                        and y2 > ink_rows[-1] + local_box.thickness)
            if not embedded and (not adjacent_label(item, box, top + bounds[1], config) or y2 <= h):
                continue
            (ys, xs), plane = edge_seed(axes, local_box, local)
            slices = (slice(top + ys.start, top + ys.stop), slice(left + xs.start, left + xs.stop))
            below = max(0, (bounds[1] if embedded else h) - ys.start)
            visible = plane[below:]
            count = cv2.countNonZero(visible)
            if count and cv2.countNonZero(visible & red[slices][below:]) > count / 2:
                yield box, (slices, plane)


def conflicts(box, anchor, accepted, scores):
    return (any(matches(box, other) for other in accepted)
            or any(strength and item is not anchor and box_crosses_label(box, item)
                   for item, strength in scores))


def parallel_bands(axis, start, stop, near, far, thickness, threshold):
    # Measure long lines across the central part of a known opening. Ignore
    # corners, where adjacent frames can touch and become one component.
    pad = min(thickness, (stop - start) // 6)
    low, high = sorted((near, far))
    low = max(0, low)
    strip = axis[low:high + 1, start + pad:stop - pad + 1]
    strong = np.flatnonzero(np.count_nonzero(strip, axis=1) >= threshold * strip.shape[1])
    bands = [(int(row[0]) + low, int(row[-1]) + low)
             for row in np.split(strong, np.flatnonzero(np.diff(strong) > 2) + 1)
             if 2 <= len(row) and row[-1] - row[0] < thickness]
    return bands if near <= far else bands[::-1]


def nested_frames(axes, opening, surrounding, thickness, threshold):
    x, y, right, bottom = opening
    lefts, tops, rights, bottoms = zip(*(box.xyxy for box in surrounding))
    # Look just beyond existing detections for closely spaced double edges.
    margin = thickness * 2
    bands = [
        parallel_bands(axes[1], y, bottom, x + 2, min(lefts) - margin, thickness, threshold),
        parallel_bands(axes[0], x, right, y + 2, min(tops) - margin, thickness, threshold),
        parallel_bands(axes[1], y, bottom, right - 2, max(rights) + margin, thickness, threshold),
        parallel_bands(axes[0], x, right, bottom - 2, max(bottoms) + margin, thickness, threshold),
    ]
    if not all(bands):
        return []
    # Pair lines from the inside out. A new level needs at least two new
    # sides. Where stripes merge, the two frames can share a band.
    levels = sorted(map(len, bands))[-2]
    frames = []
    for level in range(levels):
        sides = [group[min(level, len(group) - 1)] for group in bands]
        bounds = tuple((a + b) // 2 for a, b in sides)
        x1, y1, x2, y2 = bounds
        support = []
        for (lo, hi), axis, a, b in zip(sides, (axes[1], axes[0]) * 2,
                                       (y1, x1, y1, x1), (y2, x2, y2, x2)):
            coverage = np.count_nonzero(axis[lo:hi + 1, a:b + 1], axis=1)
            support.append(float(coverage.max()) / (b - a + 1))
        if min(support) < threshold:
            break
        frames.append(Box(bounds, min(support), max(b - a + 1 for a, b in sides)))
    return frames


def separate_nested_frames(result, axes, interiors, red, thickness, config):
    # Mixed candidates can borrow e.g. one vertical from the inner frame
    # and three sides from the outer frame. Replace only those made up of
    # the same verified lines, never unrelated frames elsewhere in the image.
    for opening in sorted(interiors):
        x, y, right, bottom = opening
        surrounding = [box for box in result.boxes if box.xyxy[0] <= x + 2
                       and box.xyxy[1] <= y + 2 and box.xyxy[2] >= right - 2
                       and box.xyxy[3] >= bottom - 2]
        if not any(max(abs(a - b) for a, b in zip(box.xyxy, opening)) <= thickness
                   and any(adjacent_label(item, box, y, config) for item in result.labels)
                   for box in surrounding):
            continue
        frames = nested_frames(axes, opening, surrounding, thickness, config["geometry_threshold"])
        if len(frames) < 2:
            continue
        vertical = [v for box in frames for v in box.xyxy[::2]]
        horizontal = [v for box in frames for v in box.xyxy[1::2]]
        unrelated = [(box, seed) for box, seed in zip(result.boxes, result.edge_seeds)
                     if not all(any(abs(coord - v) <= box.thickness for v in lines)
                                for coord, lines in zip(box.xyxy, (vertical, horizontal) * 2))]
        result.boxes = [box for box, _ in unrelated] + frames
        result.edge_seeds = [seed for _, seed in unrelated] + [edge_seed(axes, box, red) for box in frames]


def detect(red, detections, config, *, image=None):
    result = RedResult()
    if not config["enabled"] or not config["use_hsv"]:
        return result
    scores = [] if not config["use_ocr_association"] else [
        (item, label_strength(item, config, red)) for item in detections
    ]
    if not config["use_rectangle_detection"] or not np.any(red):
        return result
    size = min(red.shape)
    minimum = max(config["min_side_px"], round(size * config["min_side_fraction"]))
    thickness = max(config["min_line_thickness_budget"], round(size * config["max_line_thickness_fraction"]))
    proposals, axes, interiors = rectangle_proposals(red, minimum, thickness, config["max_axis_lines"])
    candidates = [(box, None) for bounds in proposals
                  if (box := score_rectangle(bounds, axes, minimum, thickness, config)) is not None]
    strong_labels = [item for item, strength in scores if strength == 3]
    if strong_labels:
        for bounds in interiors:
            box = score_from_interior(bounds, axes, minimum, thickness, config)
            if box is None:
                continue
            for item in strong_labels:
                if adjacent_label(item, box, bounds[1], config):
                    # Prefer the top edge next to the opening over a line farther up in the label.
                    candidates = [pair for pair in candidates if not (
                        pair[1] is None and box.xyxy[1] - pair[0].xyxy[1] > box.thickness
                        and matches(box, pair[0])
                    )]
                    candidates.append((box, item))
                    break

    accepted_label_ids = set()
    for box, anchor in sorted(candidates, key=lambda pair: (pair[0].confidence, pair[0].xyxy), reverse=True):
        if conflicts(box, anchor, result.boxes, scores):
            continue
        associated = [(item, strength, position) for item, strength in scores
                      if strength and (position := label_position(item, box, config))]
        strong_label = any(strength == 3 for _, strength, _ in associated)
        if (box.confidence >= config["geometry_threshold"] or strong_label and
                box.confidence >= config["associated_geometry_threshold"]):
            result.boxes.append(box)
            result.edge_seeds.append(edge_seed(axes, box, red))
            for item, strength, position in associated:
                if strength >= 2 or (
                        config["allow_incomplete_label_with_strong_box"]
                        and box.confidence >= config["geometry_threshold"]
                        and position == "top"
                        and item.confidence >= config["label_confidence_threshold"]
                        and bool(item.text.strip())):
                    if id(item) not in accepted_label_ids:
                        result.labels.append(item)
                        accepted_label_ids.add(id(item))
    if result.labels:
        separate_nested_frames(result, axes, interiors, red, thickness, config)
    for item in strong_labels:
        if id(item) in accepted_label_ids:
            continue
        for box, seed in labelled_boxes(image, red, item, minimum, thickness, config):
            if not conflicts(box, item, result.boxes, scores):
                result.boxes.append(box)
                result.edge_seeds.append(seed)
                result.labels.append(item)
                break
    return result
