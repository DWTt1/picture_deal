from dataclasses import dataclass

import cv2
import numpy as np

from modules.mask_validator import above_frame, box_interior, inner_frames
from modules.text_detector import region


@dataclass(frozen=True)
class Masks:
    text: np.ndarray
    edges: np.ndarray
    labels: np.ndarray

    @property
    def red_box(self):
        return cv2.bitwise_or(self.edges, self.labels)

    @property
    def final(self):
        return cv2.bitwise_or(self.text, self.red_box)


def dilate(mask, radius):
    if radius == 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask, kernel)


def clip_interior(plane, slices, box, config):
    ys, xs = box_interior(box, config)
    top, left = (s.start for s in slices)
    plane[max(0, ys.start - top):max(0, ys.stop - top),
          max(0, xs.start - left):max(0, xs.stop - left)] = 0


def text_mask(color, items, config, boxes=()):
    target = np.zeros_like(color)
    for item in items:
        radius = min(config["text_max_padding"], max(config["text_min_padding"],
                     round(item.bounds[3] * config["text_padding_ratio"])))
        if not config["adaptive_dilation"]:
            radius = 0
        slices, area = region(color, item.polygon, radius)
        if not area.size:
            continue
        seeds = cv2.bitwise_and(color[slices], area)
        expanded = dilate(seeds, radius)
        for box in boxes:
            if any(above_frame(item, frame) for frame in inner_frames(box, boxes)):
                continue
            # Clip this label only. An outer frame can contain another label.
            clip_interior(expanded, slices, box, config)
        target[slices] |= expanded
    return target


def clipped_suffix(red, label):
    # A score cut off by the image boundary can be too narrow for OCR.
    # Only include glyph-sized components actually touching the right edge.
    x, y, w, h = label.bounds
    gap = red.shape[1] - (x + w)
    if not 0 < gap <= h / 3:
        return
    strip = red[y:y + h, x + w:]
    _, components, stats, _ = cv2.connectedComponentsWithStats(strip)
    for i, (left, top, width, height, _) in enumerate(stats[1:], 1):
        if (left + width == gap and width <= h / 6 and h * .15 <= height <= h * .75
                and top > 0 and top + height < h):
            yield np.s_[y:y + h, x + w:], np.uint8(components == i) * 255


def red_masks(red, overlay, config):
    edges = np.zeros_like(red)
    nested = set()
    for outer in overlay.boxes:
        for inner in inner_frames(outer, overlay.boxes):
            nested.update((outer, inner))
    for box, (slices, plane) in zip(overlay.boxes, overlay.edge_seeds):
        radius = 0
        if config["adaptive_dilation"] and config["edge_padding_ratio"] > 0:
            # One- and two-pixel lines also have a JPEG color fringe.
            radius = min(config["edge_max_padding"], max(1, round(box.thickness * config["edge_padding_ratio"])))
            if box in nested:
                # Adjacent lines leave a pale JPEG fringe between the two seeds.
                radius = config["edge_max_padding"]
        ys, xs = slices
        top, left = max(0, ys.start - radius), max(0, xs.start - radius)
        bottom, right = min(red.shape[0], ys.stop + radius), min(red.shape[1], xs.stop + radius)
        padded = np.zeros((bottom - top, right - left), np.uint8)
        padded[ys.start - top:ys.stop - top, xs.start - left:xs.stop - left] = plane
        edges[top:bottom, left:right] |= dilate(padded, radius)
    labels = text_mask(red, overlay.labels, config, overlay.boxes)
    for label in overlay.labels:
        for slices, suffix in clipped_suffix(red, label):
            radius = config["text_max_padding"] if config["adaptive_dilation"] else 0
            fragment = dilate(suffix, radius)
            for box in overlay.boxes:
                clip_interior(fragment, slices, box, config)
            labels[slices] |= fragment
    return edges, labels


def generate(white, red, telemetry, overlay, config):
    edges, labels = red_masks(red, overlay, config)
    return Masks(text_mask(white, telemetry.accepted, config), edges, labels)
