import cv2
import numpy as np


def box_interior(box, mask_settings):
    x1, y1, x2, y2 = box.xyxy
    margin = box.thickness + mask_settings["edge_max_padding"] + 2
    return np.s_[y1 + margin:y2 - margin + 1, x1 + margin:x2 - margin + 1]


def inner_frames(outer, boxes):
    x, y, right, bottom = outer.xyxy
    return [other for other in boxes if other.xyxy != outer.xyxy
            and min(other.confidence, outer.confidence) >= .88
            and x <= other.xyxy[0] and y <= other.xyxy[1]
            and right >= other.xyxy[2] and bottom >= other.xyxy[3]]


def above_frame(label, frame):
    x, y, w, h = label.bounds
    left, top, right, _ = frame.xyxy
    return (min(right, x + w) - max(left, x) >= .25 * min(w, right - left)
            and abs(y + h - top) <= max(h / 2, 2 * frame.thickness))


def outside_inner_overlays(interior, slices, frames, labels, config):
    # Remove only the verified inner perimeters and their associated text
    # from the outer check. Each inner opening is itself checked separately.
    local = interior.copy()
    y, x = (s.start for s in slices)
    for frame in frames:
        x1, y1, x2, y2 = frame.xyxy
        padding = config["edge_max_padding"] + 2
        cv2.rectangle(local, (x1 - x, y1 - y), (x2 - x, y2 - y), 0, frame.thickness + 2 * padding)
        for label in labels:
            if above_frame(label, frame):
                polygon = np.rint(label.polygon).astype(np.int32) - (x, y)
                cv2.fillPoly(local, [polygon], 0)
                cv2.polylines(local, [polygon], True, 0, 2 * config["text_max_padding"])
    return local


def within_mask_limits(shape, mask, boxes, settings, mask_settings, *, labels=()):
    if mask.shape != tuple(shape[:2]) or mask.dtype != np.uint8:
        raise ValueError("掩膜尺寸或数据类型异常")
    pixels = cv2.countNonZero(mask)
    if pixels > mask.size * settings["max_mask_ratio"]:
        return False
    if pixels > mask.size * settings["max_component_ratio"]:
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if np.any(stats[1:, cv2.CC_STAT_AREA] > mask.size * settings["max_component_ratio"]):
            return False
    for box in boxes:
        slices = box_interior(box, mask_settings)
        interior = mask[slices]
        limit = interior.size * settings["max_box_interior_ratio"]
        if interior.size and cv2.countNonZero(interior) > limit:
            frames = inner_frames(box, boxes)
            if not frames or cv2.countNonZero(outside_inner_overlays(
                    interior, slices, frames, labels, mask_settings)) > limit:
                return False
    return True
