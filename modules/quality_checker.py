import cv2
import numpy as np


def preview(image, mask, boxes, settings):
    height, width = image.shape[:2]
    scale = min(1, settings["preview_width"] / (2 * width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    original = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    mask_view = cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 0
    annotated = original.copy()
    marked = np.empty_like(original)
    marked[:] = (225, 80, 245)
    mix = cv2.addWeighted(original, 0.36, marked, 0.64, 0)
    annotated[mask_view] = mix[mask_view]
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy
        cv2.putText(annotated, f"{box.confidence:.2f}", (round(x1 * scale), round(y1 * scale) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 240, 220), 1, cv2.LINE_AA)
    return np.hstack((original, annotated))


def validate_repair_result(image, mask, repaired):
    if repaired.shape != image.shape or repaired.dtype != image.dtype:
        raise ValueError("修复结果的尺寸或数据类型异常")
    if cv2.norm(image, repaired, cv2.NORM_INF, cv2.compare(mask, 0, cv2.CMP_EQ)):
        raise ValueError("修复结果改变了掩膜外的像素")


def repair_preview(image, mask, repaired, settings):
    height, width = image.shape[:2]
    scale = min(1, settings["preview_width"] / (3 * width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    original = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    marked = original.copy()
    selected = cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 0
    marked[selected] = np.rint(original[selected] * 0.36 + np.array([225, 80, 245]) * 0.64)
    cleaned = cv2.resize(repaired, size, interpolation=cv2.INTER_AREA)
    return np.hstack((original, marked, cleaned))
