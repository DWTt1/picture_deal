from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Tile:
    image: np.ndarray
    x: int
    y: int

    def map(self, polygon):
        return np.asarray(polygon, dtype=np.float32) + (self.x, self.y)

    def touches_seam(self, polygon, shape, margin=4):
        x, y, width, height = cv2.boundingRect(np.asarray(polygon, np.float32))
        tile_h, tile_w = self.image.shape[:2]
        return (self.x > 0 and x <= margin or self.y > 0 and y <= margin
                or self.x + tile_w < shape[1] and x + width >= tile_w - margin
                or self.y + tile_h < shape[0] and y + height >= tile_h - margin)


def origins(length, size, overlap):
    if length <= size:
        return [0]
    points = list(range(0, length - size + 1, size - overlap))
    if points[-1] != length - size:
        points.append(length - size)
    return points


def tiles(image, size, overlap):
    height, width = image.shape[:2]
    for y in origins(height, size, overlap):
        for x in origins(width, size, overlap):
            yield Tile(image[y:y + size, x:x + size], x, y)


def overlap_fraction(first, second):
    first = cv2.convexHull(np.asarray(first, np.float32))
    second = cv2.convexHull(np.asarray(second, np.float32))
    area = min(cv2.contourArea(first), cv2.contourArea(second))
    if area <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(first, second)
    return max(0.0, intersection) / area


def deduplicate(candidates, threshold):
    ranked = sorted(candidates, key=lambda item: (
        not item[1], cv2.contourArea(np.float32(item[0].polygon)), item[0].confidence
    ), reverse=True)
    kept = []
    for detection, _ in ranked:
        x, y, w, h = detection.bounds
        for other in kept:
            ox, oy, ow, oh = other.bounds
            if (max(x, ox) >= min(x + w, ox + ow) or max(y, oy) >= min(y + h, oy + oh)
                    or min(h, oh) / max(h, oh) < 0.6):
                continue
            if overlap_fraction(detection.polygon, other.polygon) >= threshold:
                break
        else:
            kept.append(detection)
    return sorted(kept, key=lambda detection: (detection.bounds[1], detection.bounds[0]))
