from dataclasses import dataclass

import cv2
import numpy as np

from modules.inpaint_lama import Lama, LamaUnavailable
from modules.inpaint_opencv import inpaint as opencv_inpaint


@dataclass(frozen=True)
class Repair:
    image: np.ndarray
    algorithm: str
    device: str
    reason: str
    features: dict


def mask_features(image, mask, settings):
    selected = mask != 0
    distance = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1,
                                     cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    radii = distance[selected]
    _, _, components, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest = int(components[1:, cv2.CC_STAT_AREA].max()) if radii.size else 0

    radius = settings["texture_context_radius"]
    outer = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    halo = (outer != 0) & (cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, settings["texture_canny_low"], settings["texture_canny_high"])
    return {
        "mask_ratio": np.count_nonzero(selected) / mask.size,
        "radius_p90_px": float(np.percentile(radii, 90)) if radii.size else 0.0,
        "radius_max_px": float(radii.max()) if radii.size else 0.0,
        "largest_component_ratio": largest / mask.size,
        "nearby_edge_density": float(np.mean(edges[halo] != 0)) if halo.any() else 0.0,
    }


def choose_backend(features, settings):
    mode = settings["mode"]
    if mode != "hybrid":
        return mode, "按显式修复模式选择"
    if (features["radius_p90_px"] <= settings["thin_radius_p90"]
            and features["radius_max_px"] <= settings["thin_radius_max"]):
        return "opencv", "掩膜以细线或窄笔画为主"
    if (features["radius_max_px"] >= settings["lama_wide_radius"]
            or features["largest_component_ratio"] >= settings["lama_component_ratio"]):
        return "lama", "含较宽或较大连通掩膜"
    if (features["mask_ratio"] >= settings["texture_min_mask_ratio"]
            and features["nearby_edge_density"] >= settings["texture_edge_density"]):
        return "lama", "掩膜较大且周边边缘密集"
    if features["mask_ratio"] <= settings["opencv_max_mask_ratio"]:
        return "opencv", "掩膜面积较小"
    return settings["default_backend"], "按默认后端处理"


class InpaintRouter:
    def __init__(self, settings, locks, digest):
        self.config = settings["inpaint"]
        self.device = settings["processing"]["device"]
        self.locks = locks
        self.digest = digest
        self.lama = None
        self.load_error = None

    def repair(self, image, mask):
        features = mask_features(image, mask, self.config)
        backend, reason = choose_backend(features, self.config)
        if backend == "lama":
            if self.load_error is None and self.lama is None:
                try:
                    if not self.config["lama_enabled"]:
                        raise LamaUnavailable("LaMa 关闭，启用及安装方法见 models/README.md")
                    self.lama = Lama(self.config, self.device, self.locks, self.digest)
                except LamaUnavailable as error:
                    self.load_error = str(error)
            try:
                if self.load_error is not None:
                    raise LamaUnavailable(self.load_error)
                result = self.lama.inpaint(image, mask)
                if self.lama.fallback_reason:
                    reason += "。 " + self.lama.fallback_reason
                return Repair(result, "lama", str(self.lama.device), reason, features)
            except LamaUnavailable as error:
                if self.config["mode"] == "lama" or self.config["lama_unavailable"] == "fail":
                    raise
                reason += f"。 {error}，改用 OpenCV"
        method = self.config["opencv_method"]
        result = opencv_inpaint(image, mask, method, self.config["opencv_radius"])
        return Repair(result, f"opencv-{method}", "cpu", reason, features)
