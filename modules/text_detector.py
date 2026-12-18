from dataclasses import asdict, dataclass
from functools import cached_property
from importlib.metadata import version
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, gettempdir

import cv2
import numpy as np

from modules.image_preprocessor import Tile, deduplicate, overlap_fraction, tiles


@dataclass(frozen=True)
class TextDetection:
    text: str
    polygon: list
    confidence: float
    color_type: str = "unknown"

    @property
    def bounds(self):
        return cv2.boundingRect(np.float32(self.polygon))

    def as_dict(self):
        return asdict(self)


def region(mask, polygon, padding=0):
    height, width = mask.shape[:2]
    poly = np.rint(polygon).astype(np.int32)
    x, y, w, h = cv2.boundingRect(poly)
    left, top = max(0, x - padding), max(0, y - padding)
    right, bottom = min(width, x + w + padding), min(height, y + h + padding)
    area = np.zeros((max(0, bottom - top), max(0, right - left)), np.uint8)
    if area.size:
        cv2.fillPoly(area, [poly - (left, top)], 255)
    return (slice(top, bottom), slice(left, right)), area


def color_fraction(mask, polygon):
    slices, area = region(mask, polygon)
    inside = area > 0
    return np.count_nonzero(mask[slices][inside]) / max(1, np.count_nonzero(inside))


def parse_v3(items):
    for result in items:
        data = result.get("res", result)
        polys = data.get("rec_polys", [])
        for poly, text, score in zip(polys, data.get("rec_texts", []), data.get("rec_scores", [])):
            yield TextDetection(str(text), np.asarray(poly).tolist(), float(score))
        for poly in data.get("dt_polys", []):
            if not any(overlap_fraction(poly, rec) >= 0.8 for rec in polys):
                yield TextDetection("", np.asarray(poly).tolist(), 0.0)


def parse_v2(items):
    for page in items:
        for poly, recognition in page or []:
            text, score = recognition or ("", 0.0)
            yield TextDetection(str(text), np.asarray(poly).tolist(), float(score))


def model_dir(settings, key, major):
    value = settings.get(key)
    directory = Path(value) if value else None
    required = ["inference.pdiparams", "inference.yml"] if major == 3 else [
        "inference.pdiparams", "inference.pdmodel"
    ]
    if (directory is None or not all((directory / name).is_file() for name in required)
            or major == 3 and not any((directory / name).is_file()
                                      for name in ("inference.json", "inference.pdmodel"))):
        raise FileNotFoundError(f"OCR 本地模型不完整（{key}：{value}），安装方法见 models/README.md")
    return str(directory)


class PaddleAdapter:
    def __init__(self, settings):
        self.major = int(version("paddleocr").split(".")[0])
        if self.major not in (2, 3):
            raise RuntimeError(f"PaddleOCR 主版本暂未适配：{self.major}")
        det = model_dir(settings, "det_model_dir", self.major)
        rec = model_dir(settings, "rec_model_dir", self.major)
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        self.model_copy = None
        if os.name == "nt" and not (det.isascii() and rec.isascii()):
            parent = Path(settings.get("windows_model_temp_dir") or gettempdir()).resolve()
            if not str(parent).isascii() or not parent.is_dir():
                raise ValueError("Paddle Windows 推理需要 ASCII 模型路径。请配置 "
                                 "ocr.windows_model_temp_dir 为可写的 ASCII 目录")
            self.model_copy = TemporaryDirectory(prefix="overlay-ocr-", dir=parent)
            copy_root = Path(self.model_copy.name)
            det = str(shutil.copytree(det, copy_root / "det"))
            rec = str(shutil.copytree(rec, copy_root / "rec"))
        # PaddleX imports ModelScope, which discovers PyTorch when it is present.
        # Load PaddleOCR first to avoid Windows DLL conflicts with a preloaded Paddle runtime.
        import paddleocr
        import paddle

        accelerator = (paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0)
        requested = settings["use_gpu"]
        gpu = requested in (True, "auto") and accelerator
        if requested is True and not gpu:
            raise RuntimeError("配置要求 Paddle GPU，当前 Paddle 不可用 CUDA。请改用 cpu/false 或 auto")
        self.device = "gpu:0" if gpu else "cpu"
        self.settings = settings
        self.paddleocr = paddleocr
        self.det_model_dir = det
        self.rec_model_dir = rec

    @cached_property
    def engine(self):
        settings = self.settings
        if self.major == 3:
            return self.paddleocr.PaddleOCR(
                text_detection_model_name=settings["det_model_name"],
                text_recognition_model_name=settings["rec_model_name"],
                text_detection_model_dir=self.det_model_dir, text_recognition_model_dir=self.rec_model_dir,
                use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False, device=self.device, enable_mkldnn=False,
                cpu_threads=settings["cpu_threads"], text_rec_score_thresh=0.0,
                text_det_limit_side_len=settings["det_limit_side_len"],
                text_det_limit_type="max",
            )
        dictionary = settings.get("rec_char_dict")
        if not dictionary or not Path(dictionary).is_file():
            raise FileNotFoundError("PaddleOCR 2.x 需设置 ocr.rec_char_dict 为本地字符表")
        return self.paddleocr.PaddleOCR(
            lang="ch", det_model_dir=self.det_model_dir, rec_model_dir=self.rec_model_dir,
            rec_char_dict_path=dictionary, use_angle_cls=False, drop_score=0.0,
            use_gpu=self.device.startswith("gpu:"), show_log=False,
            cpu_threads=settings["cpu_threads"], det_limit_side_len=settings["det_limit_side_len"],
        )

    @cached_property
    def box_engine(self):
        return self.paddleocr.TextDetection(
            model_name=self.settings["det_model_name"], model_dir=self.det_model_dir,
            device=self.device, enable_mkldnn=False, cpu_threads=self.settings["cpu_threads"],
        )

    def predict_boxes(self, image):
        if self.major == 2:
            return [TextDetection("", np.asarray(poly).tolist(), 1.0)
                    for page in self.engine.ocr(image, rec=False, cls=False) for poly in page or []]
        outputs = self.box_engine.predict(
            image, limit_side_len=self.settings["det_limit_side_len"], limit_type="max",
            thresh=0.3, box_thresh=0.6, unclip_ratio=1.5,
        )
        return [TextDetection("", np.asarray(poly).tolist(), float(score)) for result in outputs
                for poly, score in zip(result["dt_polys"], result["dt_scores"])]

    def predict(self, image):
        if self.major == 3:
            return list(parse_v3(self.engine.predict(image)))
        return list(parse_v2(self.engine.ocr(image, cls=False)))


def mapped_detections(image, tile, predict):
    height, width = image.shape[:2]
    for item in predict(np.ascontiguousarray(tile.image)):
        polygon = np.asarray(item.polygon, dtype=np.float32)
        if (polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2
                or not np.isfinite(polygon).all()):
            continue
        mapped = tile.map(polygon).clip([0, 0], [width - 1, height - 1])
        if cv2.contourArea(mapped.astype(np.float32)) < 4:
            continue
        yield item, polygon, mapped


def detect_in_crop(image, bounds, predict):
    left, top, right, bottom = bounds
    tile = Tile(image[top:bottom, left:right], left, top)
    return [TextDetection(item.text, mapped.tolist(), item.confidence)
            for item, _, mapped in mapped_detections(image, tile, predict)]


def detect_on_tile(image, tile, settings, adapter, white, red):
    for item, polygon, mapped in mapped_detections(image, tile, adapter.predict):
        white_score, red_score = (color_fraction(mask, mapped) for mask in (white, red))
        color = "unknown"
        if white_score >= 0.02 or red_score >= 0.035:
            color = "white" if white_score > red_score else "red"
        detection = TextDetection(item.text, mapped.tolist(), item.confidence, color)
        yield detection, tile.touches_seam(polygon, image.shape, settings["seam_margin"])


def detect_text(image, settings, adapter, white, red):
    if adapter is None:
        return []
    size, overlap = settings["tile_size"], settings["tile_overlap"]
    source_tiles = list(tiles(image, size, overlap))
    results = [pair for tile in source_tiles
               for pair in detect_on_tile(image, tile, settings, adapter, white, red)]
    height, width = image.shape[:2]
    origins = {(tile.x, tile.y) for tile in source_tiles}
    complete = [item for item, seam in results if not seam]
    recovered = []
    for item, seam in sorted(results, key=lambda pair: pair[0].bounds[2], reverse=True):
        if len(origins) - len(source_tiles) >= settings["max_seam_rechecks"]:
            break
        x, y, w, h = item.bounds
        if not seam or item.color_type == "unknown" or w < h:
            continue
        if any(overlap_fraction(item.polygon, other.polygon) >= settings["dedup_overlap"]
               for other in complete + [candidate for candidate, cut in recovered if not cut]):
            continue
        left = min(max(0, x + w // 2 - size // 2), max(0, width - size))
        top = min(max(0, y + h // 2 - size // 2), max(0, height - size))
        if any(abs(left - px) < size // 4 and abs(top - py) < size // 4 for px, py in origins):
            continue
        tile = Tile(image[top:top + size, left:left + size], left, top)
        recovery = list(detect_on_tile(image, tile, settings, adapter, white, red))
        origins.add((left, top))
        recovered.extend(recovery)
    results.extend(recovered)
    return deduplicate(results, settings["dedup_overlap"])
