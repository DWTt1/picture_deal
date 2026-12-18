from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DIRECT_DEFAULTS = {
    "left_text_roi": [0, 0, 0.46, 0.40],
    "text_box_padding": 3,
    "max_text_box_ratio": 0.025,
    "max_text_area_ratio": 0.10,
}
DETECTION_MODULES = ("image_loader", "image_preprocessor", "text_detector",
                     "telemetry_classifier", "red_overlay_detector", "mask_generator",
                     "mask_validator")


@dataclass(frozen=True)
class Settings:
    data: dict
    source: Path
    output: Path
    reports: Path
    logs: Path
    state: Path

    def __getitem__(self, section):
        return self.data[section]

    def fingerprint(self, *, direct=False):
        relevant = {key: self[key] for key in (
            "ocr", "telemetry", "red_overlay", "mask", "quality"
        )}
        if direct:
            relevant["telemetry"] = {"enabled": self["telemetry"]["enabled"]}
            tile_settings = {"tile_size", "tile_overlap", "seam_margin", "max_seam_rechecks",
                             "confidence_threshold", "dedup_overlap"}
            relevant["ocr"] = {key: value for key, value in self["ocr"].items() if key not in tile_settings}
        digest = sha256(json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode())
        digest.update(str(self.source).encode("utf-8"))
        for package in ("paddleocr", "paddlepaddle", "paddlepaddle-gpu", "paddlex",
                        "numpy", "opencv-contrib-python", "Pillow"):
            try:
                digest.update(f"{package}={version(package)}\n".encode())
            except PackageNotFoundError:
                continue
        digest.update((ROOT / "core/pipeline.py").read_bytes())
        for name in DETECTION_MODULES:
            digest.update((ROOT / "modules" / f"{name}.py").read_bytes())
        if self["ocr"]["enabled"]:
            for key in ("det_model_dir", "rec_model_dir", "rec_char_dict"):
                path = self["ocr"].get(key)
                if not path:
                    continue
                path = Path(path)
                for file in sorted(path.iterdir()) if path.is_dir() else [path]:
                    if file.is_file():
                        digest.update(file.name.encode("utf-8"))
                        with file.open("rb") as stream:
                            for block in iter(lambda: stream.read(1024 * 1024), b""):
                                digest.update(block)
        return digest.hexdigest()


def load_settings(path, input_dir=None, run_dir=None, *, direct=False, output_dir=None):
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    data["direct"] = {**DIRECT_DEFAULTS, **data.get("direct", {})}
    if path != ROOT / "config.yaml":
        defaults = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        overrides = data.get("inpaint") or {}
        data["inpaint"] = {**defaults["inpaint"], **overrides}
        if "lama_model_path" not in overrides:
            data["inpaint"]["lama_model_path"] = str(ROOT / defaults["inpaint"]["lama_model_path"])

    def resolve(value):
        return (path.parent / value).resolve()

    source = Path(input_dir).resolve() if input_dir else resolve(data["input"]["directory"])
    if direct:
        output = Path(output_dir).resolve() if output_dir else resolve(data["output"]["directory"])
    elif run_dir:
        run_dir = Path(run_dir).resolve()
        output, reports, logs, state = (run_dir / name for name in
                                        ("output", "reports", "logs", "state"))
        output, reports, logs, state = (p.resolve() for p in (output, reports, logs, state))
    else:
        output = resolve(data["paths"].get("staged_output", data["output"]["directory"]))
    if direct or not run_dir:
        reports, logs, state = (resolve(data["paths"][key]) for key in ("reports", "logs", "state"))

    paths = (source, output) if direct else (source, output, reports, logs, state)
    for index, directory in enumerate(paths):
        for other in paths[index + 1:]:
            if directory.is_relative_to(other) or other.is_relative_to(directory):
                raise ValueError(f"输入和各产物目录必须彼此分离：{directory}、{other}")
    if not data["output"]["preserve_structure"]:
        raise ValueError("当前版本要求 output.preserve_structure: true")
    for key in ("det_model_dir", "rec_model_dir", "rec_char_dict", "windows_model_temp_dir"):
        if data["ocr"].get(key):
            data["ocr"][key] = str(resolve(data["ocr"][key]))
    repair = data["inpaint"]
    repair["lama_model_path"] = str(resolve(repair["lama_model_path"]))
    if repair.get("lama_unavailable") == "review":
        repair["lama_unavailable"] = "fail"
    quality = data["quality"]
    if "max_mask_ratio" not in quality:
        quality["max_mask_ratio"] = quality.get("review_threshold", 0.05)
    validate_repair(data, repair)
    tile_size, overlap = (data["ocr"][key] for key in ("tile_size", "tile_overlap"))
    if tile_size < 32 or not 0 <= overlap < tile_size:
        raise ValueError("OCR 分块需满足 tile_size ≥ 32、0 ≤ tile_overlap < tile_size")
    if min(data["processing"]["workers"], data["processing"]["batch_size"],
           data["quality"]["html_page_size"], data["quality"]["preview_width"]) < 1:
        raise ValueError("线程数、批次大小、预览宽度和 HTML 分页大小必须为正数")
    if not 0 <= quality["max_mask_ratio"] <= 1:
        raise ValueError("掩膜面积阈值需介于 0 与 1")
    box_options = data["direct"]
    roi = box_options["left_text_roi"]
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4
            or not all(isinstance(value, (int, float)) for value in roi)
            or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
        raise ValueError("direct.left_text_roi 需为 [左, 上, 右, 下]，坐标取图像宽高的 0–1 比例")
    padding = box_options["text_box_padding"]
    if (not isinstance(padding, int) or not 0 <= padding <= 32
            or not 0 < box_options["max_text_box_ratio"] <= box_options["max_text_area_ratio"] < 1):
        raise ValueError("直接修复的文字框扩边需为 0–32 像素，面积阈值需满足单框 ≤ 合计 < 1")
    return Settings(data, source, output, reports, logs, state)


def validate_repair(data, config):
    choices = {
        "mode": {"opencv", "hybrid", "lama"},
        "default_backend": {"opencv", "lama"},
        "opencv_method": {"telea", "ns"},
        "lama_unavailable": {"opencv", "fail"},
    }
    for name, options in choices.items():
        if config[name] not in options:
            raise ValueError(f"inpaint.{name} 取值应为 {', '.join(sorted(options))}")
    device = data["processing"]["device"]
    if device not in ("auto", "cpu", "cuda") and not (
            isinstance(device, str) and device.startswith("cuda:") and device[5:].isdigit()):
        raise ValueError("processing.device 需为 auto、cpu、cuda 或 cuda:序号")
    if not 98 <= data["output"]["jpeg_quality"] <= 100:
        raise ValueError("output.jpeg_quality 需为 98–100")
    if data["output"]["image_format"] not in ("preserve", "png", "jpg", "jpeg", "bmp", "tif", "tiff"):
        raise ValueError("output.image_format 不受支持")
    if (config["lama_tile_size"] < 64 or not 0 <= config["lama_context"] < config["lama_tile_size"] / 2
            or config["lama_cpu_threads"] < 1 or not 0 < config["opencv_radius"] <= 100
            or not 3 <= config["texture_context_radius"] <= 64):
        raise ValueError("修复半径、LaMa 分块、CPU 线程数或纹理邻域配置无效")
    for name in ("lama_component_ratio", "opencv_max_mask_ratio", "texture_min_mask_ratio",
                 "texture_edge_density"):
        if not 0 <= config[name] <= 1:
            raise ValueError(f"inpaint.{name} 需介于 0 与 1")
