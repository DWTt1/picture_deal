from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys

import cv2
import numpy as np

from core.database import writer_lock
from core.config import ROOT
from core.pipeline import detection_details, outputs
from core.repair_tasks import repair_outputs
from modules.image_loader import artifact_path, atomic_write, decode_image, read_snapshot, save_image, scan_paths
from modules.inpaint_opencv import inpaint
from modules.mask_generator import Masks, red_masks
from modules.mask_validator import within_mask_limits
from modules.quality_checker import preview, repair_preview, validate_repair_result
from modules.repair_image import encode_repair
from modules import red_overlay_detector
from modules.red_overlay_detector import RedResult
from modules.telemetry_classifier import TelemetryResult
from modules.text_detector import PaddleAdapter, TextDetection, color_fraction, detect_in_crop


@dataclass
class Regions:
    masks: Masks
    texts: list[TextDetection]
    telemetry: TelemetryResult
    overlay: RedResult


def telemetry_boxes(shape, detections, options):
    mask = np.zeros(shape[:2], np.uint8)
    height, width = mask.shape
    padding = options["text_box_padding"]
    accepted = []
    for detection in detections:
        x, y, w, h = detection.bounds
        left, top = max(0, x - padding), max(0, y - padding)
        right, bottom = min(width, x + w + padding), min(height, y + h + padding)
        if (right - left) * (bottom - top) > mask.size * options["max_text_box_ratio"]:
            continue
        mask[top:bottom, left:right] = 255
        accepted.append(detection)
    if cv2.countNonZero(mask) > mask.size * options["max_text_area_ratio"]:
        mask.fill(0)
        accepted.clear()
    return mask, accepted


def locate_text_boxes(image, red, settings, adapter):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = settings["direct"]["left_text_roi"]
    left, top, right, bottom = int(x1 * width), int(y1 * height), ceil(x2 * width), ceil(y2 * height)
    boxes = detect_in_crop(image, (left, top, right, bottom), adapter.predict_boxes)
    candidates = []
    minimum_red = settings["red_overlay"]["min_label_red_fraction"]
    for item in boxes:
        red_fraction = color_fraction(red, item.polygon)
        if red_fraction > 0 and red_fraction >= minimum_red:
            continue
        x, y, w, h = item.bounds
        if (left > 0 and x <= left + 2 or top > 0 and y <= top + 2
                or right < width and x + w >= right - 2 or bottom < height and y + h >= bottom - 2):
            continue
        candidates.append(item)
    return boxes, candidates


def locate_red_text(image, red, config, adapter):
    if adapter is None or not (config["enabled"] and config["use_hsv"] and config["use_ocr_association"]):
        return []
    x, y, w, h = cv2.boundingRect(red)
    if not w or not h:
        return []
    height, width = red.shape
    padding = max(32, round(min(width, height) * 0.04))
    bounds = (max(0, x - padding), max(0, y - padding),
              min(width, x + w + padding), min(height, y + h + padding))
    return detect_in_crop(image, bounds, adapter.predict)


def repair_regions(image, settings, adapter):
    red_config = settings["red_overlay"]
    red = red_overlay_detector.red_pixels(image, red_config)
    boxes, candidates = [], []
    if adapter is not None and settings["telemetry"]["enabled"]:
        boxes, candidates = locate_text_boxes(image, red, settings, adapter)
    red_texts = locate_red_text(image, red, red_config, adapter)
    overlay = red_overlay_detector.detect(red, red_texts, red_config, image=image)
    text, accepted = telemetry_boxes(image.shape, candidates, settings["direct"])
    telemetry = TelemetryResult([accepted] if accepted else [])
    edges, labels = red_masks(red, overlay, settings["mask"])
    red_region = cv2.bitwise_or(edges, labels)
    if not within_mask_limits(image.shape, red_region, overlay.boxes, settings["quality"], settings["mask"],
                              labels=overlay.labels):
        edges.fill(0)
        labels.fill(0)
        overlay = RedResult()
    return Regions(Masks(text, edges, labels), boxes + red_texts, telemetry, overlay)


def artifact_paths(settings, relative):
    files = outputs(settings.output, relative)
    repair = repair_outputs(settings, relative)
    return {**files, "cleaned": repair["cleaned"], "comparison": repair["comparison"],
            "repair_details": repair["details"]}


def direct_signature(settings):
    options = settings["inpaint"]
    effective = {
        "direct": settings["direct"], "detector": settings.fingerprint(direct=True),
        "format": settings["output"]["image_format"], "jpeg_quality": settings["output"]["jpeg_quality"],
        "opencv": {key: value for key, value in options.items() if key.startswith("opencv_")},
    }
    digest = sha256(json.dumps(effective, sort_keys=True).encode())
    for path in ("core/direct_repair.py", "modules/inpaint_opencv.py", "modules/repair_image.py",
                 "modules/quality_checker.py"):
        digest.update((ROOT / path).read_bytes())
    return digest.hexdigest()


def read_record(path, relative):
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    if (isinstance(record, dict) and record.get("mode") == "direct" and record.get("file") == relative
            and isinstance(record.get("artifacts"), dict)
            and all(isinstance(value, str) for value in record["artifacts"].values())):
        return record
    return {}


def complete(previous, settings, files, source_hash, profile):
    if (previous.get("status") not in ("cleaned", "unchanged")
            or previous.get("file_hash") != source_hash
            or previous.get("repair_config_hash") != profile):
        return False
    return (set(previous["artifacts"]) == set(files) and all(
        file.is_file() and file.relative_to(settings.output).as_posix() == previous["artifacts"][name]
        for name, file in files.items()
    ))


def store_json(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))


def write_result(settings, relative, files, snapshot, loaded, adapter, profile):
    original, source_hash = snapshot
    image = loaded.bgr
    regions = repair_regions(image, settings, adapter)
    masks = regions.masks
    red = masks.red_box
    final = cv2.bitwise_or(masks.text, red)
    affected = cv2.countNonZero(final)
    changed = affected > 0
    options = settings["inpaint"]
    repaired = inpaint(image, final, options["opencv_method"], options["opencv_radius"]) if changed else image
    if changed:
        validate_repair_result(image, final, repaired)
    artifacts = {name: file.relative_to(settings.output).as_posix() for name, file in files.items()}
    record = {
        "mode": "direct", "file": relative.as_posix(), "file_hash": source_hash,
        "repair_config_hash": profile, "artifacts": artifacts, "status": "pending",
    }
    # Reserve this image's artifact paths before publishing files so an interrupted run can resume.
    store_json(files["repair_details"], record)
    for name, mask in (("text", masks.text), ("edges", masks.edges), ("labels", masks.labels), ("red_box", red)):
        save_image(files[name], mask)
    mask_hash = sha256(save_image(files["final"], final)).hexdigest()
    settings_quality = settings["quality"]
    detection_preview = preview(image, final, regions.overlay.boxes, settings_quality)
    comparison = repair_preview(image, final, repaired, settings_quality)
    save_image(files["preview"], detection_preview)
    save_image(files["comparison"], comparison)

    details = detection_details(
        relative, loaded, source_hash, profile, regions.texts, regions.telemetry, regions.overlay,
        affected / final.size,
    )
    details["mask_sha256"] = mask_hash
    store_json(files["details"], details)
    output = settings["output"]
    if changed or output["image_format"] != "preserve":
        encode_repair(files["cleaned"], original, repaired, output["jpeg_quality"])
    else:
        atomic_write(files["cleaned"], original)
    record.update(
        status="cleaned" if changed else "unchanged",
        mask_sha256=mask_hash, algorithm=f'opencv-{options["opencv_method"]}' if changed else None,
        device="cpu" if changed else None,
    )
    store_json(files["repair_details"], record)
    return changed


def show_batch_progress(message, counters):
    counts = (f'已修复 {counters["repaired"]} · 原样 {counters["unchanged"]} · '
              f'跳过 {counters["skipped_existing"]} · 失败 {counters["failed"]}')
    print(f"{message}  |  {counts}", file=sys.stderr, flush=True)


def repair_batch(settings, limit=None, *, resume=None, progress=False):
    if not settings.source.is_dir():
        raise ValueError(f"输入目录不存在：{settings.source}")
    overwrite = settings["output"]["overwrite"] if resume is None else not resume
    counters = Counter()
    profile = direct_signature(settings)
    adapter = None
    red_config = settings["red_overlay"]
    use_ocr = settings["ocr"]["enabled"] and (settings["telemetry"]["enabled"] or (
        red_config["enabled"] and red_config["use_hsv"] and red_config["use_ocr_association"]
    ))
    source_paths = scan_paths(settings.source, settings["input"]["recursive"])
    if progress:
        print("正在扫描输入目录…", file=sys.stderr, flush=True)
        source_paths = list(source_paths)
        total = len(source_paths)
        limit_text = f"，本轮最多尝试 {limit} 张" if limit is not None else ""
        print(f"找到 {total} 张图片{limit_text}", file=sys.stderr, flush=True)
    lock_path = artifact_path(settings.output, "", Path(".run-lock.sqlite3"), "")
    with writer_lock(lock_path):
        for path in artifact_paths(settings, Path("sample.jpg")).values():
            path.parent.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(source_paths, start=1):
            if limit is not None and counters["attempted"] >= limit:
                break
            relative = path.relative_to(settings.source)
            if progress:
                show_batch_progress(f"第 {index}/{total} 张 {relative}", counters)
            try:
                files = artifact_paths(settings, relative)
                planned = {file.relative_to(settings.output).as_posix(): file for file in files.values()}
                previous = read_record(files["repair_details"], relative.as_posix())
                owned = set((previous.get("artifacts") or {}).values())
                snapshot = read_snapshot(path)
                if not overwrite and complete(previous, settings, files, snapshot[1], profile):
                    counters["skipped_existing"] += 1
                    continue
                conflict = next((file for value, file in planned.items() if value not in owned
                                 and (file.exists() or file.is_symlink())), None)
                if conflict is not None and not overwrite:
                    raise FileExistsError(f"已有其他流程的产物 {conflict}。请使用新的输出目录或 --no-resume")
                loaded = decode_image(snapshot[0])
            except Exception as error:
                counters["attempted"] += 1
                counters["failed"] += 1
                print(f"处理失败 {relative}：{error}", file=sys.stderr)
                continue
            counters["attempted"] += 1
            if adapter is None and use_ocr:
                adapter = PaddleAdapter(settings["ocr"])
            try:
                changed = write_result(settings, relative, files, snapshot, loaded, adapter, profile)
                counters["repaired" if changed else "unchanged"] += 1
            except Exception as error:
                counters["failed"] += 1
                print(f"处理失败 {relative}：{error}", file=sys.stderr)
    if progress:
        visited = counters["attempted"] + counters["skipped_existing"]
        show_batch_progress(f"本轮结束，已检查 {visited}/{total} 张", counters)
    return {"output": str(settings.output), **counters}
