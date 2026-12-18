from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import math
from pathlib import Path
from time import perf_counter

import cv2

from core.config import ROOT
from core.database import DETECTION_RESULTS, Database, writer_lock
from core.pipeline import outputs
from modules import mask_validator, quality_checker
from modules.image_loader import artifact_path, atomic_write, decode_image, read_snapshot, save_image, scan_paths
from modules.inpaint_lama import weight_digest, weight_path
from modules.inpaint_router import InpaintRouter
from modules.red_overlay_detector import Box
from modules.text_detector import TextDetection
from modules.repair_image import encode_repair, read_mask
from modules.repair_report import report

logger = logging.getLogger("overlay")


def repair_signature(settings, weights):
    relevant = {**settings["inpaint"], "device": settings["processing"]["device"],
                "format": settings["output"]["image_format"],
                "jpeg_quality": settings["output"]["jpeg_quality"],
                "generate_preview": settings["quality"]["generate_preview"],
                "preview_width": settings["quality"]["preview_width"], "model_sha256": weights}
    packages = ["opencv-contrib-python", "numpy", "Pillow"]
    if settings["inpaint"]["lama_enabled"]:
        packages.append("torch")
    for name in packages:
        try:
            relevant[name] = version(name)
        except PackageNotFoundError:
            relevant[name] = None
    digest = sha256(json.dumps(relevant, sort_keys=True).encode())
    for path in ("core/repair_tasks.py", "modules/inpaint_lama.py", "modules/inpaint_opencv.py",
                 "modules/inpaint_router.py", "modules/repair_image.py", "modules/quality_checker.py"):
        digest.update((ROOT / path).read_bytes())
    return digest.hexdigest()


def repair_outputs(settings, relative):
    target = settings["output"]["image_format"]
    cleaned = artifact_path(settings.output, "cleaned", relative,
                            f".{target}" if target != "preserve" else "")
    return {
        "cleaned": cleaned,
        "comparison": artifact_path(settings.output, "compare", relative, ".jpg"),
        "details": artifact_path(settings.output, "repair_details", relative, ".json"),
    }


def validated_mask(settings, relative, row, detector_hash):
    source, source_hash = read_snapshot(settings.source / relative)
    if source_hash != row["file_hash"] or len(source) != row["file_size"]:
        raise ValueError("原图内容已变化")
    paths = outputs(settings.output, relative)
    details = json.loads(paths["details"].read_bytes())
    encoded, mask_hash = read_snapshot(paths["final"])
    if (details["file"] != relative.as_posix() or details["file_hash"] != source_hash
            or details["config_hash"] != row["config_hash"] or details["status"] not in DETECTION_RESULTS):
        raise ValueError("检测详情与当前原图或 SQLite 记录不一致")
    recorded = details.get("mask_sha256")
    attested = row.get("mask_sha256")
    if any(digest and digest != mask_hash for digest in (recorded, attested)):
        raise ValueError("掩膜文件已变化")
    if recorded and detector_hash != row["config_hash"]:
        raise ValueError("检测配置或实现已变化")
    loaded = decode_image(source)
    mask = read_mask(encoded)
    if (mask.shape != loaded.bgr.shape[:2]
            or (loaded.width, loaded.height) != (row["width"], row["height"])
            or (loaded.width, loaded.height) != (details["width"], details["height"])
            or loaded.exif_orientation != details.get("exif_orientation", loaded.exif_orientation)):
        raise ValueError("原图、掩膜和检测记录的坐标或尺寸不一致")
    ratio = cv2.countNonZero(mask) / mask.size
    if not math.isclose(ratio, row["mask_ratio"], rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("掩膜面积与 SQLite 记录不一致")
    boxes = [Box(tuple(data["xyxy"]), data["confidence"], data["thickness"]) for data in details["red_boxes"]]
    labels = [TextDetection(**item) for item in details.get("red_labels", [])]
    if not mask_validator.within_mask_limits(loaded.bgr.shape, mask, boxes, settings["quality"], settings["mask"],
                                             labels=labels):
        raise ValueError("掩膜超出自动修复的面积限制")
    return source, loaded.bgr, mask, mask_hash, bool(recorded)


def previous_paths(settings, previous):
    paths = set()
    for value in json.loads(previous.get("artifacts") or "{}").values():
        relative = Path(value)
        allowed = relative.parts[:1] in (("cleaned",), ("compare",), ("repair_details",))
        if allowed and not relative.is_absolute():
            path = settings.output / relative
            if not (path.resolve().is_relative_to(settings.output) and ".." not in relative.parts):
                raise ValueError(f"不安全的已有修复产物路径 {value}")
            paths.add(path)
    return paths


def remember_paths(settings, files):
    return json.dumps({name: path.relative_to(settings.output).as_posix()
                       for name, path in files.items()}, ensure_ascii=False)


def process_image(settings, db, relative, row, previous, signature, detector_hash, router, resume):
    key = relative.as_posix()
    start = perf_counter()
    snapshot = None
    validation_error = None
    mask_hash = None
    try:
        snapshot = validated_mask(settings, relative, row, detector_hash)
        _, _, mask, mask_hash, _ = snapshot
        db.attest_mask(key, mask_hash)
        if not cv2.countNonZero(mask):
            return "empty_mask"
    except (OSError, ValueError, cv2.error, TypeError, KeyError) as error:
        validation_error = error

    files = repair_outputs(settings, relative)
    owned = previous_paths(settings, previous)
    required = {"cleaned", "details"}
    if settings["quality"]["generate_preview"]:
        required.add("comparison")
    if (validation_error is None and resume and not settings["output"]["overwrite"]
            and previous.get("status") == "cleaned" and previous["signature"] == signature
            and previous["source_hash"] == row["file_hash"] and previous["mask_hash"] == mask_hash
            and previous["detector_hash"] == row["config_hash"]
            and all(files[name].is_file() and files[name] in owned for name in required)):
        return "skipped"

    occupied = [path for path in files.values() if path not in owned
                and (path.exists() or path.is_symlink())]
    if occupied and not settings["output"]["overwrite"]:
        db.begin_repair(key, signature, row["file_hash"], mask_hash, row["config_hash"],
                        previous.get("artifacts", "{}"))
        db.finish_repair(key, "failed", perf_counter() - start, f"修复产物路径已有文件：{occupied[0]}")
        return "failed"

    db.begin_repair(key, signature, row["file_hash"], mask_hash, row["config_hash"],
                    remember_paths(settings, files))
    status, algorithm, device = "failed", None, None
    details = {"file": key, "file_hash": row["file_hash"], "mask_sha256": mask_hash,
               "detector_hash": row["config_hash"], "repair_config_hash": signature}
    notes = []
    try:
        for path in owned.union(files.values()):
            path.unlink(missing_ok=True)
        if validation_error is not None:
            raise validation_error
        source, image, mask, _, digest_verifiable = snapshot
        details["detector_recorded_mask_digest"] = digest_verifiable
        repair = router.repair(image, mask)
        algorithm, device = repair.algorithm, repair.device
        quality_checker.validate_repair_result(image, mask, repair.image)
        details.update(device=device, algorithm=algorithm, routing=repair.reason, features=repair.features)
        if settings["quality"]["generate_preview"]:
            comparison = quality_checker.repair_preview(image, mask, repair.image, settings["quality"])
            save_image(files["comparison"], comparison)
        encode_repair(files["cleaned"], source, repair.image, settings["output"]["jpeg_quality"])
        status = "cleaned"
    except Exception as error:
        logger.exception("修复失败 %s", key)
        status = "failed"
        notes.append(f"{type(error).__name__}: {error}")

    try:
        if status != "cleaned":
            files["cleaned"].unlink(missing_ok=True)
        details.update(status=status, notes=notes)
        atomic_write(files["details"], json.dumps(details, ensure_ascii=False, indent=2).encode())
    except OSError as error:
        logger.exception("无法提交修复产物 %s", key)
        files["cleaned"].unlink(missing_ok=True)
        status = "failed"
        notes.append(str(error))
    note = "；".join(notes) or details.get("routing", "")
    db.finish_repair(key, status, perf_counter() - start, note, algorithm, device)
    log = logger.info if status == "cleaned" else logger.warning
    log("%s %s %s %s", status, key, algorithm or "", note)
    return status


def clean_batch(settings, limit=None, resume=None):
    if resume is None:
        resume = settings["processing"]["resume"]
    if not (settings.state / "tasks.sqlite3").is_file():
        raise ValueError("缺少 detect 生成的检测任务库")

    model_path = weight_path(settings["inpaint"])
    weights = None
    if settings["inpaint"]["lama_enabled"] and model_path.is_file():
        try:
            weights = weight_digest(model_path)
        except OSError as error:
            logger.warning("无法读取 LaMa 权重 %s：%s", model_path, error)
    signature = repair_signature(settings, weights)
    counters = Counter()
    detector_hash = settings.fingerprint()
    with ExitStack() as locks:
        locks.enter_context(writer_lock(settings.output / ".run-lock.sqlite3"))
        locks.enter_context(writer_lock(settings.state / ".state-lock.sqlite3"))
        db = locks.enter_context(Database(settings.state / "tasks.sqlite3"))
        tasks, repairs = db.rows(), db.repair_rows()
        router = InpaintRouter(settings, locks, weights)
        active = {path.relative_to(settings.source).as_posix() for path in
                  scan_paths(settings.source, settings["input"]["recursive"])}
        counters["without_detection"] = sum(
            tasks.get(key, {}).get("status") not in DETECTION_RESULTS for key in active
        )
        candidates = (key for key in sorted(active) if tasks.get(key, {}).get("status") in DETECTION_RESULTS)
        try:
            for key in candidates:
                if limit is not None and counters["attempted"] >= limit:
                    break
                try:
                    outcome = process_image(settings, db, Path(key), tasks[key],
                                            repairs.get(key, {}), signature, detector_hash, router, resume)
                except (OSError, ValueError) as error:
                    logger.exception("无法保存修复产物 %s", key)
                    owned = repairs.get(key, {}).get("artifacts", "{}")
                    db.begin_repair(key, signature, tasks[key]["file_hash"], None, tasks[key]["config_hash"], owned)
                    db.finish_repair(key, "failed", 0, str(error))
                    outcome = "failed"
                counters[outcome] += 1
                if outcome not in ("empty_mask", "skipped"):
                    counters["attempted"] += 1
        finally:
            rows = [row for key, row in sorted(db.repair_rows().items())
                    if key in active and key in tasks and tasks[key]["status"] in DETECTION_RESULTS
                    and row["status"] in ("pending", "cleaned", "failed")
                    and row["signature"] == signature and row["source_hash"] == tasks[key]["file_hash"]
                    and row["detector_hash"] == tasks[key]["config_hash"]]
            report(settings, rows, dict(counters))
    return dict(counters)
