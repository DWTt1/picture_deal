from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import logging
from pathlib import Path
from time import perf_counter

from core.database import Database, writer_lock
from core.pipeline import Pipeline, expected_outputs, outputs
from modules.image_loader import image_info, read_snapshot, scan_paths
from modules.report_generator import report

logger = logging.getLogger("overlay")
ARTIFACT_COLLISION = "产物路径已有文件且缺少项目记录"


def scan(settings):
    formats, resolutions = Counter(), Counter()
    bad = 0
    for path in scan_paths(settings.source, settings["input"]["recursive"]):
        formats[path.suffix.lower()] += 1
        try:
            width, height, *_ = image_info(path)
            resolutions[f"{width}×{height}"] += 1
        except Exception as error:
            bad += 1
            logger.warning("扫描失败 %s：%s", path.relative_to(settings.source), error)
    return dict(total=sum(formats.values()), formats=dict(formats),
                resolutions=dict(resolutions), unreadable_headers=bad)


def read(path):
    try:
        buffer, digest = read_snapshot(path)
        return buffer, digest, len(buffer), None
    except OSError as error:
        return None, "", 0, str(error)


def process_batch(settings, db, paths, known, resume, run_limit, retry, config_hash):
    counters = Counter()
    pipeline = None
    batch_size = settings["processing"]["batch_size"]
    workers = min(settings["processing"]["workers"], batch_size)
    selected = (path for path in paths if not retry or
                known.get(path.relative_to(settings.source).as_posix(), {}).get("status") == "failed")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while run_limit is None or counters["attempted"] < run_limit:
            count = batch_size if run_limit is None else min(batch_size, run_limit - counters["attempted"])
            batch = list(islice(selected, count))
            if not batch:
                break
            for path, snapshot in zip(batch, executor.map(read, batch)):
                relative = path.relative_to(settings.source)
                key = relative.as_posix()
                previous = known.get(key, {})
                buffer, digest, size, read_error = snapshot
                try:
                    artifacts = outputs(settings.output, relative)
                    if (resume and not settings["output"]["overwrite"]
                            and previous.get("status") in ("detected", "cleaned")
                            and previous["config_hash"] == config_hash
                            and previous["file_hash"] == digest and read_error is None
                            and all(artifacts[name].is_file() for name in
                                    expected_outputs(settings))
                            and (not previous.get("mask_sha256")
                                 or read(artifacts["final"])[1] == previous["mask_sha256"])):
                        counters["skipped"] += 1
                        continue
                except ValueError:
                    artifacts = {}
                if pipeline is None and read_error is None and artifacts:
                    pipeline = Pipeline(settings)
                counters["attempted"] += 1
                start = perf_counter()
                db.begin(key, digest, size, config_hash)
                replaceable = (settings["output"]["overwrite"] or
                               previous and not (previous.get("error") or "").startswith(
                                   f"FileExistsError: {ARTIFACT_COLLISION}"))
                writing = False
                try:
                    if not artifacts:
                        raise ValueError("检测产物路径超出输出目录")
                    if not replaceable and any(file.exists() or file.is_symlink()
                                               for file in artifacts.values()):
                        raise FileExistsError(f"{ARTIFACT_COLLISION}：{relative}")
                    # Clear stale project-generated artifacts before a new attempt.
                    for artifact in artifacts.values():
                        artifact.unlink(missing_ok=True)
                    if read_error is not None:
                        raise OSError(read_error)
                    writing = True
                    stats = pipeline.process(relative, buffer, digest, config_hash)
                    db.finish(key, "detected", perf_counter() - start, stats=stats)
                    counters["detected"] += 1
                    logger.info("已检测 %s mask=%.3f%%", key, stats["mask_ratio"] * 100)
                except Exception as error:
                    if writing:
                        for artifact in artifacts.values():
                            try:
                                artifact.unlink(missing_ok=True)
                            except OSError:
                                logger.warning("无法清理未完成的产物 %s", artifact)
                    db.finish(key, "failed", perf_counter() - start,
                              error=f"{type(error).__name__}: {error}")
                    counters["failed"] += 1
                    logger.exception("检测失败 %s", key)
    return dict(counters)


def detect_batch(settings, limit=None, resume=None, retry=False):
    if resume is None:
        resume = settings["processing"]["resume"]
    paths = list(scan_paths(settings.source, settings["input"]["recursive"]))
    for rel in ("cleaned", "masks/text", "masks/red_box", "masks/final", "preview"):
        directory = (settings.output / rel).resolve()
        if not directory.is_relative_to(settings.output):
            raise ValueError(f"产物路径超出输出目录：{directory}")
        directory.mkdir(parents=True, exist_ok=True)
    hash_value = settings.fingerprint()
    counters = {}
    with writer_lock(settings.output / ".run-lock.sqlite3"), writer_lock(
            settings.state / ".state-lock.sqlite3"), Database(settings.state / "tasks.sqlite3") as db:
        try:
            counters = process_batch(settings, db, paths, db.rows(), resume, limit, retry, hash_value)
        finally:
            active_paths = {path.relative_to(settings.source).as_posix() for path in paths}
            rows = [row for key, row in sorted(db.rows().items())
                    if key in active_paths and row["config_hash"] == hash_value
                    and row["status"] in ("pending", "detected", "cleaned", "failed")]
            report(settings, rows, counters, outputs, hash_value)
    return counters
