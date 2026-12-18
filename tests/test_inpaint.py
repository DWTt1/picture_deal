from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from core.config import ROOT, load_settings
from core.database import Database
from core.pipeline import outputs
from core.repair_tasks import clean_batch, repair_outputs
from modules.image_loader import decode_image, save_image
from modules.inpaint_lama import Lama, LamaUnavailable
from modules.inpaint_opencv import inpaint
from modules.inpaint_router import InpaintRouter, choose_backend, mask_features
from modules.quality_checker import validate_repair_result
from modules.repair_image import encode_repair

CONFIG = load_settings(ROOT / "config.yaml")["inpaint"]


def scene():
    height, width = 145, 219
    background = np.zeros((height, width, 3), np.uint8)
    background[:] = (37, 83, 125)
    mask = np.zeros((height, width), np.uint8)
    cv2.line(mask, (40, 61), (151, 61), 255, 2)
    image = background.copy()
    image[mask != 0] = (250, 250, 250)
    return background, image, mask


@pytest.mark.parametrize("method", ["telea", "ns"])
def test_opencv_preserves_outside_pixels_and_improves_synthetic_patch(method):
    target, image, mask = scene()
    repaired = inpaint(image, mask, method, 3)
    zone = mask != 0
    assert np.array_equal(image[~zone], repaired[~zone])
    assert np.mean(cv2.absdiff(repaired, target)[zone]) < 5
    validate_repair_result(image, mask, repaired)


def test_router_separates_thin_mask_from_complex_or_wide_patch():
    _, image, thin = scene()
    features = mask_features(image, thin, CONFIG)
    assert choose_backend(features, CONFIG)[0] == "opencv"
    assert features["nearby_edge_density"] == 0
    wide = np.zeros_like(thin)
    wide[65:86, 60:83] = 255
    assert choose_backend(mask_features(image, wide, CONFIG), CONFIG)[0] == "lama"
    medium = dict(features, radius_p90_px=4, radius_max_px=6, mask_ratio=.014,
                  largest_component_ratio=.003)
    assert choose_backend(dict(medium, nearby_edge_density=0.20), CONFIG)[0] == "lama"
    assert choose_backend(dict(medium, nearby_edge_density=0.01), CONFIG)[0] == "opencv"


def test_missing_weights_failure_or_hybrid_fallback(tmp_path):
    _, image, mask = scene()
    mask[70:97, 80:107] = 255
    settings = load_settings(ROOT / "config.yaml")
    settings["inpaint"].update(lama_enabled=True, lama_model_path=str(tmp_path / "missing.pt"),
                               lama_unavailable="fail")
    with ExitStack() as locks:
        router = InpaintRouter(settings, locks, None)
        with pytest.raises(LamaUnavailable, match="缺少本地"):
            router.repair(image, mask)
    settings["inpaint"]["lama_unavailable"] = "opencv"
    with ExitStack() as locks:
        result = InpaintRouter(settings, locks, None).repair(image, mask)
    assert result.algorithm == "opencv-telea"
    assert "缺少本地" in result.reason


def test_lama_crop_composition_preserves_known_pixels():
    _, image, mask = scene()
    adapter = object.__new__(Lama)
    adapter.config = dict(lama_tile_size=80, lama_context=8)
    adapter._predict = lambda local, _: np.full_like(local, 17)
    fixed = adapter._run(image, mask)
    assert np.array_equal(fixed[mask == 0], image[mask == 0])
    assert np.all(fixed[mask > 0] == 17)


@pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
def test_lossless_encoding_keeps_color_alpha_and_dimensions(tmp_path, fmt):
    _, image, _ = scene()
    raw = Image.new("RGBA", (image.shape[1], image.shape[0]), (125, 83, 37, 173))
    source = BytesIO()
    raw.save(source, fmt)
    path = tmp_path / ("测试.png" if fmt == "PNG" else "测试.tiff")
    encode_repair(path, source.getvalue(), image, 98)
    with Image.open(path) as reopened:
        assert reopened.format == fmt
        assert reopened.size == raw.size
        assert np.all(np.asarray(reopened)[..., 3] == 173)
    assert np.array_equal(decode_image(path.read_bytes()).bgr, image)


def save_detection(settings, relative, image, mask, status="detected", legacy=False):
    source = settings.source / relative
    save_image(source, image)
    original = source.read_bytes()
    data_hash = sha256(original).hexdigest()
    detection_path = outputs(settings.output, relative)
    save_image(detection_path["final"], mask)
    settings_hash = "old-approved-profile" if legacy else settings.fingerprint()
    height, width = mask.shape
    stats = dict(width=width, height=height, channels=3, ocr_count=1,
                 telemetry_count=1, red_box_count=0, mask_ratio=np.count_nonzero(mask) / mask.size)
    data = dict(**stats, file=relative.as_posix(), file_hash=data_hash, config_hash=settings_hash,
                status=status, red_boxes=[], exif_orientation=1)
    if not legacy:
        data["mask_sha256"] = sha256(detection_path["final"].read_bytes()).hexdigest()
    detection_path["details"].parent.mkdir(parents=True, exist_ok=True)
    detection_path["details"].write_text(json.dumps(data), encoding="utf-8")
    with Database(settings.state / "tasks.sqlite3") as db:
        db.begin(relative.as_posix(), data_hash, len(original), settings_hash)
        db.finish(relative.as_posix(), status, 0, stats=stats)
    return original


def test_clean_only_validated_masks_resumes_and_rejects_modified_masks(tmp_path):
    source = tmp_path / "input"
    settings = load_settings(ROOT / "config.yaml", source, tmp_path / "run")
    settings["ocr"]["enabled"] = False
    _, image, mask = scene()
    older, current = Path("a/历史.png"), Path("b/当前.png")
    before = save_detection(settings, older, image, mask, legacy=True)
    save_detection(settings, current, image, mask)
    save_detection(settings, Path("c/旧状态.png"), image, mask, status="review")
    save_detection(settings, Path("d/空.png"), image, mask * 0)
    result = clean_batch(settings)
    assert result["cleaned"] == 3
    assert result["empty_mask"] == 1
    assert (source / older).read_bytes() == before
    paths = repair_outputs(settings, older)
    assert paths["comparison"].is_file()
    repaired = decode_image(paths["cleaned"].read_bytes()).bgr
    assert np.array_equal(repaired[mask == 0], image[mask == 0])
    assert clean_batch(settings)["skipped"] == 3
    with Database(settings.state / "tasks.sqlite3") as db:
        assert db.rows()[older.as_posix()]["status"] == "cleaned"
        assert db.repair_rows()[older.as_posix()]["algorithm"] == "opencv-telea"

    target = outputs(settings.output, current)["final"]
    # Same area and shape. The SHA-256 detects a change that an area check would miss.
    save_image(target, np.roll(mask, 1, axis=0))
    assert clean_batch(settings)["failed"] == 1
    assert not repair_outputs(settings, current)["cleaned"].is_file()
    assert "掩膜文件已变化" in (settings.reports / "clean-index.html").read_text(encoding="utf-8")
    assert not (settings.reports / "clean-review.html").exists()
    save_image(outputs(settings.output, older)["final"], np.roll(mask, 1, axis=0))
    assert clean_batch(settings)["failed"] == 2
    assert clean_batch(settings)["failed"] == 2


def test_source_change_blocks_clean(tmp_path):
    settings = load_settings(ROOT / "config.yaml", tmp_path / "input", tmp_path / "run")
    settings["ocr"]["enabled"] = False
    _, image, mask = scene()
    relative = Path("src.png")
    save_detection(settings, relative, image, mask)
    save_image(settings.source / relative, np.roll(image, 1, axis=0))
    assert clean_batch(settings)["failed"] == 1
    assert not repair_outputs(settings, relative)["cleaned"].is_file()


def test_quality_rejects_changes_to_unmasked_pixels():
    _, image, mask = scene()
    altered = image.copy()
    altered[0, 0] = 0
    with pytest.raises(ValueError, match="掩膜外"):
        validate_repair_result(image, mask, altered)
