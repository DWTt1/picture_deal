from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core.config import ROOT, load_settings
from core.database import Database
from core.pipeline import outputs
from core.task_manager import detect_batch, scan
from modules.image_loader import decode_image
from modules.image_preprocessor import tiles
from modules.text_detector import TextDetection, detect_text, parse_v2, parse_v3


class FakeOCR:
    def predict(self, image):
        y, x = np.where(image[:, :, 0] > 200)
        if not x.size:
            return []
        return [TextDetection("电量：92%", [[x.min(), y.min()], [x.max(), y.min()],
                              [x.max(), y.max()], [x.min(), y.max()]], .9)]


@pytest.mark.parametrize("width,height", [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)])
def test_ocr_coordinate_map_dedupe(width, height):
    image = np.zeros((height, width, 3), np.uint8)
    x, y = ((1230, 220) if width > 1280 else (540, 220))
    image[y:y + 15, x:x + 30] = 255
    config = load_settings(ROOT / "config.yaml")["ocr"]
    results = detect_text(image, config, FakeOCR(), image[..., 0], image[..., 0] * 0)
    assert len(results) == 1
    assert results[0].bounds == (x, y, 30, 15)
    assert list(tiles(image, 1280, 128))[-1].x == max(0, width - 1280)


def test_ocr_v3_keeps_unrecognized_polygon():
    poly = [[1, 2], [17, 2], [17, 8], [1, 8]]
    other = [[23, 4], [37, 4], [37, 8], [23, 8]]
    result = list(parse_v3([{"rec_polys": [poly], "rec_texts": ["word"], "rec_scores": [.9],
                             "dt_polys": [poly, other]}]))
    assert [item.text for item in result] == ["word", ""]
    assert result[1].polygon == other


def test_ocr_v2_normalizes_recognition_output():
    poly = [[5, 5], [32, 5], [32, 16], [5, 16]]
    assert list(parse_v2([None, [(poly, ("电量", .81)), (poly, None)]])) == [
        TextDetection("电量", poly, .81), TextDetection("", poly, 0.0)]


def test_ocr_recovers_line_spanning_more_than_tile_overlap():
    image = np.zeros((720, 2560, 3), np.uint8)
    image[200:216, 990:1540] = 255
    config = load_settings(ROOT / "config.yaml")["ocr"]
    detections = detect_text(image, config, FakeOCR(), image[..., 0], image[..., 0] * 0)
    assert [text.bounds for text in detections] == [(990, 200, 550, 16)]


@pytest.mark.parametrize("fmt", ["JPEG", "TIFF", "PNG"])
def test_exif_orientation(fmt):
    raw = Image.new("RGB", (40, 25), (0, 0, 0))
    raw.paste((240, 30, 26), (0, 0, 15, 10))
    orientation = Image.Exif()
    orientation[274] = 6
    file = BytesIO()
    raw.save(file, fmt, exif=orientation)
    loaded = decode_image(file.getvalue())
    assert (loaded.stored_width, loaded.stored_height) == (40, 25)
    assert loaded.exif_orientation == 6
    assert loaded.bgr.shape == (40, 25, 3)
    assert loaded.bgr[3, 21, 2] > 150
    assert loaded.bgr[20, 3, 2] < 40


def test_batch_resume_retry_and_invalidation(tmp_path):
    source = tmp_path / "输入"
    source.mkdir()
    run_dir = tmp_path / "run"
    settings = load_settings(ROOT / "config.yaml", source, run_dir)
    settings["ocr"]["enabled"] = False
    relative = Path("相机 #1") / "正常.png"
    okay = source / relative
    okay.parent.mkdir()
    Image.new("RGB", (100, 75)).save(okay)
    before = okay.read_bytes()
    bad = source / "损坏.jpg"
    bad.write_bytes(b"broken")
    assert scan(settings)["unreadable_headers"] == 1
    counts = detect_batch(settings, limit=2)
    assert counts["detected"] == counts["failed"] == 1
    assert okay.read_bytes() == before
    assert outputs(settings.output, relative)["final"].is_file()
    assert "%23" in (settings.reports / "index.html").read_text(encoding="utf-8")
    Image.new("RGB", (90, 80)).save(bad, "JPEG")
    assert detect_batch(settings, retry=True)["detected"] == 1
    assert detect_batch(settings)["skipped"] == 2
    Image.new("RGB", (101, 75)).save(okay)
    assert detect_batch(settings)["detected"] == 1
    settings["mask"]["text_padding_ratio"] = .08
    assert detect_batch(settings)["detected"] == 2
    outputs(settings.output, relative)["final"].unlink()
    assert detect_batch(settings)["detected"] == 1
    with Database(settings.state / "tasks.sqlite3") as db:
        assert db.rows()[relative.as_posix()]["width"] == 101


def test_output_never_inside_input(tmp_path):
    with pytest.raises(ValueError, match="彼此分离"):
        load_settings(ROOT / "config.yaml", tmp_path, tmp_path / "run")


def test_does_not_replace_preexisting_unmanaged_artifact(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    image_path = Path("sample.png")
    Image.new("RGB", (100, 75)).save(source / image_path)
    settings = load_settings(ROOT / "config.yaml", source, tmp_path / "run")
    settings["ocr"]["enabled"] = False
    mask = outputs(settings.output, image_path)["final"]
    mask.parent.mkdir(parents=True)
    mask.write_bytes(b"existing data")
    assert detect_batch(settings)["failed"] == 1
    assert detect_batch(settings, retry=True)["failed"] == 1
    assert mask.read_bytes() == b"existing data"
