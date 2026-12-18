from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import direct_repair
from core.config import ROOT, load_settings
from main import main
from modules.image_loader import decode_image, save_image
from modules.repair_image import read_mask
from modules.text_detector import TextDetection


def box(text, x1, y1, x2, y2, confidence=0.99):
    return TextDetection(text, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], confidence)


class SampleOCR:
    def predict_boxes(self, image):
        assert image.shape[:2] == (288, 589)
        return [TextDetection("", [[16, 20], [140, 24], [137, 37], [19, 35]], 0.95)]

    def predict(self, image):
        assert image.shape[:2] == (209, 317)
        return [box("fire 0.8", 39, 28, 142, 51)]


def sample():
    image = np.full((720, 1280, 3), (78, 90, 88), np.uint8)
    cv2.putText(image, "30.8 C", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 2)
    cv2.putText(image, "EXIT", (22, 322), cv2.FONT_HERSHEY_SIMPLEX, .6, (245, 245, 245), 2)
    cv2.putText(image, "Fire 0.8", (214, 81), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
    cv2.rectangle(image, (205, 91), (455, 209), (0, 0, 255), 2)
    cv2.circle(image, (330, 140), 12, (16, 25, 242), -1)
    return image


def test_uses_unrecognized_ocr_rectangle_and_preserves_red_box_interior(tmp_path):
    settings = load_settings(ROOT / "config.yaml", tmp_path / "input", direct=True,
                             output_dir=tmp_path / "result")
    image = sample()
    mask = direct_repair.repair_regions(image, settings, SampleOCR()).masks.final
    # A non-white background point inside the text box is part of the inpaint region.
    assert mask[30, 132] == 255
    assert mask[18, 65] == 255
    assert mask[17, 143] == 255
    assert mask[319, 40] == 0
    assert mask[91, 366] == 255
    assert mask[140, 330] == 0
    assert np.any(mask[66:85, 215:300])


def test_direct_command_keeps_source_and_writes_all_artifacts(tmp_path, monkeypatch, capsys):
    source, target = tmp_path / "原图", tmp_path / "修复 结果"
    relative = Path("相机 A") / "测试.png"
    image = sample()
    save_image(source / relative, image)
    before = (source / relative).read_bytes()
    damaged = source / "坏图.jpg"
    damaged.write_bytes(b"broken")
    monkeypatch.setattr(direct_repair, "PaddleAdapter", lambda settings: SampleOCR())
    assert main([str(source), str(target)]) == 1
    captured = capsys.readouterr()
    assert "处理失败 坏图.jpg" in captured.err
    assert "第 1/2 张 坏图.jpg" in captured.err
    assert f"第 2/2 张 {relative}" in captured.err
    assert "已检查 2/2 张  |  已修复 1 · 原样 0 · 跳过 0 · 失败 1" in captured.err
    assert (source / relative).read_bytes() == before
    settings = load_settings(ROOT / "config.yaml", source, direct=True, output_dir=target)
    files = direct_repair.artifact_paths(settings, relative)
    assert all(file.is_file() for file in files.values())
    assert not (target / relative).exists()
    repaired = decode_image(files["cleaned"].read_bytes()).bgr
    assert repaired.shape == image.shape
    assert np.array_equal(repaired[135:150, 325:335], image[135:150, 325:335])
    assert np.array_equal(repaired[304:324, 18:122], image[304:324, 18:122])
    assert np.count_nonzero(np.all(repaired[20:38, 16:141] > 230, axis=2)) == 0

    combined = read_mask(files["final"].read_bytes())
    assert np.array_equal(combined, read_mask(files["text"].read_bytes()) |
                          read_mask(files["red_box"].read_bytes()))
    assert np.array_equal(repaired[combined == 0], image[combined == 0])
    manifest = json.loads(files["repair_details"].read_bytes())
    assert manifest["mask_sha256"] == sha256(files["final"].read_bytes()).hexdigest()
    assert manifest["status"] == "cleaned"

    damaged.unlink()
    assert main([str(source), str(target)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["skipped_existing"] == 1
    assert "已检查 1/1 张  |  已修复 0 · 原样 0 · 跳过 1 · 失败 0" in captured.err
    files["preview"].unlink()
    assert main([str(source), str(target)]) == 0
    assert files["preview"].is_file()


def test_cropped_text_candidate_does_not_block_output(tmp_path, monkeypatch, capsys):
    class UncertainOCR(SampleOCR):
        def predict_boxes(self, image):
            width = image.shape[1]
            return [*super().predict_boxes(image), box("", width - 41, 190, width - 1, 212)]

    source, target = tmp_path / "input", tmp_path / "result"
    relative = Path("sample.png")
    image = sample()
    save_image(source / relative, image)
    monkeypatch.setattr(direct_repair, "PaddleAdapter", lambda settings: UncertainOCR())
    assert main([str(source), str(target)]) == 0
    settings = load_settings(ROOT / "config.yaml", source, direct=True, output_dir=target)
    files = direct_repair.artifact_paths(settings, relative)
    assert all(file.is_file() for file in files.values())
    manifest = json.loads(files["repair_details"].read_bytes())
    assert manifest["status"] == "cleaned"
    assert json.loads(files["details"].read_bytes())["status"] == "detected"
    assert not (target / "review").exists()
    captured = capsys.readouterr()
    assert "第 1/1 张 sample.png" in captured.err
    assert "失败 0" in captured.err
    assert json.loads(captured.out)["repaired"] == 1
    repaired = decode_image(files["cleaned"].read_bytes()).bgr
    assert np.array_equal(repaired[190:213, 548:589], image[190:213, 548:589])


def test_progress_reports_input_total_and_limit_excludes_resumed_images(tmp_path, monkeypatch, capsys):
    source, target = tmp_path / "input", tmp_path / "result"
    image = sample()
    for name in ("01.png", "02.png", "03.png"):
        save_image(source / name, image)
    monkeypatch.setattr(direct_repair, "PaddleAdapter", lambda settings: SampleOCR())
    args = [str(source), str(target), "--limit", "1"]
    assert main(args) == 0
    capsys.readouterr()

    assert main(args) == 0
    captured = capsys.readouterr()
    assert "找到 3 张图片，本轮最多尝试 1 张" in captured.err
    assert "第 1/3 张 01.png" in captured.err
    assert "第 2/3 张 02.png  |  已修复 0 · 原样 0 · 跳过 1 · 失败 0" in captured.err
    assert "已检查 2/3 张  |  已修复 1 · 原样 0 · 跳过 1 · 失败 0" in captured.err
    assert "03.png" not in captured.err
    assert json.loads(captured.out)["attempted"] == 1


def test_oversized_text_box_is_left_out():
    options = load_settings(ROOT / "config.yaml")["direct"]
    candidate = box("工作温度:30.8C", 5, 5, 440, 165)
    mask, accepted = direct_repair.telemetry_boxes((260, 520, 3), [candidate], options)
    assert not mask.any()
    assert not accepted


def test_no_red_text_ocr_without_red_pixels():
    settings = load_settings(ROOT / "config.yaml", direct=True)
    image = np.full((720, 1280, 3), 75, np.uint8)
    regions = direct_repair.repair_regions(image, settings, SampleOCR())
    assert len(regions.telemetry.accepted) == 1
    assert not regions.masks.red_box.any()


def test_configured_direct_output_is_separate_from_stage_output():
    direct = load_settings(ROOT / "config.yaml", direct=True)
    staged = load_settings(ROOT / "config.yaml")
    assert direct.output == ROOT / "repaired"
    assert staged.output == ROOT / "output"


def test_input_and_output_cannot_overlap(tmp_path):
    with pytest.raises(ValueError, match="彼此分离"):
        load_settings(ROOT / "config.yaml", tmp_path, direct=True, output_dir=tmp_path / "out")
