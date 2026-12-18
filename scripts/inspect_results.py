import argparse
import csv
from hashlib import sha256
from html import escape
from io import StringIO
import json
from pathlib import Path
import sys

import cv2
import numpy as np

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.pipeline import outputs
from modules.image_loader import atomic_write, decode_image, save_image, scan_paths
from modules.report_generator import link, write_html


def metrics(tp, fp, fn):
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
    }


def read_binary(path):
    data = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if data is None:
        raise ValueError(f"掩膜无法读取：{path}")
    return data > 0


def sheet(image, truth, pred, repaired=None):
    panels = []
    height, width = image.shape[:2]
    scale = min(1, 480 / width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    panels_to_draw = [
        ("Input", image),
        ("Ground Truth Mask", cv2.cvtColor(np.uint8(truth) * 255, cv2.COLOR_GRAY2BGR)),
        ("Predicted Mask", cv2.cvtColor(np.uint8(pred) * 255, cv2.COLOR_GRAY2BGR)),
    ]
    if repaired is not None:
        panels_to_draw.append(("Repaired", repaired))
    for index, (label, panel) in enumerate(panels_to_draw):
        resized = cv2.resize(panel, size, interpolation=cv2.INTER_AREA)
        if index in (1, 2):
            resized = np.uint8(resized > 0) * 255
        tape = np.full((29, size[0], 3), (32, 39, 49), np.uint8)
        cv2.putText(tape, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                    (240, 246, 255), 1, cv2.LINE_AA)
        panels.append(np.vstack((tape, resized)))
    return np.hstack(panels)


def inspect(dataset, run_dir, result_dir, include_repairs=False):
    source, truth_dir = dataset / "input", dataset / "truth"
    result_dir = result_dir.resolve()
    output_dir = (run_dir / "output").resolve()
    page = result_dir / "index.html"
    rows, cards = [], []
    all_counts = np.zeros(3, dtype=np.int64)
    config_hash = json.loads((run_dir / "reports/summary.json").read_bytes())["config_hash"]
    repair_rows = {}
    if include_repairs:
        with (run_dir / "reports/clean-tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
            repair_rows = {row["path"]: row for row in csv.DictReader(stream) if row["status"] == "cleaned"}
    for path in scan_paths(source.resolve()):
        relative = path.relative_to(source.resolve())
        files = outputs(output_dir, relative)
        predicted = files["final"]
        snapshot = path.read_bytes()
        details = json.loads(files["details"].read_bytes())
        if (details["file_hash"] != sha256(snapshot).hexdigest()
                or details["config_hash"] != config_hash):
            raise ValueError(f"图像或配置已变化，请重新检测：{relative}")
        target = truth_dir / relative.parent / (relative.name + ".png")
        gt, pred = read_binary(target), read_binary(predicted)
        image = decode_image(snapshot).bgr
        if not (gt.shape == pred.shape == image.shape[:2]):
            raise ValueError(f"尺寸不一致：{relative}")
        tp, fp, fn = (np.count_nonzero(plane) for plane in (gt & pred, ~gt & pred, gt & ~pred))
        all_counts += (tp, fp, fn)
        scores = metrics(tp, fp, fn)
        rows.append(dict(file=relative.as_posix(), tp=tp, fp=fp, fn=fn,
                         gt_pixels=tp + fn, predicted_pixels=tp + fp, **scores))
        repaired = None
        row = repair_rows.get(relative.as_posix())
        if row is not None:
            if row["source_hash"] != details["file_hash"] or row["mask_hash"] != sha256(predicted.read_bytes()).hexdigest():
                raise ValueError(f"修复图和检测掩膜的来源不同：{relative}")
            repaired_path = output_dir / json.loads(row["artifacts"])["cleaned"]
            if not repaired_path.resolve().is_relative_to(output_dir):
                raise ValueError(f"修复图路径超出运行目录：{relative}")
            repaired = decode_image(repaired_path.read_bytes()).bgr
            if repaired.shape != image.shape:
                raise ValueError(f"修复图尺寸不一致：{relative}")
        comparison = result_dir / "compare" / relative.parent / (relative.name + ".png")
        save_image(comparison, sheet(image, gt, pred, repaired))
        formatted = " · ".join(f"{name} {value:.2%}" if value is not None else f"{name} —"
                               for name, value in scores.items())
        repair_link = f'　<a href="{link(repaired_path, page)}">修复图</a>' if repaired is not None else ""
        cards.append(f'<article><strong>{escape(relative.as_posix())}</strong><p>{formatted}'
                     f' · 误覆盖 {fp} 像素</p><img loading="lazy" src="{link(comparison, page)}" '
                     f'alt="原图与两个掩膜的对比"><a href="{link(target.resolve(), page)}">真值</a>'
                     f'　<a href="{link(predicted, page)}">预测全分辨率掩膜</a>{repair_link}</article>')
    if not rows:
        raise ValueError("未找到合成测试图像")
    aggregate = metrics(*map(int, all_counts))
    formatted = " · ".join(f"{name} {value:.2%}" if value is not None else f"{name} —"
                            for name, value in aggregate.items())
    write_html(page, "合成图掩膜验证",
               f'<p>全套图片按像素汇总 · {formatted}</p><p><a href="metrics.csv">像素统计 CSV</a>　'
               f'<a href="{link((run_dir / "reports/index.html").resolve(), page)}">检测结果</a></p>'
               + "".join(cards))
    csv_buffer = StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(result_dir / "metrics.csv", csv_buffer.getvalue().encode("utf-8-sig"))
    return aggregate


def main():
    parser = argparse.ArgumentParser(description="计算合成图掩膜定位指标，输出对比图和 HTML")
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/synthetic"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/synthetic/run"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/synthetic/evaluation"))
    parser.add_argument("--include-repairs", action="store_true", help="将通过检查的修复图加入对比")
    args = parser.parse_args()
    aggregate = inspect(args.dataset, args.run_dir, args.results, args.include_repairs)
    print(f"{aggregate}\n{args.results.resolve() / 'index.html'}")


if __name__ == "__main__":
    main()
