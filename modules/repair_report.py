from collections import Counter
import csv
from html import escape
from io import StringIO
import json
from pathlib import Path

from core.pipeline import outputs
from modules.image_loader import atomic_write
from modules.report_generator import link, page_name, page_navigation, write_html


FIELDS = ("path", "status", "algorithm", "device", "elapsed_s", "notes", "source_hash",
          "mask_hash", "detector_hash", "signature", "updated_at", "artifacts")


def report(settings, rows, counters):
    directory = settings.reports
    csv_file = StringIO()
    writer = csv.DictWriter(csv_file, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(directory / "clean-tasks.csv", csv_file.getvalue().encode("utf-8-sig"))
    counts = Counter(row["status"] for row in rows)
    summary = dict(last_run=counters, states=dict(counts))
    atomic_write(directory / "clean-summary.json", json.dumps(summary, indent=2).encode("utf-8"))
    if not settings["quality"]["generate_html"]:
        return
    head = (f'<p>已修复 {counts["cleaned"]} 张 · '
            f'失败 {counts["failed"]} 张 · 未完成 {counts["pending"]} 张</p>'
            '<nav><a href="clean-tasks.csv">修复 CSV</a></nav>'
            '<p class="muted">从左到右为原图、紫色掩膜叠加、修复结果。'
            '修复内容是根据周边像素生成的估计。</p>')
    page_size = settings["quality"]["html_page_size"]
    count = max(1, (len(rows) + page_size - 1) // page_size)
    for index in range(count):
        page = directory / page_name("clean-index", index)
        navigation = page_navigation("clean-index", index, count)
        cards = [card(settings, page, row) for row in rows[index * page_size:(index + 1) * page_size]]
        write_html(page, "修复结果", head + navigation + "".join(cards) + navigation)


def card(settings, page, row):
    paths = json.loads(row["artifacts"])
    relative = Path(row["path"])
    mask_path = outputs(settings.output, relative)["final"]
    files = [(settings.source / relative, "原图"), (mask_path, "全分辨率掩膜")]
    if "details" in paths:
        files.append((settings.output / paths["details"], "修复详情 JSON"))
    if row["status"] == "cleaned" and "cleaned" in paths:
        files.append((settings.output / paths["cleaned"], "修复图"))
    links = " ".join(f'<a href="{link(path, page)}">{label}</a>' for path, label in files if path.is_file())
    status = {"cleaned": "已修复", "failed": "失败", "pending": "未完成"}[row["status"]]
    badges = " · ".join(escape(item) for item in (status, row["algorithm"], row["device"]) if item)
    note = escape(row["notes"] or "")
    view = paths.get("comparison")
    image_html = ""
    if view and row["status"] == "cleaned" and (settings.output / view).is_file():
        image_html = (f'<img loading="lazy" src="{link(settings.output / view, page)}" '
                      'alt="原图、掩膜及修复结果">')
    return (f'<article class="{row["status"]}"><strong>{escape(row["path"])}</strong>'
            f'<p>{badges}</p><p>{note}</p>{image_html}<nav>{links}</nav></article>')
