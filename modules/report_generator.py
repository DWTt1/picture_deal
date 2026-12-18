from collections import Counter
import csv
from html import escape
from io import StringIO
import json
import os
from pathlib import Path
from urllib.parse import quote

from modules.image_loader import atomic_write


FIELDS = ("path", "file_hash", "file_size", "width", "height", "channels", "ocr_count",
          "telemetry_count", "red_box_count", "mask_ratio", "algorithm", "elapsed_s", "status",
          "error", "notes", "config_hash", "updated_at")
CSS = """body{background:#f3f4f6;color:#142231;font:16px system-ui,sans-serif;margin:0}
main{max-width:1150px;margin:auto;padding:24px} h1{margin:0 0 10px} a{color:#205eb0}
nav{display:flex;gap:18px;flex-wrap:wrap} article{background:white;border:1px solid #d7dee5;
margin:16px 0;padding:15px;border-radius:8px} img{display:block;width:100%;height:auto;margin:10px 0}
p{overflow-wrap:anywhere;margin:8px 0}
.failed{border-left:4px solid #b33342} .muted{color:#506272}"""


def write_html(path, title, body):
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width">'
            f'<title>{escape(title)}</title><style>{CSS}</style>'
            f'<main><h1>{escape(title)}</h1>{body}</main></html>')
    atomic_write(path, page.encode("utf-8"))


def link(path, page):
    try:
        href = quote(Path(os.path.relpath(path, page.parent)).as_posix(), safe="/.")
    except ValueError:
        href = path.as_uri()
    return escape(href, quote=True)


def report(settings, rows, counters, output_paths, config_hash):
    directory = settings.reports
    csv_file = StringIO()
    writer = csv.DictWriter(csv_file, fieldnames=FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(directory / "tasks.csv", csv_file.getvalue().encode("utf-8-sig"))
    totals = Counter(row["status"] for row in rows)
    summary = {"last_run": counters, "states": dict(totals), "config_hash": config_hash}
    atomic_write(directory / "summary.json", json.dumps(summary, indent=2).encode("utf-8"))
    if not settings["quality"]["generate_html"]:
        return
    header = (f'<p>已处理 {totals["detected"] + totals["cleaned"]} 张 · '
              f'失败 {totals["failed"]} 张 · 未完成 {totals["pending"]} 张</p>'
              '<p class="muted">左侧为原图，右侧紫色为拟去除区域。</p>')
    nav = '<nav><a href="tasks.csv">任务 CSV</a></nav>'
    page_size = settings["quality"]["html_page_size"]
    page_count = max(1, (len(rows) + page_size - 1) // page_size)
    for index in range(page_count):
        page = directory / page_name("index", index)
        pagination = page_navigation("index", index, page_count)
        cards = [card(row, page, output_paths, settings.output, settings.source)
                 for row in rows[index * page_size:(index + 1) * page_size]]
        write_html(page, "掩膜检测结果", header + nav + pagination + "".join(cards) + pagination)


def page_name(stem, index):
    return f"{stem}-{index + 1}.html" if index else f"{stem}.html"


def page_navigation(stem, index, count):
    previous = f'<a href="{page_name(stem, index - 1)}">上一页</a>' if index > 0 else ""
    following = f'<a href="{page_name(stem, index + 1)}">下一页</a>' if index + 1 < count else ""
    return f"<nav><p>{previous}　{index + 1} / {count}　{following}</p></nav>"


def card(row, page, output_paths, root, source):
    relative = Path(row["path"])
    outputs = output_paths(root, relative)
    ratio = "—" if row["mask_ratio"] is None else f'{row["mask_ratio"]:.3%}'
    status = row["status"]
    status_label = {"detected": "已检测", "failed": "失败",
                    "pending": "待处理", "cleaned": "已修复"}[status]
    lines = [f'<article class="{status}"><strong>{escape(row["path"])}</strong>',
             f'<p>{status_label} · 掩膜 {ratio}</p>']
    message = row["error"] or row["notes"]
    if message:
        lines.append(f"<p>{escape(message)}</p>")
    if status in ("detected", "cleaned"):
        compare = outputs["preview"]
        if compare.is_file():
            lines.append(f'<img loading="lazy" src="{link(compare, page)}" alt="原图与掩膜预览">')
        links = [(source / relative, "原图"), (outputs["final"], "全分辨率掩膜"),
                 (outputs["details"], "检测详情 JSON")]
        lines.append("<nav>" + " ".join(f'<a href="{link(path, page)}">{label}</a>'
                                        for path, label in links if path.is_file()) + "</nav>")
    return "".join(lines) + "</article>"
