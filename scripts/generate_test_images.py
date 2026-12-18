import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.image_loader import save_image

SIZES = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]
TEXT_ORIGINS = [(0.075, 0.11), (0.61, 0.67), (0.39, 0.07), (0.12, 0.62)]
BOXES = [(0.44, 0.41, 0.78, 0.82), (0.09, 0.34, 0.39, 0.73),
         (0.61, 0.38, 0.93, 0.62), (0.52, 0.19, 0.82, 0.74)]
RED = (14, 24, 245)


def default_font():
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    paths = [windows / "msyhbd.ttc", windows / "simhei.ttf",
             Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")]
    return next((path for path in paths if path.is_file()), None)


def scene(width, height, index):
    rng = np.random.default_rng(index + 18)
    scale = width / 1280
    image = np.full((height, width, 3), (122, 110, 88), np.uint8)
    for layer, color in enumerate(((89, 108, 88), (68, 94, 74), (49, 73, 51))):
        baseline = height * (0.34 + layer * 0.12)
        columns = np.linspace(0, width - 1, 19)
        ys = baseline + rng.uniform(-height * 0.13, height * 0.12, len(columns))
        points = list(zip(columns, ys)) + [(width - 1, height - 1), (0, height - 1)]
        cv2.fillPoly(image, [np.int32(points)], color, cv2.LINE_AA)
    noise = rng.normal(0, 2, (height, width)).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise[..., None], 0, 255).astype(np.uint8)
    for _ in range(180):
        x, y = int(rng.integers(width)), int(rng.integers(int(height * 0.57), height))
        size = int(rng.integers(3, 20) * scale)
        shade = int(rng.integers(45, 83))
        cv2.ellipse(image, (x, y), (size, max(1, size // 2)), 0, 0, 360,
                    (shade - 15, shade + 17, shade - 14), -1, cv2.LINE_AA)
    bx, by, ex, ey = BOXES[index % len(BOXES)]
    cx, cy = int((bx + ex) * width / 2), int((by + 0.73 * (ey - by)) * height)
    smoke = np.zeros((height, width), np.uint8)
    for step in range(6):
        cv2.ellipse(smoke, (cx + int(8 * step * scale), cy - int(19 * step * scale)),
                    (int((20 + step * 6) * scale), int(19 * scale)), -15, 0, 360,
                    110 + step * 17, -1, cv2.LINE_AA)
    smoke = cv2.GaussianBlur(smoke, (0, 0), 10 * scale)
    alpha = smoke.astype(np.float32)[..., None] / 270
    image = np.rint(image * (1 - alpha) + np.array([168, 166, 163]) * alpha).astype(np.uint8)
    flame = [(-27, 15), (-21, -6), (-12, -1), (-5, -34), (4, -16),
             (12, -22), (17, 3), (28, 17), (0, 24)]
    cv2.fillPoly(image, [np.int32([(cx + x * scale, cy + y * scale) for x, y in flame])],
                 (17, 51, 249), cv2.LINE_AA)
    cv2.ellipse(image, (int(width * .86), int(height * .87)), (int(40 * scale), int(24 * scale)),
                -18, 0, 360, (32, 29, 189), -1, cv2.LINE_AA)
    return image


def paint_text(image, position, text, font, color, truth=None):
    box = font.getbbox(text)
    alpha_image = Image.new("L", (box[2] - box[0] + 2, box[3] - box[1] + 2))
    ImageDraw.Draw(alpha_image).text((1 - box[0], 1 - box[1]), text, font=font, fill=255)
    x, y = position
    glyph = np.asarray(alpha_image)
    roi = np.s_[y:y + glyph.shape[0], x:x + glyph.shape[1]]
    alpha = glyph.astype(np.float32)[..., None] / 255.0
    image[roi] = np.rint(image[roi] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    if truth is not None:
        truth[roi] |= np.uint8(glyph >= 24) * 255


def fixture(width, height, index, font_path, overlays=True):
    image = scene(width, height, index)
    scale = width / 1280
    font_size = round(21 * scale ** 0.7)
    font = ImageFont.truetype(str(font_path), font_size)
    natural_font = ImageFont.truetype(str(font_path), font_size + 2)
    paint_text(image, (int(width * .61), int(height * .91)), "森林防火 共同守护",
               natural_font, (241, 241, 241))
    truth = np.zeros((height, width), np.uint8)
    if not overlays:
        return image, truth
    tx, ty = TEXT_ORIGINS[index]
    lines = (
        "2025-12-11 14:26:08 星期四",
        "电压：12.8V  工作温度：30.8°C",
        "电量：86%  浮充：正常",
        "工作时长：48小时  信号强度：-75dBm",
    )
    for line_number, text in enumerate(lines):
        paint_text(image, (int(tx * width), int(ty * height) + line_number * round(font_size * 1.50)),
                   text, font, (252, 252, 252), truth)
    xmin, ymin, xmax, ymax = [int(a * b) for a, b in zip(BOXES[index], (width, height, width, height))]
    thickness = [2, 3, 4, 5][index]
    edges = [
        ((xmin, ymin), (xmax, ymin)), ((xmin, ymax), (xmax, ymax)),
        ((xmin, ymin), (xmin, ymax)), ((xmax, ymin), (xmax, ymax)),
    ]
    if index in (1, 3):
        quarter = (xmax - xmin) // 4
        edges[1:2] = [((xmin, ymax), (xmin + quarter, ymax)),
                      ((xmin + quarter + (xmax - xmin) // 7, ymax), (xmax, ymax))]
    line_alpha = np.zeros_like(truth)
    for start, end in edges:
        cv2.line(line_alpha, start, end, 255, thickness, cv2.LINE_AA)
    selector = line_alpha > 0
    alpha = line_alpha[selector].astype(np.float32)[:, None] / 255
    image[selector] = np.rint(image[selector] * (1 - alpha) + np.array(RED) * alpha).astype(np.uint8)
    truth |= np.uint8(line_alpha >= 24) * 255
    paint_text(image, (xmin + 3, ymin - font_size - 9),
               "烟雾 0.4" if index % 2 == 0 else "火焰 0.8", font, RED, truth)
    return image, truth


def generate(root, font):
    for index, (width, height) in enumerate(SIZES):
        image, truth = fixture(width, height, index, font)
        name = Path("合成监控") / f"场景-{width}×{height}.png"
        save_image(root / "input" / name, image)
        save_image(root / "truth" / name.parent / (name.name + ".png"), truth)
    image, truth = fixture(*SIZES[0], 0, font, overlays=False)
    name = Path("无叠加") / "真实红色物体和场景白字.png"
    save_image(root / "input" / name, image)
    save_image(root / "truth" / name.parent / (name.name + ".png"), truth)


def main():
    parser = argparse.ArgumentParser(description="生成四种分辨率的中文合成图及像素级真值")
    parser.add_argument("--directory", type=Path, default=Path("artifacts/synthetic"))
    parser.add_argument("--font", type=Path, default=default_font(), help="本地中文字库路径")
    args = parser.parse_args()
    if args.font is None or not args.font.is_file():
        parser.error("未找到中文字库，请通过 --font 指定")
    if (args.directory / "input").resolve() == Path("input").resolve():
        parser.error("合成图请使用专用目录")
    generate(args.directory, args.font)
    print(f"已生成 5 张合成图及真值：{args.directory.resolve()}")


if __name__ == "__main__":
    main()
