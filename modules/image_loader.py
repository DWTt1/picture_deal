from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class LoadedImage:
    bgr: np.ndarray
    width: int
    height: int
    channels: int
    stored_width: int
    stored_height: int
    exif_orientation: int


def scan_paths(root: Path, recursive=True):
    if not root.is_dir():
        raise ValueError(f"输入目录不存在：{root}")
    for current, directories, files in os.walk(root, followlinks=False):
        folder = Path(current)
        directories[:] = sorted(
            name for name in directories
            if recursive and (folder / name).resolve() == folder / name
        )
        for name in sorted(files):
            path = folder / name
            if path.suffix.lower() in EXTENSIONS and path.resolve() == path:
                yield path


def describe(image):
    width, height = image.size
    if image.format == "TIFF":
        width, height = image.tag_v2.get(256, width), image.tag_v2.get(257, height)
    orientation = image.getexif().get(274, 1)
    display = (height, width) if orientation in (5, 6, 7, 8) else (width, height)
    return (*display, len(image.getbands()), width, height, orientation)


def image_info(path):
    with Image.open(path) as image:
        return describe(image)


def read_snapshot(path):
    buffer = path.read_bytes()
    return buffer, sha256(buffer).hexdigest()


def decode_image(buffer):
    with Image.open(BytesIO(buffer)) as image:
        width, height, channels, stored_width, stored_height, orientation = describe(image)
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("检测仅支持单帧图片")
        # Pillow already orients TIFF while loading. Other supported formats need explicit orientation.
        if image.format != "TIFF":
            image = ImageOps.exif_transpose(image)
        else:
            image.load()
        if image.size != (width, height):
            raise ValueError(f"EXIF 方向处理后的尺寸异常：{image.size}，预期 {(width, height)}")
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    return LoadedImage(bgr, width, height, channels, stored_width, stored_height, orientation)


def atomic_write(path, data, *, overwrite=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        if overwrite:
            os.replace(temporary, path)
        elif os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_image(path, image, params=None):
    ok, result = cv2.imencode(path.suffix, image, params or [])
    if not ok:
        raise OSError(f"无法编码图像：{path}")
    encoded = result.tobytes()
    atomic_write(path, encoded)
    return encoded


def artifact_path(root, category, relative, suffix):
    path = root / category / relative.parent / (relative.name + suffix)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"产物路径超出输出目录：{path}")
    return path
