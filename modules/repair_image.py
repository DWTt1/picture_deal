from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from modules.image_loader import atomic_write

FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP",
           ".tif": "TIFF", ".tiff": "TIFF"}


class UnsupportedImage(ValueError):
    pass


def encode_repair(path, buffer, bgr, jpeg_quality, *, overwrite=True):
    target_format = FORMATS[path.suffix.lower()]
    with Image.open(BytesIO(buffer)) as source:
        tags = getattr(source, "tag_v2", {})
        depth = tags.get(258, (8,))
        if isinstance(depth, int):
            depth = (depth,)
        is_16bit_png = source.format == "PNG" and len(buffer) > 24 and buffer[24] > 8
        if max(depth) > 8 or is_16bit_png or source.mode not in ("RGB", "L", "RGBA", "LA", "P", "1"):
            raise UnsupportedImage(f"不支持的色彩模式或位深（{source.mode}）")
        if source.format == "TIFF":
            source.load()
            upright = source
        else:
            upright = ImageOps.exif_transpose(source)
        alpha = ("A" in upright.getbands() or "transparency" in source.info
                 or "transparency" in upright.info)
        if alpha and target_format not in ("PNG", "TIFF"):
            raise UnsupportedImage("含透明通道，输出格式请设为 png 或 tiff")

        if source.mode in ("L", "LA", "1"):
            result = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        else:
            result = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if alpha:
            result.putalpha(upright.convert("RGBA").getchannel("A"))
        options = {}
        if icc := source.info.get("icc_profile"):
            if target_format in ("PNG", "JPEG", "TIFF"):
                options["icc_profile"] = icc
        if target_format == "JPEG":
            options.update(quality=jpeg_quality, subsampling=0)
        elif target_format == "TIFF":
            options["compression"] = "tiff_deflate"
        encoded = BytesIO()
        result.save(encoded, target_format, **options)

    with Image.open(BytesIO(encoded.getvalue())) as output:
        output.load()
        if output.size != (bgr.shape[1], bgr.shape[0]):
            raise ValueError("编码后图像尺寸与修复工作坐标不一致")
    atomic_write(path, encoded.getbuffer(), overwrite=overwrite)


def read_mask(snapshot):
    mask = cv2.imdecode(np.frombuffer(snapshot, np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("保存的掩膜不是单通道 8 位图像")
    if np.any((mask != 0) & (mask != 255)):
        raise ValueError("保存的掩膜不是二值图像")
    return mask
