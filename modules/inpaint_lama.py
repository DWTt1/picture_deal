from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir

import cv2
import numpy as np

from core.database import writer_lock


class LamaUnavailable(RuntimeError):
    pass


def weight_path(config):
    path = Path(config["lama_model_path"])
    return path / "big-lama.pt" if path.is_dir() or path.suffix == "" else path


def weight_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_weights(config, digest):
    path = weight_path(config)
    if not digest:
        raise LamaUnavailable(f"缺少本地 LaMa 权重 {path}。安装方法见 models/README.md")
    expected = config.get("lama_model_sha256")
    if expected and digest.lower() != expected.lower():
        raise LamaUnavailable("LaMa 权重 SHA-256 与配置不一致，安装方法见 models/README.md")
    return path


def crops(mask, tile_size, context):
    x, y, width, height = cv2.boundingRect(mask)
    h, w = mask.shape
    core_size = tile_size - 2 * context
    # A single native-resolution crop gives the model full context when it fits.
    bounds = (max(0, x - context), max(0, y - context),
              min(w, x + width + context), min(h, y + height + context))
    if bounds[2] - bounds[0] <= tile_size and bounds[3] - bounds[1] <= tile_size:
        if width and height:
            yield (slice(y, y + height), slice(x, x + width)), (
                slice(bounds[1], bounds[3]), slice(bounds[0], bounds[2]))
        return
    for top in range(y, y + height, core_size):
        for left in range(x, x + width, core_size):
            bottom, right = min(top + core_size, y + height), min(left + core_size, x + width)
            core = (slice(top, bottom), slice(left, right))
            if cv2.countNonZero(mask[core]):
                yield core, (slice(max(0, top - context), min(h, bottom + context)),
                             slice(max(0, left - context), min(w, right + context)))


class Lama:
    def __init__(self, config, device, locks, digest):
        path = require_weights(config, digest)
        try:
            import torch
        except (ImportError, OSError) as error:
            raise LamaUnavailable("PyTorch 未安装或加载失败，安装方法见 models/README.md") from error

        self.config = config
        self.torch = torch
        self.requested_device = device
        cuda = device != "cpu" and torch.cuda.is_available()
        if device.startswith("cuda") and not cuda and not config["lama_cpu_fallback"]:
            raise LamaUnavailable("本机的 PyTorch CUDA 不可用")
        self.device = torch.device(("cuda:0" if device == "auto" else device) if cuda else "cpu")
        self.fallback_reason = ("指定的 CUDA 不可用，使用 CPU" if device.startswith("cuda")
                                and self.device.type == "cpu" else "")
        if self.device.type == "cuda":
            index = self.device.index or 0
            try:
                locks.enter_context(writer_lock(Path(gettempdir()) / f"overlay-cleaner-lama-cuda-{index}.sqlite3"))
            except RuntimeError as error:
                raise LamaUnavailable(f"CUDA:{index} 已有本项目的 LaMa 推理进程") from error

        try:
            torch.set_num_threads(config["lama_cpu_threads"])
            with path.open("rb") as stream:
                self.model = torch.jit.load(stream, map_location="cpu").eval()
        except (RuntimeError, ValueError, OSError) as error:
            raise LamaUnavailable(f"无法加载 TorchScript LaMa 权重：{error}") from error
        if self.device.type == "cuda":
            try:
                self.model.to(self.device)
            except RuntimeError as error:
                if not self.config["lama_cpu_fallback"]:
                    raise LamaUnavailable(f"LaMa CUDA 初始化失败：{error}") from error
                self._use_cpu("LaMa CUDA 初始化失败，使用 CPU")

    def _use_cpu(self, reason):
        self.model.to("cpu")
        self.device = self.torch.device("cpu")
        self.fallback_reason = reason
        self.torch.cuda.empty_cache()

    def _predict(self, image, mask):
        h, w = mask.shape
        # The TorchScript export expects RGB and a one-channel binary mask in NCHW.
        pad = ((0, (-h) % 8), (0, (-w) % 8))
        rgb = np.pad(image[..., ::-1], (*pad, (0, 0)), mode="symmetric")
        binary = np.pad(mask > 0, pad, mode="constant")
        torch = self.torch
        image_tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(binary))
        with torch.inference_mode():
            prediction = self.model(
                image_tensor.unsqueeze(0).to(self.device, dtype=torch.float32) / 255,
                mask_tensor[None, None].to(self.device, dtype=torch.float32),
            )
            if (not torch.is_tensor(prediction) or prediction.shape != (1, 3, *binary.shape)
                    or not torch.isfinite(prediction).all().item()):
                raise LamaUnavailable("LaMa 权重输出异常，预期有限值的 NCHW RGB 张量")
            rgb_clean = (prediction[0, :, :h, :w].clamp(0, 1).mul(255).round()
                         .to(dtype=torch.uint8, device="cpu").permute(1, 2, 0).numpy())
        return rgb_clean[..., ::-1]

    def _run(self, image, mask):
        result = image.copy()
        for core, crop in crops(mask, self.config["lama_tile_size"], self.config["lama_context"]):
            local_mask = mask[crop]
            if cv2.countNonZero(local_mask) == local_mask.size:
                raise LamaUnavailable("LaMa 分块缺少可见背景")
            prediction = self._predict(image[crop], local_mask)
            dy, dx = core[0].start - crop[0].start, core[1].start - crop[1].start
            h, w = mask[core].shape
            selected = mask[core] > 0
            result[core][selected] = prediction[dy:dy + h, dx:dx + w][selected]
        return result

    def inpaint(self, image, mask):
        if self.device.type != "cuda" or not self.config["lama_cpu_fallback"]:
            return self._run(image, mask)
        try:
            return self._run(image, mask)
        except RuntimeError as error:
            # TorchScript can wrap CUDA failures in a plain RuntimeError.
            message = str(error).lower()
            if not any(indicator in message for indicator in
                       ("out of memory", "cuda error", "cuda runtime", "cudnn", "cufft")):
                raise
        self._use_cpu("LaMa CUDA 推理失败，改用 CPU")
        return self._run(image, mask)
