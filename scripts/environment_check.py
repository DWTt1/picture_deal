from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import ROOT, load_settings


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "未安装"


def gpu_info():
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return "未检测到 nvidia-smi"
    try:
        result = subprocess.run([executable, "--query-gpu=name,driver_version,memory.total",
                                 "--format=csv,noheader"], capture_output=True, timeout=5, check=True)
        return result.stdout.decode(errors="replace").strip()
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)


def lama_probe():
    from contextlib import ExitStack
    import numpy as np
    import torch

    from modules.inpaint_lama import Lama, weight_digest, weight_path

    config, device = json.loads(sys.argv[1])
    path = weight_path(config)
    result = dict(cuda=torch.cuda.is_available(), runtime=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    try:
        with ExitStack() as locks:
            model = Lama(config, device, locks, weight_digest(path) if path.is_file() else None)
            image = np.full((97, 127, 3), (40, 85, 150), np.uint8)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[35:61, 33:80] = 255
            image[mask != 0] = 255
            restored = model.inpaint(image, mask)
            if (restored.shape != image.shape or not np.array_equal(restored[mask == 0], image[mask == 0])
                    or np.array_equal(restored[mask != 0], image[mask != 0])):
                raise RuntimeError("LaMa 试推理尺寸或掩膜内外校验失败")
            result["lama"] = {"status": "通过本地推理", "device": str(model.device),
                              "fallback": model.fallback_reason}
    except Exception as error:
        result["lama"] = {"status": "不可用", "error": f"{type(error).__name__}: {error}"}
    print(json.dumps(result, ensure_ascii=False))


def check(settings):
    import numpy as np
    from modules.text_detector import PaddleAdapter

    packages = {name: package_version(name) for name in (
        "paddlepaddle", "paddlepaddle-gpu", "paddleocr", "paddlex", "torch", "numpy", "Pillow",
        "opencv-contrib-python", "PyYAML"
    )}
    result = dict(python=sys.version.split()[0], executable=sys.executable, os=platform.platform(),
                  nvidia_gpu=gpu_info(), cuda_toolkit_nvcc=shutil.which("nvcc"),
                  packages=packages, modules={})
    okay = True
    for name in ("image_loader", "image_preprocessor", "text_detector", "telemetry_classifier",
                 "red_overlay_detector", "mask_generator", "mask_validator", "quality_checker",
                 "report_generator", "inpaint_opencv", "inpaint_lama", "inpaint_router",
                 "repair_image", "repair_report"):
        try:
            import_module(f"modules.{name}")
            result["modules"][name] = "可用"
        except Exception as error:
            okay = False
            result["modules"][name] = f"{type(error).__name__}: {error}"
    result["paddle_cuda"] = False
    if settings["ocr"]["enabled"]:
        try:
            adapter = PaddleAdapter(settings["ocr"])
            import paddle
            image = np.zeros((96, 320, 3), np.uint8)
            import cv2
            cv2.putText(image, "DATE 2025-12-11", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            detections = adapter.predict(image)
            if not any(item.text for item in detections):
                raise RuntimeError("模型已加载，测试图未识别出文字")
            result["ocr"] = {"status": "通过本地推理", "device": adapter.device,
                             "recognized": [item.text for item in detections]}
            result["paddle_cuda"] = (paddle.is_compiled_with_cuda()
                                     and paddle.device.cuda.device_count() > 0)
        except Exception as error:
            okay = False
            result["ocr"] = {"status": "失败", "error": f"{type(error).__name__}: {error}"}
    else:
        result["ocr"] = {"status": "配置已关闭"}

    result["torch_cuda"] = None
    result["lama"] = {"status": "不可用", "error": "PyTorch 未安装，安装方法见 models/README.md"}
    if packages["torch"] != "未安装":
        try:
            command = "from scripts.environment_check import lama_probe; lama_probe()"
            probe_config = json.dumps([settings["inpaint"], settings["processing"]["device"]])
            proc = subprocess.run([sys.executable, "-X", "utf8", "-c", command, probe_config],
                                  cwd=ROOT, capture_output=True, timeout=60, check=True,
                                  text=True, encoding="utf-8")
            torch_info = json.loads(proc.stdout)
            result["torch_cuda"] = torch_info["cuda"]
            result["torch_cuda_runtime"] = torch_info["runtime"]
            result["torch_gpu"] = torch_info["gpu"]
            result["lama"] = torch_info["lama"]
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            message = getattr(error, "stderr", "") or str(error)
            if isinstance(message, bytes):
                message = message.decode("utf-8", errors="replace")
            result["lama"]["error"] = message
    result["lama"].update(enabled_in_config=settings["inpaint"]["lama_enabled"],
                          configured_path=settings["inpaint"]["lama_model_path"])
    if settings["inpaint"]["lama_enabled"] and result["lama"]["status"] != "通过本地推理":
        okay = False
    return result, okay


if __name__ == "__main__":
    from main import main
    raise SystemExit(main(["check", "--config", str(ROOT / "config.yaml"), *sys.argv[1:]]))
