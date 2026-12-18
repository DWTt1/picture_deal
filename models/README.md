# 本地模型

使用 PP-OCRv5 mobile 的文字检测和中文识别推理模型。程序直接打开本地目录。将官方推理文件解包至 `models/PP-OCRv5_mobile_det_infer` 和 `models/PP-OCRv5_mobile_rec_infer`，每个目录包含 `inference.json`、`inference.pdiparams` 和 `inference.yml`。

```powershell
foreach ($model in @('PP-OCRv5_mobile_det','PP-OCRv5_mobile_rec')) {
    $tar = Join-Path $env:TEMP "${model}_infer.tar"
    $uri = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/${model}_infer.tar"
    curl.exe -fL $uri -o $tar
    if ($LASTEXITCODE -ne 0) { throw "下载失败 $model" }
    tar -xf $tar -C models
    if ($LASTEXITCODE -ne 0) { throw "解包失败 $model" }
}
```

[PaddleOCR 官方模型与离线配置](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html)

## LaMa 模型

本机项目环境已安装 PyTorch 2.10.0+cu128，模型位于 models/lama/big-lama.pt。另一台 Windows 机器可在项目的 .venv 中安装 PyTorch。按设备选取以下其中一个命令。

~~~powershell
# NVIDIA RTX 50 系列，使用 PyTorch 官方 CUDA 12.8 wheel
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128

# CPU
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
~~~

[PyTorch 官方版本与安装说明](https://pytorch.org/get-started/previous-versions/)

下载 [simple-lama-inpainting v0.1.0 的 TorchScript 发布权重](https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt) 到 models/lama/big-lama.pt，然后运行以下检查。当前配套文件为 205803670 字节，SHA-256 为 7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c。[LaMa 上游项目](https://github.com/advimman/lama)

~~~powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\models\lama\big-lama.pt
.\.venv\Scripts\python.exe -X utf8 main.py check
~~~

适配器接收可调用的本地 TorchScript 模型，接口为 RGB 张量和二值掩膜张量，输出 RGB 张量。若替换为其他可信的兼容权重，请同步填写 inpaint.lama_model_path 和对应的 inpaint.lama_model_sha256。混合模式下 LaMa 不可用时默认自动使用 OpenCV。可通过 clean --enable-lama 临时启用，或在配置中设置 inpaint.lama_enabled: true。

PaddleOCR 2.x 适配需在独立环境中安装对应的旧版本。请将 ocr.det_model_dir 与 ocr.rec_model_dir 指向配套的推理模型目录（含 inference.pdmodel、inference.pdiparams），并通过 ocr.rec_char_dict 指明本地字符表。当前 Windows 实机验证使用 3.x。
