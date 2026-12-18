# picture_deal

在本机自动去除监控图像上的遥测白字、红色检测框和类别文字。程序只读原图，修复图另存到输出目录。

## 换一台 Windows 电脑运行

[下载代码 ZIP](https://github.com/DWTt1/picture_deal/archive/refs/heads/main.zip)，解压后进入能看到 `main.py`、`config.yaml` 和 `models` 的目录，在此处打开 **PowerShell**。以下命令都在这个目录执行。

**日常修图只需完成下面四步。** ZIP 不含模型权重、图片或 Python 环境。默认流程用 CPU 运行 PaddleOCR 和 OpenCV，首次安装依赖和下载两个 OCR 模型时需要联网。只有选用 [LaMa 修复](#可选安装-lama) 时才需要 PyTorch 和第三个模型。

### 1. 安装依赖

使用 **64 位 Python 3.10**。如果 `py -3.10` 找不到解释器，请先安装 Python 3.10，或者在已有的 Python 3.10 环境（如 Conda）中用 `python -m venv .venv` 代替第一行。后续命令直接使用项目内的 Python，无需激活虚拟环境。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-ocr.txt
.\.venv\Scripts\python.exe -m pip check
```

### 2. 下载并解压两个 OCR 模型

整段复制到 PowerShell 执行。脚本从 Paddle 官方地址下载检测和识别模型，校验 SHA-256 后解压到 `models`。默认配置已指向这两个目录。

```powershell
$models = @{
    'PP-OCRv5_mobile_det' = '50446E5D01AC2A73D5319C89513281F6578414C888C602F9AF13F93FEEFFFC58'
    'PP-OCRv5_mobile_rec' = '566B9512B34E34A9F0DB54D87B51FA5A0B9ED2CF1AB7E49728CC0B8B5A64F414'
}
$base = 'https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0'
foreach ($model in $models.Keys) {
    $file = "${model}_infer.tar"
    $archive = Join-Path $env:TEMP $file
    curl.exe -fL --retry 3 "$base/$file" -o $archive
    if ($LASTEXITCODE -ne 0) { throw "下载失败 $file" }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $models[$model]) {
        throw "文件校验失败，已停止解压 $file"
    }
    tar.exe -xf $archive -C .\models
    if ($LASTEXITCODE -ne 0) { throw "解压失败 $file" }
}
```

如果电脑上没有 `curl.exe` 或 `tar.exe`，可以用浏览器下载 [文字检测模型](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_det_infer.tar) 和 [文字识别模型](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PP-OCRv5_mobile_rec_infer.tar)，分别解压到 `models` 下。确保以下两个目录里都能直接看到 `inference.json`、`inference.pdiparams` 和 `inference.yml`，避免多套一层同名文件夹。

```text
models/
├── PP-OCRv5_mobile_det_infer/
└── PP-OCRv5_mobile_rec_infer/
```

### 3. 验证模型

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py check
```

在输出中找到 `ocr`，确认 `status` 为“通过本地推理”。没有安装 PyTorch 时，`lama` 会显示“不可用”，默认修图仍可正常运行。若提示 OCR 本地模型不完整，先检查第 2 步的目录和文件名。

### 4. 放入图片并开始修复

创建输入目录，打开后放入原图。支持 JPG、JPEG、PNG、BMP 和单帧 TIFF。

```powershell
New-Item -ItemType Directory -Force -Path .\input | Out-Null
Invoke-Item .\input
```

先试一张并打开结果目录。

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py --limit 1
Invoke-Item .\repaired\cleaned
```

确认效果后执行下面这条命令继续处理其余图片。以后在这台电脑上也只需放入新图并运行这条命令。

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py
```

修复图在 `repaired\cleaned`，前后对照在 `repaired\compare`。如需直接读取其他文件夹，见下方用法。

## 直接修复

在项目目录打开 PowerShell。输入和输出目录须彼此独立，路径含空格时请保留双引号。

~~~powershell
python main.py "D:\巡检原图" "D:\巡检修复结果"
~~~

也可以修改 `config.yaml` 中的 `input.directory` 和 `output.directory`。当前默认读取 `./input`，输出到 `./repaired`。相对路径以配置文件所在目录为准。配置好后直接运行 `python main.py`。本机入口会自动使用已经安装依赖的项目 `.venv`。

~~~yaml
input:
  directory: 'D:\巡检原图'
output:
  directory: 'D:\巡检修复结果'
~~~

上面的 YAML 只展示需要修改的两个路径字段。直接修复用 PaddleOCR 在左上搜索区定位文字并逐框填补，默认搜索左侧 46%、上方 40% 的交集。可用 `direct.left_text_roi` 调整，依次填写左、上、右、下边界在原图宽高中的比例。搜索区内的普通场景文字也可能被填补，有这类文字时可收紧搜索区。程序自动跳过贴近裁切边界或面积异常的文字框。

本机的 PaddleOCR 3.x 只为左侧输出文字坐标。红色类别字只在红色像素分布的附近识别，边线在原分辨率下检测。类别字与上边线粘连时，程序允许少量笔画伸入上沿，再检查框内剩余轮廓的矩形程度、四条边和类别字位置，合并高度重叠且共用三条边的候选。

高置信红色标签未匹配到框时，程序在标签附近补查偏色细线、小框和不超过 4 像素的短缺口。局部小框的最小内轮廓跨度由 `red_overlay.min_labelled_side_px` 控制，默认 16 像素。全图最小边长限制保持独立。补检仍要求闭合的矩形内轮廓和四边证据，可见框线过半的像素须符合原红色阈值。默认类别包括烟雾、火焰和吊车。针对文字包住小框的情况，程序还检查同一标签内其他笔画的底部位置。补检不重复运行 OCR。

存在多层框时，程序从内向外配对平行线，逐层检查四边覆盖率。外框内部的保护检查排除已确认的内框边线和关联文字，每个内框仍单独检查。全图和单个连通区域的面积限制继续生效。OpenCV 默认用 Telea 一次填补白字及红色叠加区域。

指定的输出目录下沿用原有分目录结构，修复图保留原文件名和相对目录。

| 目录 | 内容 |
| --- | --- |
| cleaned/ | 最终修复图，未改动的图片在保留格式时按原字节复制 |
| masks/text/ | 左侧 OCR 矩形框栅格化后的二值区域 |
| masks/red_edges/、masks/red_labels/、masks/red_box/ | 红框边线、类别文字和两者的合并掩膜 |
| masks/final/ | 实际传给 OpenCV 的合并掩膜 |
| preview/ | 原图与掩膜叠加预览 |
| compare/ | 原图、掩膜叠加、修复图三联对照 |
| details/、repair_details/ | 检测坐标、修复参数和掩膜哈希 |

程序自动填补符合条件的区域。没有可修复区域时，按配置的格式输出原图。终端逐张显示 `第 12/100 张`、文件名和累计结果，结束时汇总修复、原样输出、跳过和失败的数量。个别图片无法读取或保存时，批次继续处理下一张，并在结束后返回非零退出码。

可加 `--limit 10` 先试修少量图片。进度分母为输入图片总数，续跑时跳过的图片计入进度，`--limit` 只限制实际尝试数。原图、配置和处理版本相同且产物齐全时会跳过，缺失的产物可通过重跑补齐。输出目录里有其他来源的同名产物时，可使用新目录或明确使用 `--no-resume` 覆盖。

## 环境与路径

已实测 Windows 11 x64、Python 3.10、PaddlePaddle 3.2.2 CPU、PaddleOCR 3.3.3、PaddleX 3.3.13。模型路径由 `config.yaml` 中的 `ocr.det_model_dir` 和 `ocr.rec_model_dir` 指定。Windows 下若模型路径含中文，程序会用临时目录加载权重。若系统临时目录也含中文，可把 `ocr.windows_model_temp_dir` 指向一个已创建、可写且路径只含 ASCII 字符的目录，例如 `D:/ocr_temp`。

## 可选安装 LaMa

默认的 `python main.py` 使用 OpenCV。若想在分阶段流程中用 LaMa 填补掩膜，请先完成上方 OCR 环境安装，再按设备选择一种 [PyTorch 安装方式](https://pytorch.org/get-started/previous-versions/#v2100)。

```powershell
# CPU 版
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
# 支持 CUDA 12.8 的 NVIDIA 环境
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

下载 [big-lama.pt](https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt) 并校验。下载或校验失败时，脚本会在替换已有模型前停止。

```powershell
New-Item -ItemType Directory -Force -Path .\models\lama | Out-Null
$url = 'https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt'
$part = '.\models\lama\big-lama.pt.part'
$expected = '7BA7AA7AC37A4D41FDBBEBA3A2AF7EAD18058552997E3A3CD1A3B2210C9E6B4C'
curl.exe -fL --retry 3 $url -o $part
if ($LASTEXITCODE -ne 0) {
    throw 'LaMa 下载失败'
} elseif ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $expected) {
    throw 'LaMa 文件校验失败'
} else {
    Move-Item -LiteralPath $part -Destination .\models\lama\big-lama.pt -Force -ErrorAction Stop
    .\.venv\Scripts\python.exe -X utf8 main.py check
}
```

确认输出中 `lama.status` 为“通过本地推理”。对放在 `input` 的图片先生成掩膜，再用 LaMa 修复，结果写入 `output\cleaned`。

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py detect
.\.venv\Scripts\python.exe -X utf8 main.py clean --backend lama --enable-lama
```

## 独立检测命令

显式使用 `detect` 或 `clean` 时，产物目录由 `paths.staged_output` 指定，默认仍为 `./output`。使用 `--run-dir` 可以隔离一批的分阶段产物。

挑选约 100 张有代表性的监控或巡检图，覆盖不同设备、分辨率、昼夜和叠加位置。把样本复制到 input/，可保留相机或日期子目录。支持 JPG、JPEG、PNG、BMP 和单帧 TIFF。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 main.py scan
.\.venv\Scripts\python.exe -X utf8 main.py detect --limit 100
Invoke-Item .\reports\index.html
~~~

也可通过 --input 读取外部原图。为独立批次指定 --run-dir，集中存放该批的产物、报告、日志和 SQLite。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 main.py detect --input 'D:\巡检样本' --run-dir .\artifacts\field-sample --limit 100
Invoke-Item .\artifacts\field-sample\reports\index.html
~~~

预览左侧是原图，右侧紫色为拟去除的像素。检测详情记录候选坐标、OCR 置信度和遥测分组。检测器自动舍弃不符合规则的候选。

### 输出位置

| 路径 | 内容 |
| --- | --- |
| output/masks/final/ | 完整尺寸的二值 PNG，白色像素是拟去除区域 |
| output/masks/text/ | 遥测文字掩膜 |
| output/masks/red_box/ | 红色框线与类别字的合并掩膜 |
| output/masks/red_edges/、output/masks/red_labels/ | 单独的红色框线和红色类别字掩膜 |
| output/preview/ | 原图和掩膜对照 |
| output/details/ | 逐图 OCR、坐标和置信度 |
| reports/index.html | 检测结果和失败信息 |
| reports/tasks.csv、reports/summary.json | 逐图统计和本轮汇总 |
| state/tasks.sqlite3、logs/ | 状态数据库及滚动日志 |

产物以原文件全名追加新扩展名，例如 相机一/原图.jpg.png。方向由 EXIF 统一，旋转 90° 的图会交换显示宽高。详情保留 EXIF 方向、文件记录的宽高和显示宽高，便于将掩膜坐标映射回文件的像素网格。预览会缩小，掩膜使用统一方向后的完整像素网格。

## 中断、重试与大批次检测

按 Ctrl+C 中断后，已提交的结果可继续复用。源文件内容、配置、模型、相关代码或依赖版本变化，以及产物缺失时，会重建该图。单张处理失败会记录错误并继续下一张。`retry-failed` 可单独重试失败项。`--limit` 统计尝试处理的图片，跳过项不占用限额。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 main.py detect --resume
.\.venv\Scripts\python.exe -X utf8 main.py retry-failed
.\.venv\Scripts\python.exe -X utf8 main.py detect --limit 100 --no-resume
~~~

检测使用有界预读和单个 OCR 推理实例。可调整 processing.batch_size、processing.workers 和 ocr.cpu_threads。两万张规模的耗时和存储占用尚无实测。

## 重新生成合成验证

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
.\.venv\Scripts\python.exe -X utf8 scripts\generate_test_images.py
.\.venv\Scripts\python.exe -X utf8 main.py detect --input .\artifacts\synthetic\input --run-dir .\artifacts\synthetic\run
.\.venv\Scripts\python.exe -X utf8 scripts\inspect_results.py
Invoke-Item .\artifacts\synthetic\evaluation\index.html
~~~

合成数据含四种分辨率、部分断开的红框、中文白字及红字叠加、模拟烟火和无叠加对照。报告展示原图、像素级真值、预测掩膜，并按像素计算 Precision、Recall、IoU。这些指标用于合成数据上的掩膜定位。

## 使用已有掩膜修复

在同一个输入和运行目录执行 `clean`。它读取 `detect` 生成的掩膜和 SQLite 检测记录，自动校验来源、尺寸、二值格式、面积和已记录的哈希。尚未检测和空掩膜的图片会跳过，校验错误会记为失败。

~~~powershell
# 仅用 OpenCV 试修，默认 Telea
.\.venv\Scripts\python.exe -X utf8 main.py clean --backend opencv --limit 10

# 已安装 LaMa 时，允许自动为复杂区域选择后端
.\.venv\Scripts\python.exe -X utf8 main.py clean --enable-lama --limit 10
Invoke-Item .\reports\clean-index.html

# 同一模式下续跑，已完成且产物齐全的图片会跳过
.\.venv\Scripts\python.exe -X utf8 main.py clean --enable-lama --resume
~~~

默认模式为 `hybrid`，按掩膜宽度、面积和周边纹理选择算法。LaMa 默认关闭，混合模式在模型不可用时自动使用 OpenCV。可用 `--backend lama --enable-lama` 显式使用 LaMa，模型加载失败时记为处理失败。OpenCV 的算法和半径由 `inpaint.opencv_method` 和 `inpaint.opencv_radius` 设置。

LaMa 在本机已用 PyTorch 2.10.0+cu128 验证 CPU 和 RTX 5070 Ti 推理。其他环境的安装方式、模型路径及校验见 [模型说明](models/README.md)。在 config.yaml 设置 processing.device: cpu 可强制 CPU。默认 auto 优先 CUDA，并可在 CUDA 不可用或推理遇到 CUDA 错误时切回 CPU。程序运行时直接读取本地权重。

| 修复产物 | 内容 |
| --- | --- |
| output/cleaned/ | 通过修复检查的图像，默认按原文件名、相对目录和格式保存 |
| output/compare/ | 原图、紫色掩膜叠加、修复图三联预览 |
| output/repair_details/ | 后端、设备、路由依据和来源哈希 |
| reports/clean-index.html | 修复结果和失败信息 |
| reports/clean-tasks.csv、reports/clean-summary.json | 修复记录与计数 |

程序在编码前自动检查图像尺寸、数据类型和掩膜外像素。JPEG 默认质量 98，重新编码可能使掩膜外的 JPEG 像素出现少量变化。可将 `output.image_format` 设为 `png` 保留修复后的像素。无损输出支持 8 位透明通道。输入位深或色彩模式不受支持时记为失败。修复输出按 EXIF 统一到显示方向。

使用合成测试验证修复时，在完成上面的合成检测后执行以下命令。评估页将修复图加入同一组对照，掩膜 Precision、Recall 和 IoU 仍只由两个掩膜计算。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 main.py clean --backend opencv --input .\artifacts\synthetic\input --run-dir .\artifacts\synthetic\run
.\.venv\Scripts\python.exe -X utf8 scripts\inspect_results.py --include-repairs --results .\artifacts\synthetic\repair-evaluation
~~~
