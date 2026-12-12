# LoRA 数据集处理流水线

[English](README.md) · [公开样例与实测局限](benchmarks/README.md) · [许可范围](THIRD_PARTY_NOTICES.md)

主程序使用 MIT 许可。仓库中的可选 M2FP 适配器含非商业条款，主程序安装包不包含该适配器和任何模型权重。

运行 `run` 时扫描 `input/` 和 `process/quality/`，在本地 CPU 评估质量。通过的原图放在 `input/`，未通过的图按原因放入 `process/quality/`。检测 agent 按中文描述定位目标。清晰度节点逐框判断，裁剪节点按原分辨率导出区域。通过的裁剪图进入英文打标，未通过的单独保存到 `process/clear/`。

## 从源码安装

在 Linux 上使用 Python 3.11 或更高版本。从项目根目录运行以下命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
```

## 统一部署配置

在运行命令的目录中保存一份私有的 `.env`。项目仅发布 [`.env.example` 模板](.env.example)。以下命令也适用于 Wheel 安装，仅在文件不存在时创建它。已有 `.env` 时直接编辑原文件。

```bash
(
  umask 077
  set -C
  .venv/bin/lora-dataset env-example > .env
)
```

模板只包含数据目录和主模型配置。可在 `.env` 中设置 `LORA_ROOT` 指向数据根目录。只做整图质量筛选时，模型设置可以留空。首次初始化后保留 `targets.yaml` 中的空目标列表即可。

```bash
.venv/bin/lora-dataset doctor
.venv/bin/lora-dataset init
```

检测和打标要求配置主模型，即使启用了辅助视觉插件也需要填写 `LLM_BASE_URL` 和 `LLM_MODEL`。服务需支持视觉、多轮工具调用、强制工具选择和指定函数的 Chat Completions 接口。

```dotenv
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_MODEL=实际部署的视觉模型名
# LLM_API_KEY_FILE=~/.config/lora/key
```

| 配置 | 用法 |
| --- | --- |
| `LORA_ROOT` | 数据根目录，可用 `--root` 临时指定其他目录。 |
| `LLM_BASE_URL`、`LLM_MODEL` | 检测、打标共用的服务地址与模型名。 |
| `LLM_API_KEY_FILE` 或 `LLM_API_KEY` | 需要认证时二选一，建议引用受保护的密钥文件。 |
| `LLM_ENABLE_THINKING` | 仅服务支持 `chat_template_kwargs` 扩展时按需填写，两个节点也可独立覆盖。 |

以下配置按需添加到同一份私有 `.env`。

- 节点覆盖项可以将 `LLM_` 换成 `DETECT_` 或 `CAPTION_`。例如，同一服务器上的打标模型可用 `CAPTION_MODEL` 指定。设置不同的 `CAPTION_BASE_URL` 时，需要认证的服务应单独配置密钥。
- 内置分割可通过 `SEGMENTATION_PYTHON` 和 `SEGMENTATION_MODELS_DIR` 指定解释器和权重目录。
- 在节点的 `plugins.toml` 启用插件后，运行 `lora-dataset plugin-env` 查看所需变量。命令只列出已启用插件的空白赋值行，区分必填与可选，不显示值，也不执行插件。清单包含已配置的变量，只需补上缺少的条目，避免重复追加。[插件配置示例](examples/plugins.md)

每次启动只读取一份部署文件。优先使用 `--env-file 路径`，其次是环境变量 `LORA_ENV_FILE`，然后是当前工作目录中的 `.env`。可编辑安装也可回退到项目根目录。命令行环境中已存在的同名变量优先，内置配置的相对路径按该文件所在目录解析。程序直接读取配置，配置项不会导出到当前终端。

```bash
.venv/bin/lora-dataset doctor --probe
# 若文件保存在 ~/.config/lora/.env，可改用下面的命令
# .venv/bin/lora-dataset doctor --env-file ~/.config/lora/.env
```

`doctor` 离线检查配置，不扫描图片。`--probe` 只将程序生成的纯色色块发送给模型。请确认工作目录、服务地址和插件可信，正式运行时图像会发送给配置的服务。目标名称和描述仍在数据目录的 `targets.yaml` 编辑，质量门槛保留在 `quality.toml`。

**从旧版升级**　旧环境变量 `BASALT_*`、`OPENAI_*`、`LORA_MODEL`、`LORA_SEGMENTATION_*` 和原有节点 TOML 部署配置仍兼容。建议将部署信息移入 `.env`，通过 `doctor --probe` 验证后清除重复配置。请勿将真实 `.env` 和密钥提交到仓库。

## 安全导入与预演

```bash
.venv/bin/lora-dataset import --source "$HOME/photos"
.venv/bin/lora-dataset run --dry-run
.venv/bin/lora-dataset run
.venv/bin/lora-dataset status
```

`import` 从外部目录复制图片，保留目录层级。源目录须与数据根目录互不包含。相同路径且内容相同的文件会跳过，不同内容会报冲突。也可自行把副本放进 `input/`。`run --dry-run` 只预演整图质量分流，不写入数据目录，不调用模型，不预测定位或裁剪结果。正式运行会移动工作区内的原图、清理不再符合条件的派生结果。普通 TXT、JSON 等非图像文件留在原处。解码失败的图像后缀文件会被筛出。

`--root` 优先于 `LORA_ROOT`。若都未设置，优先沿用已有数据库的 `~/share/lora`，否则默认 `~/lora-data`。首次运行会复制提示词及配置，升级不会覆盖已有工作区的修改。

`run` 返回本次评估通过数 `kept`、未通过数 `quality`（同一原图计一次）、操作错误数，以及各目标的检测和裁剪统计。图片被判为不合格属于正常分流。操作错误返回退出码 1，可在数据库的 `error` 列查看原因。`status` 按状态和去向汇总历次处理记录。使用 `--root` 可指定其他数据根目录。

下文用 `$LORA_ROOT` 表示实际数据根目录。

```text
$LORA_ROOT/
├── quality.toml                 # 质量阈值和调整方向
├── targets.yaml                 # 中文检测目标列表
├── input/                       # 投入原图，质量通过后原地保留
├── output/                      # 按目标与原图层级保存的裁剪 PNG 及同名 TXT
├── process/
│   ├── quality/                 # 每个原因目录下按原图层级保存
│   │   ├── low_detail/          # 清晰度不足
│   │   ├── high_noise/          # 噪点过高
│   │   ├── too_dark/            # 过暗
│   │   ├── too_bright/          # 过亮
│   │   ├── low_contrast/        # 对比度不足
│   │   └── invalid/             # 尺寸过小、多帧或解码失败
│   ├── detect/                  # 按目标和原图相对路径保存框 JSON 与预览
│   ├── focus/                   # 命中时保存逐框清晰度 JSON 和预览
│   └── clear/                   # 清晰度未通过的原分辨率裁剪 PNG，无 TXT
├── database/processing.sqlite3  # SQLite 及其运行时文件
├── plugins/                     # 每个插件一个目录，内含 plugin.toml
└── agent/                       # 按节点分为 detect/ 和 caption/ 两个工作区
```

例如 `input/场景A/拍摄1/001.jpg` 同时命中过暗和清晰度不足时，文件出现在 `process/quality/too_dark/场景A/拍摄1/001.jpg` 和 `process/quality/low_detail/场景A/拍摄1/001.jpg`。两个目录项是同一原图的硬链接，只占一份图片存储。修改其中一处的图片内容会同步影响其他链接。按原相对路径合并时，先去掉原因目录层，再对同一路径的硬链接去重。

## 评价规则

编辑数据根目录的 `quality.toml`。每个参数旁都标明了放宽筛选的调整方向。过亮、过暗、低对比度各有两项条件，须同时满足才会触发该原因。只要触发任一原因，该图就会被筛出。

- 提高通过率时，可调低 `min_edge_detail`、`dark_median`、`min_percentile_span`、`min_rms_contrast`。
- 也可调高 `max_noise_sigma`、`bright_median`、`min_shadow_clip_fraction`、`min_highlight_clip_fraction`。

| 原因代码 | 默认触发条件 |
| --- | --- |
| `low_detail` | `edge_detail < 2.5`。在长边最多 1280 像素的灰度预览上计算各区强边缘响应，低纹理内容也可能触发。 |
| `high_noise` | 原尺寸低纹理块的 Haar 亮度噪声估计 `sigma > 12`（8 位灰度级）。无有效估计时记录 null。 |
| `too_dark` | 亮度中位数 ≤ 35，且亮度 ≤ 2 的像素占比 ≥ 20%。 |
| `too_bright` | 亮度中位数 ≥ 220，且亮度 ≥ 253 的像素占比 ≥ 20%。 |
| `low_contrast` | 亮度 P95−P05 < 30，且全图亮度标准差 < 10。 |

分析视图应用 EXIF 定向和透明区域白底合成。亮度统计基于 8 位灰度。另外保存相对清晰度网格、候选焦点框及定位状态，框坐标对应定向后的原图。像素测量由包内的 `diagnostics.py` 独立完成。质量未通过的原图通过文件系统直接移动，保留原编码、EXIF 和文件内容。

短边不足 32 像素、多帧和解码失败的文件统一归入 `process/quality/invalid/`，保留原相对路径。数据库的 `reasons` 字段分别记录 `too_small`、`multiple_frames` 和 `decode_error`。下次运行会自动合并旧目录。

超过 4000 万像素时，质量筛选、目标检测和英文打标使用按比例缩至长边最多 4096 像素的分析图。噪点评估也基于该分析图。检测框和焦点位置以 EXIF 定向后的原始尺寸记录，裁剪节点直接读取原图像素，输出原分辨率 PNG。超大裁剪图仅在打标时缩放。首次运行会按原相对路径复评旧版 `pixel_limit` 中的文件，并移除空目录。

### 调整阈值后的复评

保存后运行 `lora-dataset run`。也可用 `--config /绝对路径/quality.toml` 临时覆盖本次配置。程序比对实际阈值，修改注释不会触发复评。修改 `[thresholds]` 下的整图阈值后，`run`、`detect`、`caption` 都会先复评两边的原图，再按当前 `targets.yaml` 补做后续节点。阈值一致时，`detect` 和 `caption` 仍可单独执行。

- 文件内容、签名和测量算法一致时，使用 SQLite 保存的指标重新判定。增加或减少命中原因时，程序会同步增删相应原图链接。
- 新通过的图片回到 `input/` 原相对路径，并继续检测、裁剪和打标。一直通过的图片可复用已有检测和标注。
- 新筛出的图片移入对应的原因目录。程序删除该原图各个目标的检测和清晰度 JSON、预览、两处裁剪 PNG、英文 TXT 及关联的下游数据库记录。质量判定历史保留。外部修改过的裁剪图和标注会触发冲突保护。
- 首次运行自动整理旧版 `process/quality/` 下直接存放的原图。输入和质量目录须位于支持硬链接的同一文件系统。相对路径相同但指向不同文件时，保留现场并记录错误。

## 记录与恢复

SQLite 表 `processing_records` 保存源相对路径、SHA-256、目标分支、各项指标、拒绝原因、处理状态及时间。`policies` 保存规则快照。可用以下查询查看最近的结果。

```sql
SELECT relative_path, destination, state, reasons, error, finished_at
FROM processing_records ORDER BY id DESC LIMIT 20;
```

运行环境为 Linux。同一数据目录一次只运行一个分流进程。input 和 process/quality 使用同一文件系统，支持禁止覆盖的原子移动。先提交 SQLite 移动意图，再移动文件，最后标记完成。中断后再次运行 `run` 会先核对并恢复待完成记录。移动遇到同名文件时保留现场并登记冲突。首次运行新版 run 时会按旧的移动记录、文件签名和内容哈希，将旧 output 中可核实的通过原图迁回 input。

## 开发

```text
pyproject.toml                    包、依赖和命令入口
src/lora_dataset_pipeline/
├── cli.py                        命令入口和预检
├── defaults.toml                 默认阈值
├── diagnostics.py                像素统计与焦点定位
├── assessment.py                 解码、配置校验、质量判定
├── pipeline.py                   扫描、移动、预演和恢复
├── ingest.py                     只读访问外部原图目录
├── doctor.py                     配置检查与模型探测
├── detection/                    定位和可复用工具
├── focus.py                      逐框清晰度评价
├── cropping.py                   依原图坐标裁剪
├── caption/                      上下文打标
├── plugins/                      插件目录管理、工具类型、会话引用和图像处理
├── segmentation/                 可选分割服务
└── records.py                    SQLite 记录与规则快照
tests/test_pipeline.py            分流和恢复测试
```

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/lora-dataset init
.venv/bin/python -m unittest discover -s tests -v
```

## 描述定位节点

在数据根目录编辑 `targets.yaml`。每个目标的 `name` 用作输出目录名，`description` 同时传给检测和打标模型。用 `|-` 开始多行描述，将正文缩进到字段下方。可分段写匹配条件、排除条件和框选规则，正文中的冒号与井号会原样保留。配置不设描述字数上限，实际可处理长度取决于模型的上下文窗口。

```yaml
targets:
  - name: 咖啡碟
    description: |-
      框住咖啡杯正下方的碟子，包含可见的完整碟沿。
      排除旁边独立的餐盘。

      同一画面有多个杯碟组合时，每只碟子单独框出。
  - name: 猫眼
    description: |-
      框住猫脸上鼻梁两侧可见的眼睛，每只眼睛单独给框。
```

首次初始化会创建 `targets.yaml`。已有旧版 `targets.toml` 的目录会在创建 YAML 时导入其中的目标。

```bash
# 质量评价、按目标检测、逐框检查清晰度、裁剪和英文打标
.venv/bin/lora-dataset run
# 对已通过质量评价的原图补做检测、逐框检查清晰度、裁剪和打标
.venv/bin/lora-dataset detect
```

例如“猫眼”的结果在 `process/detect/猫眼/` 和 `output/猫眼/`。同名修改描述后运行 `detect` 或 `run`，该目标按新描述在原目录更新，其他目标仍可复用。

空列表只做质量分流。每次检测扫描 `input/` 中最近质量记录为通过且文件签名、内容哈希均匹配的图片，记录相对路径、内容 SHA-256、目标和 agent 配置版本。新增图片、目标或配置版本会补算。相同组合的命中和未命中都复用，失败在下次调用时重试。SQLite 表 `grounding_results` 保存每次组合的 `status`、完整结果和错误。

例如 `input/相册/001.jpg` 完成“苹果”检测后生成两份文件。

```text
process/detect/苹果/相册/001.json
process/detect/苹果/相册/001.jpg
```

JSON 与原图同名并使用 `.json` 扩展名。同目录中遇到 `001.png` 和 `001.jpg` 时，分别使用 `001.png.json` 和 `001.jpg.json`，两份预览始终保留原图文件名。坐标为 EXIF 定向后原图的半开像素框 `[left,top,right,bottom]`。预览保留图片名，最长边 384 像素，5 像素亮红色目标框和编号与 JSON 列表顺序一致。包含路径分隔符、特殊字符或过长的目标描述，会使用可读前缀和短哈希作为目录名，JSON 记录完整原文。

未命中的标注写入 `status: absent`、`note: 未命中` 和空的 `boxes`，预览沿整图四边绘制 5 像素亮绿色框。图片或配置改变后，检测会更新对应的标注和预览。历史命中及未命中的展示文件均可从缓存补回。

可选分割组件见[安装指南](examples/segmentation.md)，默认从数据根目录下的 `models/segmentation/` 读取权重。检测节点在批次开始时检查本机可用的模型和依赖，首次调用对应工具时加载 CPU 模型。可用模型组合或锁定版本变化时，下次检测按新的配置生成结果。

Agent 看到定向后的全图，可请求 SAM3 英文文字分割、M2FP 人物及部位分割、局部放大或编号候选框叠图，再调用 `submit_boxes` 提交。模型在 0–1000 的全图坐标系里提出框。选中分割实例时使用掩膜边缘直接换算原图像素框。每张图片最多 7 轮，预览最长边为 896 像素，局部放大从当前分析图取样。中间工具图仅在内存传递。

## 检测框清晰度检查

命中目标后，在本地 CPU 上按框估计可见细节，无额外模型调用。整图质量门槛仍决定原图是否留在 `input/`。同一原图的各个框独立分流，保留检测预览里的编号。例如 `input/相册/001.jpg` 中第一颗苹果清晰，第二颗失焦，生成以下文件。

```text
process/focus/苹果/相册/001.json       # 逐框指标、阈值、结论和原因
process/focus/苹果/相册/001.jpg        # 绿色通过，红色未通过，黄色无法判断
output/苹果/相册/001_1.png
output/苹果/相册/001_1.txt
process/clear/苹果/相册/001_2.png
```

配置位于数据根目录的 `quality.toml`。旧配置缺少此节时使用以下默认值。减小任一数值下限可放宽筛选。

```toml
[focus]
enabled = true
min_edge_detail = 2.5
min_relative_sharpness = 0.5
min_clear_coverage = 0.4
```

对同一张图使用长边最多 1280 像素的灰度分析图。计算经降噪的边缘响应，按约 40 像素的网格统计最强 10% 的响应均值。亮度标准差低于 3 的平坦网格不参与计算。框内忽略边缘 3 像素，剩余短边不足 16 像素或没有有效网格时标记为 `uncertain` 并放行。

- 框内有效网格平均分低于 `min_edge_detail` 时筛出。
- 相对清晰度等于框内平均分除以全图有效网格分数的第 95 百分位。清晰覆盖率是同时达到绝对和相对下限的有效网格占比。相对清晰度和覆盖率同时低于下限时也会筛出。
- 该方法估计局部细节，无法还原相机对焦点。高反差背景、低反差主体可能影响判断。可结合预览调整下限。

`focus_results` 表缓存各框网格分数和判定。仅调整 `[focus]` 后运行 `run`、`detect` 或 `caption`，已配置目标的检测框不变时会复用分数。新通过的框进入 `output/` 并打标，新筛出的框进入 `process/clear/` 并清理原有的自动标注。关闭 `enabled` 会让所有命中框通过。未命中时只保留检测节点的结果。

## 按检测框裁剪

每个命中框对应一张原分辨率 PNG。节点先按 EXIF 定向原图，再按 JSON 中的半开像素坐标裁剪。框的编号对应检测预览中的序号。未命中保留标注和绿色全图预览，裁剪数为 0。

例如 `input/相册/001.jpg` 对目标“苹果”命中且全部通过清晰度检查时，若只有一个框则生成 `output/苹果/相册/001.png`。命中两次时，生成 `001_1.png`、`001_2.png`。遇到原图同名或编号冲突时，文件名按来源消歧。SQLite 的 `crop_files` 表登记输出路径、目标、来源和坐标指纹。重复调用会复用完整裁剪，补回缺失文件，更新命中数量发生变化的结果。`crop_files.bucket` 标明去向。命令返回的 `crops` 为进入 `output/` 的数量（含复用），`focus_rejected` 为进入 `process/clear/` 的数量，`focus_uncertain` 为因纹理不足而放行的数量。

## 裁剪图英文标注

每张进入 `output/` 的裁剪图对应一个独立的视觉模型会话。第一轮观察完整原图，通过 `describe_source` 记录整图描述，随后收到目标名称、原图中的框坐标与实际裁剪图。模型可以调用 `inspect_detail` 放大原图或裁剪图的局部，或用 `workspace_file` 记录观察，在信息足够时通过 `submit_caption` 提交英文自然语言描述。整图描述用来辨认主体，最终正文描述裁剪范围内可见的内容。

TXT 与裁剪图同目录、同名，例如 `output/苹果/相册/001_1.png` 对应 `001_1.txt`。正文是 UTF-8 英文段落。原图描述与逐轮工具名称存入 SQLite 的 `crop_captions.trace`。无命中时跳过此节点。

```bash
# 仅处理已生成且对应当前 targets.yaml 目标的裁剪图
.venv/bin/lora-dataset caption
```

打标提示词、推理参数和工具定义分别在 `$LORA_ROOT/agent/caption/system.md`、`agent.toml` 和 `tools.json`，模型生成的工作文件位于该目录的 `files/`。修改打标配置后，重新运行 `caption` 即可更新标注。已完成的标注按裁剪来源、框坐标和配置版本复用。丢失的 TXT 可从数据库补回。外部编辑的 TXT 遇到写入冲突时会保留并记录错误。使用 `status` 查看待处理、完成和失败数，逐文件错误保存在 `crop_captions.error`。

## 检测和打标插件

检测和打标的主模型可以自行组合工具。例如，打标时先看整图，提交 `describe_source` 后打开裁剪图，再截取标签区域，把整图和标签特写一起交给辅助视觉模型辨认小字。主模型核对证据后提交英文描述。工具生成的临时图片保留在当前会话的内存中，训练集中的裁剪图保持不变。

`lora-dataset init` 将四个内置插件安装到数据目录的 `plugins/` 下，已有目录和节点配置会保留。

| 插件目录 | 功能 | 新工作区默认启用节点 |
| --- | --- | --- |
| `image-ops` | 查看尺寸、裁剪、缩放、叠图、处理掩膜、绘制定位框 | 检测、打标 |
| `segmentation` | 用本地模型分割，返回候选框及可用的掩膜 | 检测，需要可用模型 |
| `vision-review` | 让另一个视觉模型在一次请求中对照 1–4 张图 | 按需启用 |
| `color-analysis` | 本地测量主要颜色 | 按需启用 |

新工作区的 `agent/detect/plugins.toml` 默认选择 `["segmentation", "image-ops"]`，`agent/caption/plugins.toml` 默认选择 `["image-ops"]`。要在打标时增加视觉复核和颜色测量，编辑后者。

```toml
[plugins]
enabled = ["image-ops", "vision-review", "color-analysis"]
```

用 `lora-dataset plugin-env` 查看所需配置，将辅助模型地址、名称和认证信息填入私有 `.env`。辅助模型独立认证，默认每个会话最多调用两次。每次 `aux_second_opinion_ask` 按顺序发送 `images` 指定的图片和一段 `prompt`，返回文本 `answer`。图像操作和颜色测量无需额外变量。[辅助视觉模型配置与调用示例](examples/plugins.md#辅助视觉模型)

每个工具用 `inputs`、`outputs` 声明参数和结果类型，如 `Image`、`String`、`Array<Number>`。模型用本次会话里的图像 ID 选择输入。结果的 `data` 提供值或图像 ID，`refs` 供下一个工具引用。可用 `return_fields` 只取需要的字段。例如分割后可以选中第一个框交给裁剪工具，再用 `aux_image-ops_inspect` 查看临时图片。[串联调用示例](examples/plugins.md#串联工具)

安装自定义插件时，将带有 `plugin.toml` 的目录复制到 `plugins/<插件名>/`，再将目录名加入对应节点列表。支持 Python 函数、HTTP、MCP stdio 和 MCP Streamable HTTP。旧版内联配置仍可用。[可运行的本地插件](examples/plugins.md#本地函数示例) · [旧配置迁移](examples/plugins.md#旧配置迁移)

## 调整检测 agent

检测工作区在 `$LORA_ROOT/agent/detect/`，使用 `--root` 时随数据根目录隔离。首次初始化会从包内 `detection/defaults/` 复制模板，再次运行 `init` 保留人工修改。检测在批次开始时加载配置。

| 工作区文件或目录 | 用途 |
| --- | --- |
| `system.md` | 编辑系统提示词、定位策略和输入示例。 |
| `agent.toml` | 调整每图最多轮数、输出 token 数和温度。模型名称、服务地址和认证统一在 `.env` 配置。 |
| `tools.json` | 原生函数调用清单。可修改给模型的说明及与处理函数兼容的参数约束，或删除可选工具。保留最终提交函数及至少一种取证方式。 |
| `plugins.toml` | 在 `[plugins]` 的 `enabled` 列表中选择该节点使用的插件目录。 |
| `scripts/recipe_*.recipe` | 每个文件对应一个可直接调用的组合工具。第一行选 `sam3(concept)` 或 `m2fp(concept)`，第二行可选 `overlay()` 或 `zoom_best()`。可人工增删改。模型调用 `define_tool` 也会在此创建文件。 |
| `files/<查询ID>/<图像记录ID>/` | 模型通过 `workspace_file` 创建、列举或读取本图的 Markdown、文本及 JSON 文件。按任务与图片隔离，按需创建，单文件上限 16 KiB。 |

例如，要提高小物体复核的优先级，可在 `system.md` 要求模型先放大候选区域，再按原图坐标提交。下次执行同一查询，修改过的提示词、配置、工具定义或人工脚本会触发新版本检测并更新该目标的展示文件。批次内由模型学到的新脚本立即可供后续图片复用。

[公开验证样例及可复用脚本](examples/grounding.md)
