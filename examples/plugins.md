# 给检测和打标 agent 增加辅助工具

## 安装与启用

按照[部署说明](../README.zh-CN.md#统一部署配置)配置主模型，再运行 `lora-dataset init`。以下路径均相对于数据根目录。初始化只安装缺少的内置插件目录，保留已有目录和人工修改。

```text
plugins/
├── image-ops/             内存中的图像和掩膜操作
├── segmentation/          本地模型分割和检测配方
├── vision-review/         请另一个视觉模型复核
├── color-analysis/        本地颜色测量
└── brightness/            下文的自定义插件示例
    ├── plugin.toml        插件类型、工具清单和调用方式
    ├── tools.json         输入、输出类型和工具说明
    └── handler.py         Python 函数实现
agent/
├── detect/plugins.toml    新建时选择 segmentation、image-ops
└── caption/plugins.toml   新建时选择 image-ops
```

自定义插件的目录名只用英文字母、数字、下划线和连字符。将整个目录复制到 `plugins/<id>/`，再把目录名加入需要使用它的节点。两个节点独立选择插件。例如，要在打标时保留本地图像操作，并允许主模型核对细节和测量颜色，将 `agent/caption/plugins.toml` 改为以下内容。

```toml
[plugins]
enabled = ["image-ops", "vision-review", "color-analysis"]
```

`enabled = []` 清空该节点的目录插件。旧版内联配置单独生效。如需在两个节点暂停某个目录插件，可在该插件的 `plugin.toml` 顶层设置 `enabled = false`。检测节点若需保留分割和本地图像操作，请将 `"segmentation"` 和 `"image-ops"` 都列入。分割环境和权重见[安装指南](segmentation.md)。

工具的公开名称一般为 `aux_<目录名>_<工具名>`，例如 `aux_image-ops_crop`。若清单设置了 `alias`，就以别名代替目录名。`tools` 限定允许调用的函数，`max_calls` 可限制每个工具在单次会话中的调用次数。何时调用、调用哪些工具、如何使用结果由主模型决定。

## 按需添加插件变量

主模型与所有插件共用一份私有部署文件 `.env`。检测和打标需要主模型的 `LLM_BASE_URL`、`LLM_MODEL`。仅筛选图像质量时可留空。选好插件后运行以下命令。

```bash
lora-dataset plugin-env
```

命令根据两个节点已启用的插件及其变量引用生成空白赋值行，区分必填与可选项。它不执行插件，也不显示已配置的值。请对照私有 `.env` 只补缺少的条目，避免直接追加全部输出。插件内的 `.env.example` 只用作空白示例，运行时不会从中读取部署值。分割插件的 `SEGMENTATION_PYTHON` 和 `SEGMENTATION_MODELS_DIR` 都是可选项。颜色测量无需额外变量。

填写后用 `lora-dataset doctor` 离线检查配置。加上 `--probe` 后，主模型和启用的辅助视觉模型会收到程序生成的色块图。

## 工具类型和引用

工具用扁平的 JSON 对象声明 `name`、`description`、`inputs` 和 `outputs`。`inputs`、`outputs` 将字段名映射到类型，输入默认必填，可用 `optional` 列出选填字段。类型名区分大小写。宿主负责把声明转换成主模型可调用的函数。

| 类型 | 模型传入的值 | 实现收到的值 |
| --- | --- | --- |
| `Image` | 本次会话的图像 ID，或指向图像的 `$ref` | 图片像素，传递格式见下表 |
| `String`、`Number`、`Boolean` | 文本、有限数值、布尔值，或相应引用 | 解析后的值 |
| `Array`、`Object` | JSON 数组、对象或引用 | JSON 数据 |
| `Array<Number>`、`Array<Array<Number>>` | 一个框、多个框等 | 逐项检查类型的数组 |
| `Array<Image>` | 一组图像 ID 或引用 | 按输入顺序传递的图片 |

插件需要像素时，请为相应字段声明 `Image` 或 `Array<Image>`。把图片 ID 当作 `String` 传入时，实现只收到文本。工具参数中禁止用本机路径、网址或 Base64 替代图像 ID。

| 调用对象 | 宿主传给实现的图片 |
| --- | --- |
| 内置 `image-ops` | 当前内存中的分析图，可先从大图截取细节 |
| 类型化 Python、普通 HTTP、MCP | 无前缀的 Base64 PNG，长边最多 896 像素 |
| 内置分割和视觉复核 | 无前缀的 Base64 JPEG，长边最多 896 像素 |

### 会话中的数据

启用类型化工具后，每次检测任务和每张裁剪图的打标任务都有独立的引用。主模型从消息中的 `references` 读取 ID，跨任务不能复用。模型看到的预览可能已经缩小，分析图也可能经过[大图降采样](../README.zh-CN.md#评价规则)。最终导出仍从原图裁剪。

| 阶段 | 可使用的引用 |
| --- | --- |
| 检测开始 | `source`、`source_size`、`target`、`target_description` |
| 打标开始 | `source`、`source_size` |
| 打标提交 `describe_source` 后 | 保留整图引用，新增 `crop`、`crop_size`、`target`、`target_description`、`source_description`、`bbox` 和 `annotations` |

`annotations` 包含整图描述 `source_description` 和裁剪框 `bbox_px`。`bbox` 表示裁剪框在定向原图中的像素坐标。`image-ops` 与分割工具的定位框采用所传图片上的 0–1000 整数坐标，顺序为左、上、右、下。把像素框交给这些工具前，先按原图宽高换算。局部图中的框也要映射回整图后才能提交给检测节点。

### 选择和复用输出

- `return_fields` 是宿主保留的可选参数，值为至少包含一个字段名的无重复数组。省略时返回全部声明的输出。插件不能把它写进 `inputs`。
- `data` 给出选中字段的值。图片以 ID 表示，图像数组中的每一项都有自己的 ID。`refs` 为每个返回字段提供一个可复用的引用。返回图片时，`image_sizes` 给出尺寸，`preview_ref` 标明本轮展示的第一张图。要看其他图，调用 `aux_image-ops_inspect`。
- 用 `{"$ref":"text_7c3a20_003"}` 引用一段文本。同样的语法可以引用数值、整个数组或对象。用 `path` 选择对象属性或数组成员，例如 `{"$ref":"array_7c3a20_005","path":[0]}` 选择第一项，`{"$ref":"object_7c3a20_009","path":["bbox_px",0]}` 选择标注中框的左边界。数组下标从 0 开始。引用必须来自当前会话，示例 ID 需要按实际返回值替换。

## 串联工具

以下示例展示主模型在不同轮次发出的工具参数。假设它在检测一只杯子，初始 `references.source` 为 `image_7c3a20_001`。使用本例需启用 `segmentation` 和 `image-ops`，并安装 SAM3。

**1. 请求候选框。** 调用 `aux_segmentation_segment`，只取定位框和分数。

```json
{"image":"image_7c3a20_001","model":"sam3","concept":"cup","return_fields":["boxes","scores"]}
```

假设结果包含以下字段。

```json
{
  "data":{"boxes":[[120,200,510,800]],"scores":[0.92]},
  "refs":{"boxes":"array_7c3a20_005","scores":"array_7c3a20_006"}
}
```

**2. 取出第一个框并裁剪。** 当 `data.boxes` 非空时，调用 `aux_image-ops_crop`。同一张图上的框可直接传递，无需模型抄写坐标。

```json
{"image":"image_7c3a20_001","box":{"$ref":"array_7c3a20_005","path":[0]}}
```

**3. 查看或复核。** 假设上一步返回 `data.image = "image_7c3a20_007"`。调用 `aux_image-ops_inspect` 可以只查宽高。若想把候选区域和整图一起交给辅助模型，请启用 `vision-review` 并使用下一节的调用方式。

```json
{"image":"image_7c3a20_007","return_fields":["width","height"]}
```

检测 agent 核对主体和边界后，通过 `submit_boxes` 提交整图坐标。检测节点保留原有的 `segment` 和配方调用，便于从整图获取可提交的候选编号。只有工具明确给出的候选编号才可传给 `submit_boxes.ids`。数组引用和图片 ID 不能用作候选编号。

### 操作掩膜

`aux_segmentation_segment` 对 SAM3 使用英文物体名称，对 `m2fp-r101-cihp` 使用该模型支持的类别。可请求 `boxes`、`scores` 和 `masks`。有结果时，分数和掩膜与框的顺序对应。没有命中时相关数组为空，分数未知时 `scores = []`，后端不支持掩膜时 `masks = []`。没有可用模型时，分割工具不出现在工具列表中。

掩膜尺寸与分割模型收到的缩放 JPEG 一致。若分析图更大，先用 `aux_image-ops_inspect` 取得分析图的 `width`、`height`，再将选中的掩膜交给 `aux_image-ops_resize` 调整到同样大小。灰度掩膜用最近邻缩放。每边最多 4096 像素，总计最多 1600 万像素。分析图超过该限制时，可先缩小分析图来匹配掩膜。`aux_image-ops_apply_mask` 接收同尺寸的 `image` 和 `mask`，白色区域保留，黑色区域透明。需要核对结果时，还可以使用 `overlay`、`draw_boxes`、`threshold_mask` 或 `invert_mask`。完整输入输出见[图像工具清单](../src/lora_dataset_pipeline/plugins/builtin/image-ops/tools.json)。

## 辅助视觉模型

在 `plugins/vision-review/plugin.toml` 调整辅助模型的用途和预算。插件清单直接填写各字段。`description` 帮助主模型决定何时提问。辅助模型的系统提示词在同目录的 `prompt.md` 中，可用清单里的 `system_prompt` 覆盖。`tools.json` 定义单个 `ask` 工具。

```toml
kind = "vision"
alias = "second_opinion"
env_prefix = "VISION_AUX"
description = "Check ambiguous details such as small text or patterns."
max_calls = 2
max_tokens = 256
temperature = 0.0
timeout = 60
version = "2"
# system_prompt = "Report only visible evidence. Say when a detail is unclear."
```

仅使用示例中的 `env_prefix` 时才需要以下变量。把服务地址和模型名填入私有 `.env`。认证按需选用 `VISION_AUX_API_KEY_FILE` 或 `VISION_AUX_API_KEY`，插件不继承主模型的密钥。仅当服务支持思考开关时才填写 `VISION_AUX_ENABLE_THINKING`。

```dotenv
VISION_AUX_BASE_URL=http://127.0.0.1:9000/v1
VISION_AUX_MODEL=your-vision-model
# VISION_AUX_API_KEY_FILE=/path/to/private/key
# VISION_AUX_ENABLE_THINKING=false
```

主模型调用 `aux_second_opinion_ask` 时可以按顺序提供 1–4 张图片，配合一个独立的问题。以下参数沿用前面整图和杯子特写的示例 ID。

```json
{
  "images":["image_7c3a20_001","image_7c3a20_007"],
  "prompt":"Image 1 shows the full scene. In image 2, which letters are legible on the cup? Report only clearly visible letters."
}
```

每次调用只发送一次兼容 OpenAI Chat Completions 的多模态请求。辅助模型看到自己的系统提示词、当前问题和指定图片，返回文本 `answer`。主模型可以通过 `data.answer` 阅读回答，也能用 `refs.answer` 将文字传给其他工具。默认每次会话最多调用两次，同一张裁剪图的整图和细节阶段共用次数。超时或回复无效时，主模型收到工具错误，自行决定下一步。

要接入多个辅助模型，复制整个插件目录，给每份设置独立的目录名、`alias`、`env_prefix` 和用途。将新目录名加入节点列表，重新运行 `lora-dataset plugin-env`。

## 本地函数示例

要体验现成的颜色测量，可启用 `color-analysis`。它的[清单](../src/lora_dataset_pipeline/plugins/builtin/color-analysis/plugin.toml)、[工具定义](../src/lora_dataset_pipeline/plugins/builtin/color-analysis/tools.json)和[处理脚本](../src/lora_dataset_pipeline/plugins/builtin/color-analysis/handler.py)可供参考。

下面实现一个计算平均灰度的工具，在 `plugins/brightness/` 下创建三个文件。数值是工具收到的图片的灰度均值，范围为 0–255。

**`plugin.toml`**

```toml
kind = "function"
script = "handler.py"
tools = ["measure"]
timeout = 30
```

**`tools.json`**

```json
[
  {
    "name":"measure",
    "description":"Measure mean grayscale intensity from 0 to 255. The default threshold is 128.",
    "inputs":{"image":"Image","threshold":"Number"},
    "optional":["threshold"],
    "outputs":{"mean":"Number","is_bright":"Boolean"}
  }
]
```

**`handler.py`**

```python
import base64
from io import BytesIO
import json
from pathlib import Path
from PIL import Image, ImageStat


def list_tools():
    return json.loads(Path(__file__).with_name("tools.json").read_text(encoding="utf-8"))


def call_tool(name, arguments):
    if name != "measure":
        raise ValueError("Unknown tool")
    threshold = arguments.get("threshold", 128)
    if type(threshold) not in (int, float) or not 0 <= threshold <= 255:
        raise ValueError("Expected a threshold between 0 and 255")
    data = base64.b64decode(arguments["image"], validate=True)
    with Image.open(BytesIO(data)) as image:
        mean = ImageStat.Stat(image.convert("L")).mean[0]
    return {"mean": mean, "is_bright": mean >= threshold}
```

先进入 `plugins/brightness/`，用安装项目的 Python 环境和一张程序生成的灰色图测试。命令不访问数据集图片。

```bash
python - <<'PY'
import base64
from io import BytesIO
from PIL import Image
from handler import call_tool, list_tools

buf = BytesIO()
Image.new("L", (16, 16), 160).save(buf, "PNG")
image = base64.b64encode(buf.getvalue()).decode("ascii")
result = call_tool(list_tools()[0]["name"], {"image": image})
assert result == {"mean": 160.0, "is_bright": True}
print(result)
PY
```

将 `"brightness"` 添加到节点的 `enabled` 列表，回到部署目录运行 `lora-dataset doctor`。主模型可以调用 `aux_brightness_measure` 并传入 `{"image":"image_7c3a20_007","return_fields":["mean"]}`。脚本返回两个字段，宿主只向主模型发布 `mean`。实现也可以用 `{"structuredContent":{"mean":160.0,"is_bright":true}}` 包装结果。

每次调用在独立的 Python 子进程中执行。需要跨图保留模型权重时，可改用常驻 HTTP 或 MCP 服务。旧脚本的 `TOOLS` 和 `call(name, arguments)` 接口仍可用。

### 给子进程传递自定义变量

自己的 `function` 或 `mcp-stdio` 插件要读取权重路径和设备名时，在 `plugin.toml` 顶层加入以下字段。

```toml
env = { WEIGHTS = "MY_SEG_WEIGHTS", DEVICE = "MY_DEVICE" }
version = "1"
```

左侧是子进程读取的变量名，右侧是私有 `.env` 中的变量名。映射值原样传给该插件的子进程，建议使用绝对路径。除显式声明的映射外，本地 Python 函数只继承 `PATH`、`HOME`、语言和临时目录等基础系统变量。自定义依赖的环境变量需要在 `env` 中逐项声明。

```dotenv
MY_SEG_WEIGHTS=/srv/models/segmenter.pt
MY_DEVICE=cpu
```

## HTTP 服务

在 `plugins/my-http/plugin.toml` 使用以下配置。`url`、`command`、`script` 以及每个 `args` 字符串均可用 `${变量名}` 引用部署配置。认证信息通过 `headers_env` 按名称引用。请勿把密钥放入命令行参数、脚本路径或 URL。

```toml
kind = "http"
url = "${OCR_URL}"
tools = ["read_text"]
catalog = "tools.json"
timeout = 30
version = "1"
# headers_env = { Authorization = "OCR_AUTHORIZATION" }
```

在插件目录的 `tools.json` 声明服务实际接受的参数和输出。

```json
[
  {
    "name":"read_text",
    "description":"Read visible text from an image.",
    "inputs":{"image_base64":"Image"},
    "outputs":{"text":"String"}
  }
]
```

在私有 `.env` 填写服务地址。需要认证时启用 `headers_env`，将完整的请求头值填入 `OCR_AUTHORIZATION`。

```dotenv
OCR_URL=http://127.0.0.1:9100/tools
# OCR_AUTHORIZATION="Bearer replace-with-your-token"
```

宿主向同一地址发送 JSON POST。地址不含内嵌凭证、查询参数或片段。服务直接返回成功的 JSON 对象，客户端不跟随重定向。

1. 配置 `catalog` 时，宿主读取插件目录下不超过 1 MiB 的工具清单。省略时，宿主向服务发送 `{"method":"list_tools"}`，服务返回 `{"tools":[...]}`，其中的列表沿用上述声明。
2. 调用请求形如 `{"method":"call_tool","name":"read_text","arguments":{"image_base64":"..."}}`。服务可返回 `{"text":"OPEN"}` 或 `{"structuredContent":{"text":"OPEN"}}`。HTTP 回复上限 12 MiB。

## MCP 服务

在主程序环境中安装 MCP 客户端。

```bash
.venv/bin/python -m pip install '.[mcp]'
```

使用远端 Streamable HTTP 服务时，可将上面的 `kind` 改为 `"mcp-http"`，并把 `OCR_URL` 指向 MCP 地址。MCP 通过 `tools/list` 发现工具并使用 `tools/call` 调用。可保留本地 `catalog = "tools.json"` 为工具提供类型声明。MCP 服务需要接受对应名称的参数，并在 `structuredContent` 中返回对应字段。省略本地清单时可沿用服务提供的原始 schema 和旧版参数注入。

### 将项目自带的分割作为 MCP 插件

普通本地分割直接在节点列表中启用 `segmentation`。要用独立的 MCP stdio 服务运行分割，可在[安装分割环境](segmentation.md)后新建 `plugins/parts/plugin.toml`。服务工作目录为插件目录。

```toml
kind = "mcp-stdio"
command = "${MCP_PYTHON}"
args = [
  "-m", "lora_dataset_pipeline.segmentation.mcp_server",
  "--root", "${LORA_ROOT}",
  "--python", "${SEGMENTATION_PYTHON}",
  "--models-dir", "${SEGMENTATION_MODELS_DIR}"
]
tools = ["segment"]
image_arguments = { segment = "image" }
timeout = 180
```

在私有 `.env` 填写显式引用的四个变量，已有的条目直接编辑。将 `"parts"` 加入相应节点列表。

```dotenv
LORA_ROOT=/srv/lora-data
MCP_PYTHON=/opt/lora-dataset-pipeline/.venv/bin/python
SEGMENTATION_PYTHON=/opt/lora-dataset-pipeline/.venv-seg/bin/python
SEGMENTATION_MODELS_DIR=/srv/lora-data/models/segmentation
```

## 工具结果与记录

- 类型化工具返回以输出字段命名的对象。图片输出使用裸 Base64 编码的单帧 PNG 或 JPEG，宿主解码后生成引用。工具参数与结果中的文本和数据分别限 32 KiB，图像字节单独处理。
- 每次调用最多传入 8 张图，视觉复核另限 4 张。每个会话最多保留 256 个引用，派生图像累计上限为 4800 万像素。涉及多个掩膜时，按需请求 `return_fields`，避免无谓生成中间图。
- 检测 JSON 的 `trace` 和打标数据库的 `crop_captions.trace` 记录工具名、参数和结果。中间图片在记录中只用 ID 表示。会话结束后，历史 ID 无法再次取图。文本、问题、路径与模型回答可能含有敏感数据，分享记录前请检查。[数据安全说明](../SECURITY.md)
- 选择输出字段不会限制插件接收的输入。主模型可以把整图或派生图交给允许接收图片的服务。启用前检查地址、工具声明和代码。更换远端模型、权重或影响结果的其他外部配置时，递增插件清单的 `version` 以刷新缓存。

## 旧配置迁移

`lora-dataset init` 会安装缺少的包并保留已有目录。升级前备份本地修改，对照[随包提供的版本](../src/lora_dataset_pipeline/plugins/builtin/)逐个合并所需的 `plugin.toml`、`tools.json`、脚本和提示词。若要使用新的图像操作，将 `"image-ops"` 加入节点列表。

旧版内联视觉配置和已有 OpenAI 函数定义的视觉插件仍使用 `question`、`view`、`box`。切换到新版 `vision-review` 的类型声明后，调用参数改用 `images` 和 `prompt`。局部窗口先经 `aux_image-ops_crop` 裁出，再传入返回的图片 ID。旧工具可以继续使用 `context_arguments` 或 `image_arguments`。迁移到类型化接口时，请移除同一工具的自动注入配置，改为在 `inputs` 声明参数并显式传入引用。

旧节点里的 `[plugins.名称]` 表仍可与 `[plugins]` 的 `enabled` 列表共存。迁移时将单个插件表内的字段移到 `plugins/<名称>/plugin.toml` 顶层，删除旧表及其布尔 `enabled` 开关，把相对路径引用的脚本一起移入新目录，再把目录名加入节点列表。每个启用的工具提供方需有唯一别名。

旧检测工作区没有目录列表、没有显式声明 `[plugins.segmentation]` 且未通过 `agent.toml` 的 `[segmentation] enabled = false` 关闭分割时，会沿用原有分割能力。迁移到显式列表后，请将需要保留的 `"segmentation"` 一并列入。

### 旧版工具上下文

在 `plugin.toml` 为每个工具分别配置宿主填充的参数。下例假设 `inspect` 的参数定义中有 `image`、`subject`、`caption` 三个字符串。宿主会从模型可见的参数里移除它们，调用时再注入。因依赖整图描述，该工具在打标提交 `describe_source` 后才提供。

```toml
[context_arguments.inspect]
image = "selected"
subject = "target"
caption = "source_description"
```

| 注入字段 | 内容 |
| --- | --- |
| `current`、`source`、`crop` | 当前视图、整图、裁剪图。图片按裸 Base64 JPEG 传递，最长边不超过 896 像素。 |
| `selected` | 模型可通过可选的 `view` 和 `box` 选择视图及局部窗口。使用此项时工具自身需避开这两个参数名。 |
| `target`、`target_description` | 用户的目标名称和目标描述。 |
| `view`、`source_size`、`crop_size` | 所选视图名、整图尺寸、裁剪图尺寸。 |
| `source_description`、`annotations`、`bbox` | 整图描述、包含 `source_description` 与 `bbox_px` 的对象、当前裁剪框的原图像素坐标。 |

检测只使用 `source`。打标先看整图，提交 `describe_source` 后默认使用 `crop`，可回看 `source`。依赖 `crop`、`crop_size`、`source_description`、`annotations` 或 `bbox` 的工具仅在打标细节阶段可用。省略 `view` 使用当前视图。`box` 顺序为左、上、右、下，按所选视图的宽和高分别归一化到 0–1000。省略 `box` 发送完整视图。

`image_arguments = { palette = "image" }` 是给 `palette` 的 `image` 参数注入 `current` 的简写。仅给可信的服务注入必要字段。

### 旧版工具结果

- `structuredContent` 传递结构化数据，`content` 传递文本和最多一张图像或掩膜。例如 `{"structuredContent":{"text":"OPEN"},"content":[{"type":"text","text":"Printed in white"}]}`。文本与结构化数据合计上限 32 KiB。
- 定位工具可用 `structuredContent.boxes` 返回候选框，例如 `{"structuredContent":{"boxes":[[120,200,510,800]],"coordinates":"xyxy 0..1000 on supplied image"}}`。标明坐标系及所对应的视图。主模型核对后提交整图坐标或最终英文描述。
- 普通图像块为 `{"type":"image","mimeType":"image/png","data":"…"}`。本地函数或普通 HTTP 插件还可返回 `{"type":"mask","mimeType":"image/png","data":"…"}`。`data` 是裸 Base64。掩膜使用不超过 1600 万像素的二值或灰度 PNG，非零像素视为前景。宿主展示黑白预览，并按掩膜像素坐标计算 `mask.bbox_px`、`mask.size` 和 `mask.foreground_pixels`。空掩膜的框为 `null`。
