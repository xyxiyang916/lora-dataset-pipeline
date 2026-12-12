# Optional local segmentation / 可选本地分割

SAM3 proposes boxes for English object concepts. M2FP provides human parsing categories such as `Human` and `Face`. The detection agent can also inspect image regions without either backend. The worker checks each installation independently. Missing files, dependencies or an absent M2FP adapter leave the remaining tools available.

两个分割模型均为可选项。缺少权重、依赖或独立的 M2FP 适配包时，检测 Agent 仍可放大图片并定位。建议仅安装需要的组件。配置与校验所需文件见[模型清单](../src/lora_dataset_pipeline/segmentation/models.lock.json)。

## Prepare a CPU worker / 安装独立 CPU 环境

Run the installation commands from the repository root on Linux with Python 3.11 or 3.12. Install only the backends you intend to use.

请在仓库根目录运行以下命令，创建独立推理环境。两个后端都可以按需选装。

```bash
python3 -m venv .venv-seg
.venv-seg/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
.venv-seg/bin/python -m pip install '.[segmentation]'
```

Edit the private [deployment file](../README.md#deployment-settings) used by the main CLI. The sample assumes that `.env` is in the repository root, beside `.venv-seg/`. The default model directory is `models/segmentation/` under the dataset root. For a custom location, set `SEGMENTATION_MODELS_DIR`. Relative paths written in `.env` resolve from its directory.

在主程序的私有 `.env` 中按需添加以下条目。下例假设该文件与 `.venv-seg/` 同在项目根目录。权重默认放在数据目录的 `models/segmentation/`，也可用 `SEGMENTATION_MODELS_DIR` 指定。文件内的相对路径按 `.env` 所在目录解析。

```dotenv
LORA_ROOT=~/lora-data
SEGMENTATION_PYTHON=.venv-seg/bin/python
# SEGMENTATION_MODELS_DIR=~/lora-data/models/segmentation
```

The download commands below run in your shell. Set a local shell variable to the same model directory for these commands. The CLI reads its own `.env` directly.

下面的下载命令在终端中运行，请将临时变量 `weights` 指向与上面一致的权重目录。主程序自行读取 `.env`，无需在终端加载密钥。

```bash
weights="$HOME/lora-data/models/segmentation"
mkdir -p "$weights"
```

## SAM3

Review the [SAM3 access conditions](https://huggingface.co/facebook/sam3) and obtain access before downloading. The manifest records the publisher revision for Hugging Face and the mirror revision for ModelScope. Both download paths are checked against the same local SHA-256 values.

先在 [SAM3 发布页](https://huggingface.co/facebook/sam3) 查看条款并取得访问权限。以下命令使用清单中的 `publisher_revision` 获取模型。

```bash
.venv-seg/bin/hf auth login
.venv-seg/bin/hf download facebook/sam3 --revision 3c879f39826c281e95690f02c7821c4de09afae7 \
  --local-dir "$weights/sam3" \
  model.safetensors config.json processor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt LICENSE
.venv-seg/bin/python -m lora_dataset_pipeline.segmentation.weights "$weights" sam3
```

## M2FP R101 CIHP

The [separate adapter](../adapters/m2fp/README.md) contains source under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), including a noncommercial condition. Review the [third-party notices](../THIRD_PARTY_NOTICES.md) and [model release](https://modelscope.cn/models/damo/cv_resnet101_image-multiple-human-parsing). If you use M2FP, install the adapter in your worker environment, including when upgrading from the older bundled implementation.

M2FP 已拆为独立包，部分源码含 CC BY-NC 4.0 非商业使用条件。请先阅读[第三方组件说明](../THIRD_PARTY_NOTICES.md)与模型发布页。使用此模型时需要在分割环境单独安装适配包。旧版用户可保留已验证的本地权重。

```bash
.venv-seg/bin/python -m pip install ./adapters/m2fp
mkdir -p "$weights/m2fp-r101-cihp"
m2fp_url=https://www.modelscope.cn/models/damo/cv_resnet101_image-multiple-human-parsing/resolve/d1453bc54fead53d7c859fb93d306566a7ae0148
for file in configuration.json pytorch_model.pt; do
  curl --fail --location --retry 3 --output "$weights/m2fp-r101-cihp/$file" "$m2fp_url/$file" || exit 1
done
.venv-seg/bin/python -m lora_dataset_pipeline.segmentation.weights "$weights" m2fp-r101-cihp
```

## Verification and runtime / 校验和运行

The verification commands above check file sizes and SHA-256. Normal runs check sizes and imports only. The worker loads each requested model offline on its first call. The detection JSON records the tools and returned candidates in `trace`.

以上校验命令检查大小与 SHA-256。日常运行只检查文件大小和依赖，首次调用某模型时离线加载。检测 JSON 的 `trace` 记录工具与候选框。

`lora-dataset init` installs the package at `plugins/segmentation/` under the dataset root. New workspaces select it in `agent/detect/plugins.toml`. Remove `"segmentation"` from the list to disable both backends. Keep any other selected plugins. Use `enabled = []` for an empty package list.

运行 `lora-dataset init` 后，可在数据目录的 `plugins/segmentation/` 查看插件。新建检测节点的 `agent/detect/plugins.toml` 默认如下。移除列表中的 `"segmentation"` 即可停用两个后端。若没有其他插件，保留 `enabled = []`。

```toml
[plugins]
enabled = ["segmentation"]
```

Run `lora-dataset plugin-env` for optional deployment settings. See the [plugin guide](plugins.md) for legacy workspaces and MCP setup.

使用 `lora-dataset plugin-env` 查看可选的部署配置。[插件指南](plugins.md)介绍了旧版工作区迁移和 MCP 服务接入。
