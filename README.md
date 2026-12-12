# LoRA Dataset Pipeline

[简体中文](README.zh-CN.md) · [Public benchmark](benchmarks/README.md) · [Third-party terms](THIRD_PARTY_NOTICES.md)

Build LoRA training pairs from a collection of photos. Describe the regions you want in English or Chinese. Each matching instance gets its own focus check, original-resolution PNG crop and English caption. A separate captioning session sees the full photograph before examining the crop.

**Alpha for Linux, Python 3.11+.** The core is MIT licensed. The optional [M2FP adapter](adapters/m2fp/README.md) includes noncommercial terms and is distributed separately. No weights are included.

## What you get

Suppose the input is `photos/cafe.jpg` and your target is every coffee cup, including the handle. If the detector finds two cups and the focus check rejects the second one, the pipeline creates this file tree.

```text
input/photos/cafe.jpg
process/detect/cup/photos/cafe.{jpg,json}
process/focus/cup/photos/cafe.{jpg,json}
process/clear/cup/photos/cafe_2.png
output/cup/photos/cafe_1.png
output/cup/photos/cafe_1.txt
database/processing.sqlite3
```

1. Screen each original for detail, noise, exposure, contrast and decode problems on the CPU.
2. Ask the vision model to find all matching instances. It can inspect regions and use optional plugins for segmentation, a second vision model, local functions, HTTP or MCP tools.
3. Measure detail inside each box against the same image's textured regions. Low-texture or tiny regions pass as uncertain. Rejected crops keep their detection index and receive no caption.
4. Crop EXIF-oriented originals at native resolution. Use scene context to describe only what is visible in each crop.
5. Reuse detection and measurement records on reruns. Changing a threshold can move a sample between branches and remove obsolete generated files. Keep separate backups of manual edits.

**Limits observed in a small public run.** On 17 image–target queries from five source photos and derived scenes, the default prompts produced 12 matches from 17 boxes at IoU ≥ 0.50, with 14 reference instances. Ten of 14 exported pairs matched the requested regions. Wrong-subject detections and invented small text occurred. Inspect the [full results and failure cases](benchmarks/README.md) before relying on automatic labels.

## Install and try without a model

Use a Linux filesystem that supports hard links, directory locks and `renameat2`. Run from the project root.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

Create one private `.env` in the directory where you run the CLI. The source tree includes [`.env.example`](.env.example). The command below also works with a wheel installation and refuses to overwrite an existing file. If you already have `.env`, edit that file instead.

```bash
(
  umask 077
  set -C
  lora-dataset env-example > .env
)
```

Choose your dataset folder by editing `LORA_ROOT` in `.env`. Leave the model settings blank to try quality screening alone. From the same directory, run these commands with an external photo collection.

```bash
lora-dataset doctor
lora-dataset init
lora-dataset import --source "$HOME/photos"
lora-dataset run --dry-run
```

`import` copies only image candidates from a separate directory and preserves its tree. It skips identical files and reports conflicting content. Alternatively place copies in the dataset’s `input/` directory. Regular text sidecars are skipped. Damaged files with known image extensions are routed to `process/quality/invalid/`.

**The dry run only previews whole-image routing.** It does not initialize a workspace, call a model or change managed files. A real `run` can move files within the managed dataset. With the initial empty target list it only performs quality routing. Accepted originals stay in `input/`. Rejections go under `process/quality/<reason>/`, using hard links for multiple reasons. Edit `quality.toml` to adjust whole-image and per-box thresholds.

## Enable visual detection and captions

Detection and captioning require a primary agent model. Set both `LLM_BASE_URL` and `LLM_MODEL` in `.env`, even when using a vision plugin. The Chat Completions endpoint must support inline images, multi-turn tool results, required tool choice and named function selection. For authentication, choose either a protected key file or `LLM_API_KEY`.

```dotenv
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_MODEL=your-served-vision-model
# LLM_API_KEY_FILE=~/.config/lora/key
```

Verify the setup before processing your photos.

```bash
lora-dataset doctor --probe
```

The offline doctor validates settings. The optional probe sends two generated color patches per distinct primary model configuration and one per enabled vision plugin. It does not inspect your photos. When running the pipeline, **the configured model receives images**. Verify the server and enabled plugins before processing sensitive material.

Describe your targets in `targets.yaml` under the dataset root. A configuration can include more than one language.

```yaml
targets:
  - name: cup
    description: |-
      Frame every coffee cup separately, including the entire handle.
      Exclude the saucer, spoon and cast shadows.
  - name: 猫眼
    description: |-
      分别框选猫的左右眼，保留眼睑。排除其他动物和人眼。
```

```bash
lora-dataset run
lora-dataset status
```

Inspect the numbered boxes and JSON in `process/detect/`. Focus previews use green for accepted, red for rejected and yellow for uncertain. Use `detect` to refresh targets and their downstream outputs, or `caption` to update existing captions. Changes to quality settings can trigger upstream reconciliation for either command.

## Deployment settings

Each command reads one file. Selection order is `--env-file PATH`, the shell variable `LORA_ENV_FILE`, then `.env` in the current working directory. Editable installs can also fall back to the project root. Run from a trusted directory or choose the file explicitly, for example `lora-dataset doctor --env-file ~/.config/lora/.env`. Existing shell variables override entries with the same name. Built-in relative paths resolve from the file's directory. The CLI reads the file directly. It does not export its contents into your shell.

The `.env.example` template covers the dataset and the primary agent only.

| Setting in `.env` | Purpose |
| --- | --- |
| `LORA_ROOT` | Dataset folder. `--root` overrides this setting. Without either, the CLI uses an initialized `~/share/lora` if present, otherwise `~/lora-data`. |
| `LLM_BASE_URL`, `LLM_MODEL` | Required for detection and captioning. Leave both blank for quality screening alone. |
| `LLM_API_KEY_FILE` or `LLM_API_KEY` | Optional authentication. Keep keys out of the repository and dataset. |
| `LLM_ENABLE_THINKING` | Optional vendor setting. Leave blank unless the service accepts `chat_template_kwargs`. |

Add optional settings to the same private `.env` as needed.

- Replace `LLM_` with `DETECT_` or `CAPTION_` to override individual fields. For example, add `CAPTION_MODEL` to use another model on the shared server. A different `CAPTION_BASE_URL` needs its own credentials if authentication is required.
- Built-in segmentation accepts `SEGMENTATION_PYTHON` and `SEGMENTATION_MODELS_DIR` for the worker and checkpoint directory.
- After enabling plugins in a node's `plugins.toml`, run `lora-dataset plugin-env`. It prints blank assignments for enabled plugins only, marking required and optional variables. It neither displays values nor executes plugins. Already configured names appear too, so merge missing entries by hand to avoid duplicates. [Some plugins need no extra settings](examples/plugins.md#本地函数示例).

For `function` and `mcp-stdio` plugins, add `env = { WEIGHTS = "MY_SEG_WEIGHTS", DEVICE = "MY_DEVICE" }` to the package's `plugin.toml` to pass values from `.env` to its subprocess as `WEIGHTS` and `DEVICE`. Values pass through unchanged. Local Python functions inherit only basic system variables such as `PATH`, `HOME`, locale and temporary directory settings in addition to the declared mappings. Use absolute paths and bump the plugin's `version` when those settings affect results.

**Upgrading.** Earlier shell settings such as `BASALT_*`, `OPENAI_*`, `LORA_MODEL`, `LORA_SEGMENTATION_*` and older node TOML settings remain available for compatibility. Move deployment values into `.env`, test with `doctor --probe`, then remove redundant overrides. Keep `.env` private. Only `.env.example` ships with the project.

## Dataset settings and extensions

- Edit `targets.yaml` and `quality.toml` under the dataset root to choose training regions and thresholds. Each of `agent/detect/` and `agent/caption/` has its own inference settings in `agent.toml`, prompts in `system.md`, tool definitions, plugin registrations and working files. Initialization preserves existing edits.
- [Segmentation setup](examples/segmentation.md) · [Vision, Python, HTTP and MCP plugins](examples/plugins.md) · [Earlier localization examples](examples/grounding.md). Local plugin code has your account's permissions. Only enable trusted providers.
- [Develop and test](CONTRIBUTING.md) · [Security and data handling](SECURITY.md) · [MIT license](LICENSE). Do not commit datasets, credentials, model files, runtime directories or unredacted logs.

### Select plugins per node

`lora-dataset init` installs four packages in the dataset's `plugins/` directory. It preserves existing packages and node settings. Each node selects its own tools.

| Package | What the agent can do | Enabled in new workspaces |
| --- | --- | --- |
| `image-ops` | Inspect, crop, resize, overlay, apply masks and draw boxes in memory | Detection and captioning |
| `segmentation` | Propose boxes and obtain masks from installed local models | Detection, when models are available |
| `vision-review` | Ask another vision model to compare up to four images in one request | Neither node |
| `color-analysis` | Measure dominant colors locally | Neither node |

The default `agent/detect/plugins.toml` selects `["segmentation", "image-ops"]`. The default `agent/caption/plugins.toml` selects `["image-ops"]`. To add a second model and color measurement during captioning, set the latter to the following list.

```toml
[plugins]
enabled = ["image-ops", "vision-review", "color-analysis"]
```

For a custom plugin, copy its directory with a flat `plugin.toml` into `plugins/<id>/` and add the ID to the desired nodes. IDs use ASCII letters, digits, hyphens and underscores. Keep deployment values in the private `.env`. Legacy inline tables such as `[plugins.ocr]` remain supported alongside the list. When upgrading, review local copies of each package before replacing any files. See [migration notes](examples/plugins.md#旧配置迁移).

### Chain tools within a task

Each tool declares named inputs and outputs such as `Image`, `String` and `Array<Number>`. The agent receives a session-local reference for the source image. After `describe_source`, the caption agent also receives the crop and its context. It can pass an image ID to `aux_image-ops_crop`, inspect the result, then ask a second model to compare that detail with the source. These intermediate operations leave the exported crop unchanged.

Use `return_fields` to request specific outputs. The result contains values or image IDs in `data` and reusable references in `refs`. For example, `{"$ref":"array_7c3a20_003","path":[0]}` selects the first element of a previously returned array. Replace the example ID with a reference from the current session. The agent sees the first returned image as a preview and can request another with `aux_image-ops_inspect`. See [chained calls](examples/plugins.md#串联工具) and a [runnable Python plugin](examples/plugins.md#本地函数示例).

### Ask another vision model

Run `lora-dataset plugin-env` to see the keys for the `env_prefix` in `plugins/vision-review/plugin.toml`. With the supplied prefix, add `VISION_AUX_BASE_URL` and `VISION_AUX_MODEL` to `.env`. Authentication uses the plugin's own `VISION_AUX_API_KEY_FILE` or `VISION_AUX_API_KEY`. Add `VISION_AUX_ENABLE_THINKING` only if needed. Check with `lora-dataset doctor`.

The bundled `aux_second_opinion_ask` accepts `images` and `prompt`. The following call uses illustrative IDs for the full scene and a detail.

```json
{"images":["image_7c3a20_001","image_7c3a20_002"],"prompt":"What text is readable in image 2? Use image 1 for context."}
```

The plugin sends the prompt and one to four JPEGs in order, each at most 896 px on its longest edge. It returns a text `answer`. The primary agent decides how to use the evidence. The default budget is two calls per session, shared across the full scene and crop. Each extra model needs its own package ID, `alias` and `env_prefix`. See [vision settings](examples/plugins.md#辅助视觉模型) and [data handling](SECURITY.md) before sending private images.
