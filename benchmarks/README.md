# Public evaluation · 公开效果验证

[Main guide](../README.md) · [中文指南](../README.zh-CN.md) · [Fixed cases](cases.json) · [Default predictions and captions](results/default.json)

**小样本结论**　共 5 张公开来源照片和 3 个派生场景。默认提示词完成 17 组图像与目标查询，生成 14 组图文，其中 10 组与目标参考框匹配。进一步按可见内容核查，这 10 组有 2 组包含明显不可靠的细节。测试暴露了主体混淆、宽幅图定位不完整和苹果图误筛问题。样例用于复现和排查问题，不代表真实图库总体准确率。

## Results

Single runs on Linux, Python 3.12.3, Pillow 13.0.0, GeForce RTX 5060 Ti, local Basalt deployment alias `qwen4-agent`, temperature 0, up to seven turns per session. Model context reported by the server was 524,288 tokens. No optional segmenters or external plugins in these three runs. The alias is deployment-specific. Model weights, quantization details and server state cannot be recovered from the alias. Exact responses and timings may vary.

| Prompts and names | TP / FP / FN | Precision | Recall | Correct negatives | Matched pairs / exported | Detect + caption calls | First run | Cached |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Earlier prompts](results/baseline.json) | 12 / 5 / 2 | 70.6% | 85.7% | 4/6 | 9/13 | 65 + 37 | 108.495 s | 0.179 s |
| [Default prompts](results/default.json) | 12 / 5 / 2 | 70.6% | 85.7% | 4/6 | 10/14 | 44 + 42 | 86.586 s | 0.135 s |
| [Default prompts, Chinese names](results/chinese-names.json) | 11 / 5 / 3 | 68.8% | 78.6% | 5/6 | 9/13 | 44 + 33 | 80.650 s | 0.146 s |

Each run started with a fresh workspace. We immediately reran each scene with the same settings. Every repeat used **zero model requests** and restored all 17 queries from the detection cache. Timings cover the pipeline calls, excluding downloads, fixture creation, scoring and report rendering. The first baseline request took 17.149 s. Server loading and prompt caches were not controlled, so these numbers do not establish a speedup. Service-reported input / output token totals were 141,566 / 6,402, 118,950 / 5,398 and 107,335 / 5,196 respectively. They include repeated context. The JSON records each request's usage and duration.

The earlier prompts were run first. We then clarified subject matching, full-image coordinates and small lettering in the prompts. The final experiment changed only target names to [descriptive Chinese strings](names.zh.json). Descriptions were Chinese throughout. All runs used the same reference boxes. These examples influenced prompt changes and some appeared in earlier development. They are a **development set**, with no held-out generalization claim.

## Scoring and review

- Seven scenes pass whole-image screening. A fully blurred control is rejected before detection. Six of the 17 remaining queries have no matching object. Fourteen reference instances include a deliberately blurred cup. A reference is counted once per query, so the right apple can appear in two queries.
- Reference boxes were marked or derived from the public fixtures before running the model. Coordinates are half-open pixels after EXIF orientation. Match predictions to references within each query, in descending intersection-over-union order, at IoU ≥ 0.50. Each prediction and reference can match once. Unmatched predictions count as FP, missed references as FN. Precision = TP / predictions. Recall = TP / references.
- A matched pair needs a matching box, an exported native-sized PNG and a nonempty TXT. Semantic correctness is assessed separately. A successful API call or a syntactically valid English caption alone does not qualify as a correct example.
- The default run matched the two cat eyes, coffee cup, spoon, mission patch and other instances. It also labeled human eyes as cat eyes and a cat face as a human face. Both cups in the wide composite were truncated to their rims. Of the 12 matched boxes, two clear apple regions were rejected. This repeated scene makes a poor basis for tuning thresholds.
- **Caption spot check.** A single assistant review compared the ten correctly localized default outputs to their public imagery for subject consistency and unsupported details. Eight looked usable on this limited screen. The patch caption invents lettering and the narrow rocket crop caption describes lights outside the crop. The four incorrectly localized outputs also require review. This is a qualitative check, not independent human validation. No LoRA training or downstream generation was evaluated.

## Controlled checks

[Focus data](results/focus.json) covers nine fixed reference regions from the five original photographs. Changing only the pixels inside each region isolates the focus rule from detector error. All nine originals passed. The filter rejected 7/9 regions at Gaussian blur radius 2 and 9/9 at radius 6 in original pixels. Blur strength after analysis resizing depends on source resolution. A digital blur test does not measure optical defocus in real photography.

[Optional backend checks](results/segmentation.json) used the separate CPU worker and verified checkpoint hashes. M2FP returned a face box on the astronaut photograph and SAM3 returned a cup box on the café photograph. These are direct smoke tests, with no claim about their effect on agent accuracy.

## Reproduce

Install the package and set up a model as in the [quick start](../README.md). Use a new directory for every run. Only the five pinned public images are downloaded. The verifier never reads the regular dataset. `--prepare-only` stops before inference. A full run sends the public fixtures to your configured server and can incur service costs.

```bash
export WORK="$(mktemp -d)"
lora-dataset doctor --root "$WORK/preflight" --probe
python benchmarks/verify.py --work "$WORK/default" --assets "$WORK/assets"
python benchmarks/score.py "$WORK/default"
python benchmarks/gallery.py "$WORK/default"
# Open $WORK/default/index.html locally. It embeds the detector previews.
python benchmarks/focus_controls.py --assets "$WORK/assets" > "$WORK/focus.json"
```

Run `verify.py` again with a new `--work` path and either `--baseline` or `--zh`, then score the new path. Both model scripts load the project .env and accept --env-file for a separate configuration. The original JSON files in [results](results/) are not overwritten. The benchmark intentionally excludes segmentation weights during chat runs. After [optional model setup](../examples/segmentation.md), test the two worker backends separately.

```bash
# Configure SEGMENTATION_PYTHON and SEGMENTATION_MODELS_DIR in .env.
python benchmarks/segment_smoke.py --assets "$WORK/assets"
```

## Sources and image rights

The scripts check SHA-256 digests from [cases.json](cases.json). Images are downloaded on demand. These photos retain their original terms.

- [scikit-image v0.24.0 sample data](https://github.com/scikit-image/scikit-image/tree/v0.24.0/skimage/data) and [source annotations](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/_fetchers.py). Coffee by Rachel Michetti and Chelsea by Stefan van der Walt are CC0. The Eileen Collins photograph from NASA and the SpaceX launch photograph are described as public domain by the dataset maintainers.
- [Red Apple by Abhijit Tembhekar](https://commons.wikimedia.org/wiki/File:Red_Apple.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The paired fixture resizes and duplicates the photograph. The coffee composite pairs the original with a radius-6 blurred copy. A radius-10 coffee copy tests whole-image rejection. Report previews resize the photographs and add boxes. Training samples are cropped.
