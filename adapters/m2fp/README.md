# Optional M2FP CPU adapter

This separate distribution provides an inference implementation for [ModelScope's CIHP human parsing checkpoint](https://modelscope.cn/models/damo/cv_resnet101_image-multiple-human-parsing). Its `load(folder)` function in `lora_dataset_m2fp.predictor` accepts a checkpoint directory and returns a predictor. Given an RGB Pillow image and a supported category such as `Face`, the predictor returns boxes in half-open pixel coordinates and corresponding scores.

## License scope

This package includes code derived from [M2FP](https://github.com/soeaver/M2FP#license) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which has a noncommercial condition. Apache-2.0 and MIT notices also apply to individual parts. See the [adaptation notice and bundled license texts](src/lora_dataset_m2fp/NOTICE.md). The main pipeline license does not replace these terms. No checkpoint is distributed here.

## Installation

For use with LoRA Dataset Pipeline, install this package only in the isolated segmentation environment. From the repository root, follow the [segmentation setup](../../examples/segmentation.md) to prepare CPU dependencies and verify model files. The installation command for this adapter is

```bash
.venv-seg/bin/python -m pip install ./adapters/m2fp
```

The worker looks for `configuration.json` and `pytorch_model.pt` in `m2fp-r101-cihp/` beneath the configured model directory. A working SAM3 installation is optional.
