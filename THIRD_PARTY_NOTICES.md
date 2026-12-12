# Third-party components

The core Python distribution and the optional adapter have separate source trees. A clone of this repository includes both trees. Installing the pipeline from the root, including the `segmentation` extra, leaves the optional adapter uninstalled. Neither package includes model weights.

## Optional M2FP source

[`adapters/m2fp/`](adapters/m2fp/README.md) contains inference code derived from [ModelScope](https://github.com/modelscope/modelscope/tree/d5e038e15ac9166ba23091c07265b165b8b5543e/modelscope/models/cv/image_human_parsing), [M2FP](https://github.com/soeaver/M2FP#license), and Mask2Former. The [ModelScope network header](https://github.com/modelscope/modelscope/blob/d5e038e15ac9166ba23091c07265b165b8b5543e/modelscope/models/cv/image_human_parsing/m2fp_net.py) identifies M2FP-derived code under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which includes a noncommercial condition.

The repository's core license does not supersede the individual terms of this adapter. Its [adaptation notice](adapters/m2fp/src/lora_dataset_m2fp/NOTICE.md) accompanies the [Apache-2.0](adapters/m2fp/src/lora_dataset_m2fp/LICENSE), [CC BY-NC 4.0](adapters/m2fp/src/lora_dataset_m2fp/LICENSE-M2FP), and [MIT](adapters/m2fp/src/lora_dataset_m2fp/LICENSE-Mask2Former) texts. These four files are included in the adapter wheel and source distribution.

## Runtime dependencies and external files

The [core package manifest](pyproject.toml) and [adapter manifest](adapters/m2fp/pyproject.toml) list their Python dependencies. Each dependency retains its own license. The pipeline can use image models hosted by the operator. Review each provider's applicable terms and data policies.

The [segmentation manifest](src/lora_dataset_pipeline/segmentation/models.lock.json) identifies checkpoint revisions and file digests. See the [SAM3 publisher page](https://huggingface.co/facebook/sam3) for access conditions and the [ModelScope CIHP release](https://modelscope.cn/models/damo/cv_resnet101_image-multiple-human-parsing) for the parsing checkpoint. The [installation guide](examples/segmentation.md) documents the exact local files and verification steps.

## Public validation data

The [benchmark attribution list](benchmarks/README.md#sources-and-image-rights) names each source and transformation. Downloaded photographs and any derived previews are outside the core MIT grant. The main distributions exclude the input images, generated crops and HTML galleries.
