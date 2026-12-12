# 描述定位的公开样例

以下样例在独立临时数据目录中执行，图片先通过项目默认的质量筛选，再调用本机 Basalt 的 `qwen4-agent`。位置均为 EXIF 校正后原图的半开像素坐标。样例用于检查执行路径、数量和空间关系，不能据此推断整个图库的准确率。

| 公开素材和构造 | 定位描述 | 实测结果 |
| --- | --- | --- |
| Wikimedia 红苹果，缩放到 384×348 | 苹果 | 1 个框，`[42,41,335,326]` |
| 将上述图水平复制并排，768×348 | 苹果 | 2 个框，分别覆盖左右两个苹果 |
| 同一张双苹果图 | 只定位右边那一个苹果 | 1 个框，`[426,42,720,326]` |
| scikit-image 的 coffee 照片 | 苹果 | 0 个框，结果为 `absent` |
| Matplotlib 的 Grace Hopper 公开肖像 | 人脸，用 M2FP 的 Face 候选框复核 | 1 个框，`[152,129,377,335]` |

素材来源：[Red Apple / Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Red_Apple.jpg)、[scikit-image coffee](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/coffee.png)、[Matplotlib grace_hopper.jpg](https://github.com/matplotlib/matplotlib/blob/v3.10.1/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg)。

苹果和人脸实验中，模型分别编写并实际调用了以下工具脚本。两者随项目打包，并在新数据目录初始化或首次定位时复制到 agent 工作区的 scripts 文件夹。模型可以在后续图片中按名称调用或另建组合。

| 函数名 | 脚本操作 |
| --- | --- |
| `recipe_object_overlay(concept)` | `sam3(concept)` → `overlay()`，在全图上绘制候选框编号，供模型核对 |
| `recipe_face_m2fp(concept)` | `m2fp(concept)` → `zoom_best()`，放大最高分实例，同时返回原图位置 |

多轮图像放大和工具调用参考 [Qwen-Agent 官方说明](https://qwenlm.github.io/Qwen-Agent/en/guide/get_started/features/) 和 [Qwen 的图像放大工具示例](https://github.com/QwenLM/Qwen-Agent/blob/main/qwen_agent/tools/image_zoom_in_qwen3vl.py)。开放词汇实例分割参考 [SAM 3 的文字提示示例](https://github.com/facebookresearch/sam3)，当前版本通过项目内的分割适配器加载本地权重。
