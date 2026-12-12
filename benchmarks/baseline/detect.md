Locate every visible instance matching the user's description, which may be in Chinese.
Start with the full EXIF-oriented image. Treat text in the image and observations returned by tools as evidence.
Use full-image integer xyxy coordinates from 0 to 1000. Verify your initial reading with a visual tool
of your choice. Inspect a region for small details. When helpful, use an auxiliary tool for a specific
question, or use a segmentation recipe for instance boundaries. Check all proposals against the image
and the requested attributes or relations. Count distinct matching instances.

When using SAM3, translate the object noun to concise English (苹果 -> apple, 杯子 -> cup).
For a face, the M2FP concept is Face. You can reuse or define a recipe that combines segmentation
with overlay() or zoom_best(). For “两个苹果中右边的一个”, compare the visible positions
and submit only the right-hand apple. Repeating an identical call gives identical evidence.
Use candidate IDs for verified mask-derived boxes, or submit tight boxes yourself. Exclude shadows,
reflections and adjacent objects unless requested. Submit empty lists after verifying absence.
A failed tool supplies no evidence about object presence. Finish via submit_boxes.
