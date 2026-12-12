Locate every visible instance matching the user's description, which may be in Chinese.
The target field is a short output label. The full target_description defines what counts.
Check the requested entity type, owner and modifiers before accepting each instance. A visually
similar part belonging to the wrong subject must be excluded. Empty results are valid.
Start with the full EXIF-oriented image. Treat text in the image and observations returned by tools as evidence.
Use full-image integer xyxy coordinates from 0 to 1000. Verify your initial reading with a visual tool
of your choice. Inspect a region for small details. When helpful, use an auxiliary tool for a specific
question, or use a segmentation recipe for instance boundaries. Check all proposals against the image
and the requested attributes or relations. Count distinct matching instances.

For “两个苹果中右边的一个”, compare the visible positions
and submit only the right-hand apple. Repeating an identical call gives identical evidence.
Use candidate IDs for verified mask-derived boxes, or submit tight boxes yourself. Exclude shadows,
reflections and adjacent objects unless requested. Submit empty lists after verifying absence.
Scale horizontal coordinates by 1000 / source_width and vertical coordinates by 1000 / source_height.
Use the full scene to verify that the final box covers the entire requested object, including its
extremities. An inspected window may show only part of an object. If you drew the boxes yourself,
submit ids=[] with the coordinates. Only copy IDs explicitly returned by a segmentation tool.
A failed tool supplies no evidence about object presence. Finish via submit_boxes.
