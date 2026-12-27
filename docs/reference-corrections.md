# Reference corrections for tasks 6, 11, 30, 37, 40 and 42

These corrections supersede six reference workflows from `e8c64e8`. Use the task table, tools and reference outputs from **one commit**. Record the commit and environment with scores. The changes alter task instructions, some parameters used by PEA, five reference images and one boolean check. No historical agent scores were recomputed. The effect on earlier aggregate scores and rankings is unknown.

## Changes and validation

| ID | Problem and correction | Check on the released inputs |
|---|---|---|
| 6 | The former map coloured all points alike. Fit HDBSCAN in sorted XY order, assign IDs by first sorted occurrence and restore input order. Map by CLUSTER_ID and draw noise separately in grey. The task names HDBSCAN to match the tool. Scott bandwidth now pools within-axis variance and the north-up KDE uses cell centres. | 150,191 observations, 188 clusters, 52,620 noise points. The same coordinates in shuffled order under scikit-learn 1.8.0 gave identical point labels to the original order under 1.7.2 on the test host. |
| 11 | Terrain gradients use the raster affine transform. Sample the two grids by their own transforms, exclude masked cells and use the circular mean for aspect. The plotting arguments now contain the recomputed group values. | 13 groups. Black coral mean slope 3.356020° and mean downslope aspect 136.501326°. |
| 30 | Zonal statistics produces prediction_mean. Pass that name to the damage calculator and raise a descriptive error on a missing field. Zero or absent flooded depth in an existing field still gives zero loss. | 2,337 of 9,068 buildings have positive costs. |
| 37 | Import box, retain the parcel and source masks and exclude nonfinite samples. Convert the pixel area from the projected CRS units to square metres. | 121 parcels total 81,533.64 m². The raster uses US survey feet and NoData 255. |
| 40 | Use a local NumPy generator, stable multipart ordering and exact sampling counts. Pass explicit seeds 42 for presence, 43 for background and 42 for the forest. Use a GeoJSON filename for the dissolved GeoJSON. The description now specifies the implemented linear interpolation with nearest fill and balanced random forest. | 5,000 presence points and 10,000 background points. Two complete local runs agree at every pixel, including 46,237 valid predictions. |
| 42 | Recursively unpack MultiPatch geometry collections. Keep the triangle faces and their CRS, transform the endpoints horizontally and check the segment against the faces. Reject empty obstacles. The filename in the task is buildings.shp. Both the JSON reference and its scoring rule expect false. | 56 features, 1,724 triangles. The sightline enters the target building through its wall near height 146.72 m before reaching the roof at 160 m. |

## Interpretation and compatibility

- Task 6 retains the source coordinate units for density and clustering. The order test covers one host. Across platforms compare the noise mask and the partition after matching labels, since cluster numbers have no intrinsic meaning. The map alone does not establish equality of partitions.
- Task 11 interprets raster values as elevations in metres. Aspect is measured clockwise from north. Flat cells and groups with no resultant direction have undefined aspect.
- Task 37 expects projected inputs in the same CRS. The area field is now in square metres. Task 40 changes the method names in the instructions to match the reference implementation. It does not introduce EBK or MaxEnt.
- Task 42 includes the walls of both endpoint buildings. Contact only at an endpoint is ignored. The surface mode tests transverse intersections, assumes a common vertical datum and requires triangular faces. Use `as_triangles=true` and supply `points_crs` to the visibility tool. The legacy point-list mode is an approximation and assumes a shared projected CRS.
- The general scoring code is unchanged. Use fresh output directories and scoring CSVs. Old cached scores may refer to the prior images or answer key.

## Offline verification

Run from the project root with Git LFS inputs present, the project dependencies installed, and the default relative output directory `./output`. Tests use temporary directories. No API credentials, model calls or GitHub access are needed.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python -m unittest discover -s tests -p "replay_references.py" -v
```

The first command includes synthetic fixtures and the real 3D buildings. The second runs all six recorded workflows, including two complete seagrass runs. Set `$env:GABENCH_COMPARE_PIXELS="1"` before the second command to additionally compare all five rendered images pixel for pixel. This stricter comparison depends on renderer version and fonts.

References generated on Windows with Python 3.12, NumPy 2.3.4, scikit-learn 1.7.2, GeoPandas 1.1.1, Rasterio 1.4.3 and Fiona 1.10.1. The extra 1.8.0 check tested clustering only.

## 中文说明

本次同步修正六题的工具、任务描述、参考参数与结果。第 6 题统一为 HDBSCAN 并单独标出噪声。第 11 题按真实分辨率计算坡度，按栅格定位采样并计算圆平均坡向。第 30 题使用分区统计输出的实际字段。第 37 题处理 NoData 和地块外像元，面积统一为平方米。第 40 题固定两组采样和随机森林的种子，题面与已有插值和分类算法保持一致。第 42 题纳入所有建筑的三角面，仅排除视线端点本身，参考值改为不可见。

复现实验时请记录提交版本，避免混用新旧参考文件或评分缓存。本次验证的是参考工具链，未重跑历史模型实验，也未估算原论文分数的实际变化。
