# 距离变换 + Marker Watershed 原型验证

对应 `~/Astro-Reconstruction` "胶质细胞分割路线图" artifact §2/§3.1 提出的 **P0（零训练成本）** instance segmentation 候选方法。目标：在投入任何学习型方法（affinity+agglomeration、Cellpose-SAM、CellStitch...）之前，先验证最便宜的经典方法能不能用。

**环境**：`conda run -n astro`。

**关键 turn**：本项目 `masks_multilabel/` 目录（`dataset_1_mutant`、`dataset_2_ctrl` 才有，`dataset_3_ctrl`/`dataset_4_mutant` 没有）保存的是 PyReconstruct 人工标注的**真实多实例 ground truth**——label 1 = 目标星形胶质细胞，label 2+ = 每一个单独命名的、挨着它的树突（见 `20260716_pipeline/preprocessing/jser2mask.py` 的 label 分配逻辑：按 contour 名字字母序分配，每个 label 是一个独立的真实 3D 物体，不是语义类别）。这让本次验证比合成数据自检严格得多：可以直接问"watershed 能不能从二值 mask 里正确地把这些真实的、彼此独立的物体分开"。

## 代码结构

```
watershed_seg.py             # 核心算法：距离变换 + peak_local_max 找 marker + skimage.segmentation.watershed
downsample_multilabel.py     # 把全分辨率 masks_multilabel/ 用最近邻（cv2.INTER_NEAREST，保标签不失真）降到 ds10
validate_watershed.py        # 主验证脚本，见下
```

`watershed_split(binary_mask, min_distance)` 直接跑 `python watershed_seg.py` 有一个合成数据自检（两个重叠圆盘应该被分成 2 个、一个孤立圆盘应该保持 1 个），已跑通。

## 验证方法

对 `dataset_1_mutant`（110 层，全分辨率 12000×12000）、`dataset_2_ctrl`（88 层，全分辨率 6000×6000）：

1. 每层的 ground truth 前景（`masks_multilabel > 0`）当作待分割的二值 mask（正好对应"现有 pipeline 的 `masks/` 目录不区分物体"这个真实场景）
2. 用 `watershed_split` 尝试把这个二值 mask 重新分开
3. **关键设计**：同时算一个"什么都不做"的基线——纯 `scipy.ndimage.label` 连通域分析（不用 watershed），因为 ground truth 是按**真实 3D 物体身份**标注的，同一个分支状物体在某层可能天然呈现成好几块互不相连的 2D 碎片——任何纯 2D 方法（包括最简单的连通域分析）都会天然把这些碎片标成不同 instance，这跟"watershed 能不能正确分开粘连物体"是两回事。不设这个基线，很容易把"标注惯例造成的天然错配"误判成"watershed 的贡献"
4. 打分：**Adjusted Rand Index**（`sklearn.metrics.adjusted_rand_score`，只在前景像素上算，1.0=完美，0=不比随机好）
5. `min_distance`（watershed 的唯一超参数，越大越保守）在 `(5,10,20,40,60,90,130,180)` 上扫了一遍，取全 z-stack 平均 ARI 最高的值——两个数据集都在 130 达到峰值（180 时开始下降，确认扫描范围覆盖了峰值，不是还在爬升）

数据集里多实例切片很常见（不是边缘案例）：`dataset_1_mutant` 平均每层 3.24 个真实物体（只有 1 层是单物体），`dataset_2_ctrl` 平均 1.59 个（88 层里 52 层有 ≥2 个物体）——现有 pipeline"整段体积只有一个目标细胞"的假设在这两个数据集上就不成立。

## 结果

| 数据集 | chosen min_distance | mean ARI（watershed） | mean ARI（纯连通域基线） | mean n_gt | mean n_pred（watershed） | mean n_cc（基线） |
|---|---|---|---|---|---|---|
| dataset_1_mutant | 130 | 0.508 | **0.536** | 3.24 | 4.35 | 26.5 |
| dataset_2_ctrl | 130 | 0.405 | **0.418** | 1.59 | 1.19 | 8.05 |

**核心发现：两个数据集上，watershed 都没有比"什么都不做、只做连通域分析"更好——甚至还略差一点。** 尽管纯连通域基线严重过度碎片化（dataset_1 平均 26.5 个碎片，是真实物体数 3.24 的 8 倍），它的 ARI 依然和 watershed 打平或反超。

### 定性检查（`dataset_1_mutant/*.png`，raw / GT / 连通域基线 / watershed 四联图）

挑了 watershed 相对基线"帮最多"和"帮倒忙最多"的切片各 3 张。`hurts_z073_ws0.40_cc0.88.png` 是最清楚的反例：ground truth 里一条细长的树突和一团分支状的星形胶质细胞分别是 2 个独立真实物体，连通域基线正确地把它们各自保持为 1 块（跟真值一致），**watershed 反而把这两个本该完整的单一物体各自硬切成了 2 块**——细长树突在末端被切掉一小截（变成"黄+墨绿"两色），分支状结构从中间被切成"红+蓝"两色。这正是 artifact §3.1 原文警告的"对分支状、不规则形状的星形胶质细胞突起效果会打折扣"，但比预期更严重：不是"效果打折扣"，是"主动制造了错误的切割"。

`helps_z097_*.png` 那组"watershed 更好"的例子，细看也不是因为它正确合并了碎片——是纯连通域基线把大量真实碎片过度拆分导致分数被拉得很低，watershed 恰好把其中一些小碎片当噪声丢掉/合并了，属于误打误撞，不是真的学会了物体边界。

## 结论与建议

**不建议把当前实现的距离变换 + marker watershed 接入 pipeline。** 证据：
1. 在两个有真实多实例标注的数据集上，ARI 都没有比"纯连通域分析、零智能"更好
2. 定性检查显示它的失败模式不是"保守、少分几个"，而是**在真实的单一分支状物体内部制造错误切割**——这种失败对下游（比如把一条完整树突错误拆成两段）比"没分开粘连物体"更危险，因为它看起来像是做了有意义的工作，实际是引入新错误
3 与该方法在 artifact §3.1 里的定位吻合："适用场景：细胞体（soma）近似凸形/球形...对分支状、不规则形状的星形胶质细胞突起效果会打折扣"——本项目的数据几乎全是分支状树突/星形胶质细胞突起，正好是这个方法的最差场景

**下一步该往哪走**：既然 P0 档（零训练）验证结果是负面的，且这批数据的核心结构本来就是分支状而非凸形，值得直接跳过"更精细调 watershed 参数"这条路，去验证 artifact §3 里对分支/不规则形状更友好的方法——按之前讨论的复杂度排序，下一个合理候选是 §3.3 的 **Cellpose-SAM**（flow-field 解码天然适配非凸/分支形状，有预训练权重，工程量在学习型方法里最小）或 §3.6 的 **CellStitch**（与本项目跨切片场景最贴近，但要装依赖、还要处理之前发现的各向异性正交切面质量问题）。

## 已知局限

- 验证目前只在 ds10 降采样体数据上做的批量扫描（沿用 z-interpolation 实验里"先 ds10 定方向、再挑关键 case 验证全分辨率"的方法论，但这次还没做全分辨率交叉验证——z-interpolation 那次的教训是降采样有时会翻转结论，这里的结论"watershed 不如什么都不做"较为极端，值得挑几个切片在全分辨率下复核一遍再彻底盖棺）。
- `dataset_3_ctrl`/`dataset_4_mutant` 没有 `masks_multilabel/`，无法用同样方法验证，只能假设这两个数据集的情况和 `dataset_1`/`dataset_2` 类似（数据性质相近，都是围绕单个星形胶质细胞裁剪的 EM 体数据）。
- ARI 是像素级、排列不变的整体指标，没有做"实例级别"的匹配统计（比如"多少个真实物体被正确识别、多少个被错误合并、多少个被错误拆分"这种更细粒度的 precision/recall 式分解）——如果要更严谨地量化"过度分割 vs 欠分割"这两种失败各自的比例，需要额外实现基于 IoU 阈值匹配的实例级评估。
