# Z 方向插值实验记录

对应 `~/Astro-Reconstruction` "胶质细胞分割路线图" artifact §6（补充调研：Z 方向插值能否缓解各向异性）提出的验证实验。目标：在真正投入 CARE/自监督各向异性恢复网络之前，用最低成本先回答"z 方向插值这条路线到底值不值得做"。

**环境**：`conda run -n astro`（已确认 cv2 4.12.0 / scipy 1.16.3 / skimage 0.25.2 / tifffile 2026.3.3 都在这个环境里）。

**数据**：`/media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets/{dataset_1_mutant,dataset_2_ctrl,dataset_3_ctrl,dataset_4_mutant}`，每个数据集下 `images/`+`masks/`（全分辨率单张 tif）和 `images_stack_ds10.tif`+`masks_stack_ds10.tif`（10x 降采样整段体数据，z 层数与 images/masks 目录一致）。

**输出**：所有真实数据跑出来的结果写在 `/media/joeylr/Joeylr/z_interpolation_experiments/`（外接 HDD，剩余空间充裕），不写回 nvme 系统盘（当时只剩 26G）。仓库里这个目录只放代码和一份合成数据自检（`outputs/self_test/`）。

## 代码结构

```
z_interp/                        # 两条插值路线的核心实现，其余脚本只调用这里的函数，不重复实现
├── mask_interp.py                #   mask 域：shape-based interpolation（Raya & Udupa 1990，signed distance field 线性插值）
├── image_interp.py               #   图像域：Farneback 光流插值（双向 warp + blend）
├── metrics.py                    #   Dice / IoU，被下面所有脚本共用
└── viz.py                        #   save_panel()，四/五宫格对比图，被下面所有脚本共用

compare_interpolation.py          # 单个 index 的 leave-one-out CLI 工具，支持真实数据目录（任意分辨率）或 --self_test（合成数据健全性检查）
zstack_gap_analysis.py            # 扫描整段 z-stack，量化"相邻真实切片差多少"（不涉及任何插值，只读 ds10）
leaveoneout_stack_validation.py   # 基于 gap analysis 结果自动挑"典型"+"最差"位置，批量跑 leave-one-out
                                   #   --resolution ds10（默认，整段 stack 读进内存，秒级）
                                   #   --resolution full（只读每个 case 需要的 3 张全分辨率切片，1-2.5 分钟/case，自动 nice + 限流）
summarize_results.py              # 汇总 gap analysis + ds10 leave-one-out 的 JSON，出 3 张对比图 + 1 份 markdown 表格
summarize_fullres.py              # 同上，但汇总全分辨率 leave-one-out 的 8 组结果（4_fullres_*.png / 5_fullres_*.png / FULLRES_SUMMARY_TABLE.md）
```

设计上刻意让 `mask_interp.py` / `image_interp.py` 只做插值本身，`metrics.py` / `viz.py` 只做打分/画图，三个上层脚本（gap analysis / leave-one-out / self-test）都复用这四个模块，不各自重新实现 Dice/IoU/画图逻辑——之前有一版重复实现过，已经重构掉。

**共享这台机器时的资源安全**：这台机器可能同时有 GPU 训练任务在跑（CPU dataloader worker + GPU 都要用）。`leaveoneout_stack_validation.py` 在 `--resolution full` 模式下会自动 `os.nice(15)`（可用 `--nice` 调）并在 numpy/cv2 导入前把 `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS`/`NUMEXPR_NUM_THREADS` 设成 2；`z_interp/image_interp.py` 模块级 `cv2.setNumThreads(2)` 对 ds10/full 两种模式都生效。手动单独跑 `compare_interpolation.py` 全分辨率 case 时建议自己加 `nice -n 15` 前缀（这个脚本目前没有内置限流，只有 `leaveoneout_stack_validation.py` 加了）。

## 怎么跑

```bash
# 1. 健全性检查（合成数据，几秒钟，不需要真实数据）
conda run -n astro python compare_interpolation.py --self_test --out_dir outputs/self_test

# 2. 量化"真实相邻切片差多少"（用 ds10 降采样体数据，四个数据集几十秒内跑完）
conda run -n astro python zstack_gap_analysis.py \
    --dataset_root /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets \
    --datasets dataset_1_mutant dataset_2_ctrl dataset_3_ctrl dataset_4_mutant \
    --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis

# 3. leave-one-out 验证：每个数据集自动挑"典型位置"+"最差位置"各测一次
conda run -n astro python leaveoneout_stack_validation.py \
    --dataset_root /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets \
    --gap_analysis_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis \
    --datasets dataset_1_mutant dataset_2_ctrl dataset_3_ctrl dataset_4_mutant \
    --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_leaveoneout

# 4. 汇总图表
conda run -n astro python summarize_results.py \
    --gap_analysis_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis \
    --leaveoneout_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_leaveoneout \
    --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_summary
```

单个 index 想临时试一下（比如换一个具体位置定性看图），可以直接用第一步同一个 CLI 工具，指向真实数据目录（全分辨率或降采样都行，脚本不关心分辨率）：

```bash
nice -n 15 conda run -n astro python compare_interpolation.py \
    --mask_dir /media/joeylr/Elements/.../dataset_4_mutant/masks \
    --raw_dir  /media/joeylr/Elements/.../dataset_4_mutant/images \
    --index 42 --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/adhoc_idx42
```

第 3 步想跑全分辨率版本（同样的自动选点逻辑，只是每个 case 从 `<dataset>/images/`+`<dataset>/masks/` 现读 3 张全分辨率切片，不整段读进内存）：

```bash
conda run -n astro python leaveoneout_stack_validation.py \
    --dataset_root /media/joeylr/Elements/Astrocyte_project_archive/datasets/cropped_datasets \
    --gap_analysis_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_gap_analysis \
    --datasets dataset_1_mutant dataset_2_ctrl dataset_3_ctrl dataset_4_mutant \
    --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_leaveoneout_fullres \
    --resolution full
```

全分辨率结果的汇总图表（实际这次是手动跑 `compare_interpolation.py` × 8 攒出来的，`20260821_fullres/` 目录结构和 `leaveoneout_stack_validation.py --resolution full` 的 `--out_dir` 布局不完全一样，`summarize_fullres.py` 是单独按 `20260821_fullres/<dataset>_<tag>/metrics.json` 这个布局写的）：

```bash
conda run -n astro python summarize_fullres.py \
    --fullres_json /media/joeylr/Joeylr/z_interpolation_experiments/20260821_fullres/all_datasets_fullres_leaveoneout.json \
    --out_dir /media/joeylr/Joeylr/z_interpolation_experiments/20260821_summary
```

## 结果

完整数值见 `/media/joeylr/Joeylr/z_interpolation_experiments/20260821_summary/SUMMARY_TABLES.md` 和同目录下 3 张 png。摘要：

### 1. 真实相邻切片本身差多少（`1_adjacent_real_slice_dice.png`）

| 数据集 | Dice 均值/中位数 | Dice 最差 | 面积变化率最大 |
|---|---|---|---|
| dataset_1_mutant | 0.911 / 0.941 | **0.613**（z=77） | 35% |
| dataset_2_ctrl | 0.958 / 0.960 | 0.884 | 11.5% |
| dataset_3_ctrl | 0.927 / 0.938 | 0.731（z=41） | **62%**（z=41） |
| dataset_4_mutant | 0.950 / 0.953 | 0.874 | 3.5% |

大部分位置差距不大，但每个数据集都有明确的坏点（分支突变/细胞进出裁剪窗口）。image SSIM 在四个数据集全部偏低（0.26–0.30），Pearson 相关系数中等（0.46–0.65）——EM 灰度纹理逐层变化本身就不小，跟 70–100nm/5nm ≈ 14–20:1 的各向异性比例是吻合的。

### 2. Mask 域 leave-one-out（`2_leaveoneout_mask_dice.png`）

| 数据集 | 典型位置 Dice | 最差位置 Dice |
|---|---|---|
| dataset_1_mutant | 0.965 | **0.837**（IoU 0.72，z=77，真实失败案例） |
| dataset_2_ctrl | 0.972 | 0.908 |
| dataset_3_ctrl | 0.958 | 0.963（"最差"位置反而没掉，见下方说明） |
| dataset_4_mutant | 0.966 | 0.941 |

大部分位置可靠，但在真正的结构突变处（dataset_1 z=77）会明显失败。dataset_3_ctrl 的"最差位置"（z=41，因为 z=41↔z=42 这对真实切片差很多而被选中）留一插值反而表现好，说明突变具体发生在 41→42 之间而不是 40→41→42 平滑跨越，插值用两侧真实数据"蒙对"了——提醒 gap analysis 找到的坏点不能直接等价于"插值会失败"，需要针对三元组 (i-1, i, i+1) 具体判断。

### 3. 图像域（Farneback）leave-one-out vs 朴素平均基线，ds10（`3_leaveoneout_image_ssim_vs_naive.png`）

**ds10 降采样数据上，8 组测试（4 数据集 × 典型/最差各一次）全部是"直接平均两个邻居、不用光流"的朴素基线赢**，部分差距还不小（dataset_1 最差位置：Farneback SSIM 0.11 vs 朴素平均 0.24）。这个结论后来被全分辨率验证推翻了一部分，见下一节。

### 4. 全分辨率验证（`20260821_fullres/`，完整 8 组：4 数据集 × 典型/最差，图表见 `4_fullres_mask_dice.png` / `5_fullres_image_ssim_vs_naive.png` / `FULLRES_SUMMARY_TABLE.md`）

用户提出"降采样会不会让结论失真"的疑虑后补做的验证：把 ds10 leave-one-out 挑出的 8 个 (dataset, typical/worst) 位置，逐一在 `<dataset>/images/`+`<dataset>/masks/` 全分辨率目录上重跑一遍（先用 `compare_interpolation.py` 手动跑了 4 个"最差位置" + dataset_2_ctrl 的 typical 做交叉验证，确认 `leaveoneout_stack_validation.py --resolution full` 数值完全一致后，再用它补跑剩下 3 个数据集的 typical，凑齐全部 8 组）。全程 `nice -n 15` + 线程数限流，跑的时候机器上同时有 GPU 训练/评估任务，未观察到内存/CPU 异常。

**Mask 域：全分辨率与 ds10 几乎一致，结论不受降采样影响**

| 数据集 | ds10 典型/最差 Dice | 全分辨率 典型/最差 Dice |
|---|---|---|
| dataset_1_mutant | 0.965 / 0.837 | 0.966 / 0.839 |
| dataset_2_ctrl | 0.972 / 0.908 | 0.972 / 0.907 |
| dataset_3_ctrl | 0.958 / 0.963 | 0.960 / 0.963 |
| dataset_4_mutant | 0.966 / 0.941 | 0.968 / 0.943 |

**图像域（Farneback vs 朴素平均）：结论被降采样反转了，但不是 100% 一边倒**

| 数据集 | ds10：典型/最差谁赢 | 全分辨率：典型/最差谁赢 |
|---|---|---|
| dataset_1_mutant | 朴素 / 朴素 | **Farneback** / **Farneback** |
| dataset_2_ctrl | 朴素 / 朴素 | **Farneback** / **Farneback** |
| dataset_3_ctrl | 朴素 / 朴素 | 朴素（0.239 vs 0.244，差距很小） / **Farneback** |
| dataset_4_mutant | 朴素 / 朴素 | **Farneback** / **Farneback** |

完整 8 组里，ds10 降采样上是 **8/8 朴素平均赢**，全分辨率上变成 **7/8 Farneback 赢**（唯一例外 dataset_3_ctrl 典型位置，且差距很小，0.239 vs 0.244）。方向性结论依然是"降采样把这个对比测反了"，但不是之前口头汇报的"4/4 一边倒"那么干净——用词上要更精确一点。推测原因：降采样把细节抹掉太多，光流在低频、模糊的图像上找不到可靠的匹配信息；换成有真实纹理细节的全分辨率图像，光流才有东西可用。但要注意全分辨率下 SSIM 绝对值依然很低（0.03–0.35），"小幅领先"不等于"插值质量够用"。

## 结论与建议

- **Mask 域插值（shape-based interpolation）**：值得用，全分辨率验证过结论稳固。要配合坏点检测——用 `zstack_gap_analysis.py` 算出的相邻对 Dice/面积变化率设阈值，自动跳过高风险 gap 或转人工复核。落地场景：`reconstruct_3d.py` 里 marching cubes 建 mesh 前，先把 mask 体数据在 z 方向插密，减少台阶感。不适合用于训练数据增强——它只产出 mask，没有配对的图像。
- **图像域插值（Farneback 具体实现）**：**修正之前"不建议用"的结论**——那是基于降采样数据得出的，方向是错的。全分辨率下 Farneback 在 8 组里 7 组比朴素平均好（1 组基本打平），但绝对插值质量仍然偏低（SSIM 0.03–0.35），值不值得投入取决于下游应用对图像质量的容忍度。如果只是为 CellStitch 正交重切面提供更密的原始影像（下游还要再过一次分割网络，本身就有一定容错空间），可以考虑小范围试点；如果需要接近能直接使用的合成 EM 图像，现在这个质量还不够，下一步该考虑 CARE / Heinrich, Bogovic & Saalfeld 2017 那条自监督各向异性恢复网络。

## 已知局限 / 尚未做的事

- leave-one-out 目前每个数据集只测了"典型"+"最差"两个位置（ds10 和全分辨率都已覆盖全部 8 组），不是全 z-stack 扫描；如果要更严谨的统计结论（比如"mask 域插值在 95% 的位置 Dice > 0.9"），需要对每个内部 index 都跑一遍（计算量会显著增加，尤其是全分辨率下 Farneback 光流本身就要 10-40 秒/张）。
- 递归二分插值（对图像域用重新估计局部光流、而非线性缩放单一全局光流场，理论上能捕捉非匀速形变）讨论过但还没实现/验证——现在全分辨率下 Farneback 已经能小幅超过朴素平均，这条路线的优先级比之前（降采样时"Farneback 全面更差"的结论下）略有提升，但还不算紧急。
