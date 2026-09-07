# LSD 官方开源代码复现记录

目标：在不修改官方代码的前提下，跑通 `funkelab/lsd` 仓库自带的官方教学 notebook 全流程
（affinity 训练 → LSD 训练 → 联合 MTLSD 训练 → 推理 → watershed/聚合出实例分割），
作为对 Sheridan et al. 2022 *Nature Methods* 论文方法的最小可复现验证。

**范围说明**：论文原始大规模实验（zebrafinch/fib25/hemi，TensorFlow + Singularity 容器 +
MongoDB + daisy 分布式流水线）在仓库 README 中明确说明**无法在本地复现**——Singularity
镜像已无法从当前配置构建，需要联系作者索取，且核心网络用的是已废弃的 TensorFlow/cudnn
版本。因此本次复现范围限定为仓库官方提供的、专门设计成可独立运行的教学 notebook
（`lsd/tutorial/notebooks/`），这些是仓库自己认定的"可复现"部分。

## 环境搭建

- 仓库来源：`git clone https://github.com/funkelab/lsd.git` → `20260813_lsd_reproduction/lsd_upstream/`（对应 commit `9f48ef9`）
- 新建**独立** conda 环境 `lsd_repro`（Python 3.10），刻意不复用项目原有的 `astro` 环境——
  之前在 `astro` 里试装 `lsds` 包时，它的依赖（`gunpowder` → `funlib.persistence` → `zarr`/`iohub`/`pymongo` 等）
  把 `tifffile` 降级到低于本项目要求的版本，还拖入一堆不需要的重依赖，所以这次单独隔离。
- 安装步骤（均为标准 `pip install`，未修改任何官方源码）：
  ```
  conda create -n lsd_repro python=3.10
  pip install jupyter nbconvert ipykernel matplotlib scikit-image scipy torch zarr tqdm requests h5py gunpowder
  pip install pooch                                              # quick_tutorial 需要，用于缓存 skimage 示例数据
  cd lsd_upstream && pip install -e .                            # 官方仓库本身，即 pip 包 "lsds" 0.1.3
  pip install git+https://github.com/funkelab/funlib.learn.torch.git   # notebook 里用的 UNet/ConvPass 实现
  ```
- 实际装到的关键版本：`torch 2.13.0+cu130`（CUDA 可用，RTX 2060）、`gunpowder 1.4.4`、`zarr 2.18.3`、
  `scikit-image 0.25.2`、`lsds 0.1.3`（editable，指向本地克隆）
- **数据存放**：所有下载的数据集/zarr 容器/notebook 执行产物统一放在外接硬盘
  `/media/joeylr/Joeylr/lsd_reproduction_run/`，不占本地盘（本地盘当时只剩 72G）
- 执行方式：`jupyter nbconvert --to notebook --execute <notebook>.ipynb`（非交互式跑通整个 notebook，
  cell 内容完全未改动）

## 各 notebook 执行结果

| notebook | 状态 | 说明 |
|---|---|---|
| `quick_tutorial.ipynb` | ✅ 无报错 | 验证官方 `local_shape_descriptor.get_local_shape_descriptors()` 本身：2D coins 图像输出 shape `(6, 303, 384)`（6通道=偏移y/x+协方差yy/xx+... 见下方"官方6通道具体含义"待补充），3D细胞数据输出 10 通道（偏移3+协方差3+pearson相关系数3+大小1） |
| `train_affinities.ipynb` | ✅ 无报错 | 下载 CREMI 官方样例 `sample_A_20160501.hdf`（[cremi.org](https://cremi.org)）→ 转 zarr → gunpowder pipeline → 训练 2D affinity U-Net 1001 iterations，RTX 2060 上约 44 秒（22-28 it/s） |
| `train_lsds.ipynb` | ✅ 无报错 | 复用同一份 `training_data.zarr`，训练 2D LSD 预测网络 |
| `train_mtlsd.ipynb` | ✅ 无报错 | affinity+LSD 联合训练（对应我们自己 Phase-1 原型的官方版本），复用同一份 `training_data.zarr` |
| `inference.ipynb` | ✅ 无报错 | 用官方 `!gdown 1dx5P08Cmml4N2RmQ0AU1RE7b-Tmn-LaC` 下载官方预训练 MTLSD checkpoint（`model_checkpoint_10000`，15MB，来自 Google Drive，训练了 10000 iterations），是论文作者发布的现成权重，不是我们自己训练的 |
| `segment.ipynb` | ✅ 无报错（改了 3 处后跑通） | 用 `waterz` 做 watershed + hierarchical agglomeration 出最终实例分割。**这是唯一需要改 notebook 代码才能跑通的一个**，见下方"需要的改动" |

**结论：6 个官方 notebook 全部跑通，最终 `segment.ipynb` 产出的实例分割结果在 CREMI 样例图上看起来是合理的**——紧贴在一起的神经突起被正确分成了不同实例（结果图见 `segment_executed.ipynb` 最后一个可视化 cell）。

## 需要的改动

前 5 个 notebook（`quick_tutorial`/`train_affinities`/`train_lsds`/`train_mtlsd`/`inference`）
**cell 代码全程一处未改**，只有环境依赖层面的处理：

1. **`waterz` 编译失败（`segment.ipynb` 需要）**：`pip install git+https://github.com/funkey/waterz.git`
   报错 `fatal error: boost/multi_array.hpp: No such file or directory`——README 里其实提前预警过
   "boost is required"，只是说的是 `funlib.segment`，没提到 `waterz` 自己也直接依赖 boost 头文件。
   系统只有 boost 的运行时库（`libboost-*.so`），没装开发头文件。
   **修复**：`conda install -c conda-forge boost`（只装进隔离的 `lsd_repro` 环境，不碰系统），
   然后 `CPLUS_INCLUDE_PATH="$CONDA_PREFIX/include" pip install git+https://github.com/funkey/waterz.git`
   编译通过。纯环境配置问题，没有改任何 `.py`/`.ipynb` 文件。

2. **`torch.load` 因 PyTorch 版本升级而拒绝加载官方 checkpoint**：`segment.ipynb`/`inference.ipynb`
   都要用 `torch.load` 读官方发布的预训练权重文件，但 PyTorch 2.6 起把 `weights_only` 默认值从
   `False` 改成了 `True`，导致老格式的 checkpoint 直接报
   `UnpicklingError: Weights only load failed`。**修复**：把 `lsd_repro` 环境的 torch 从新装的
   2.13 降到 `torch<2.6`（实际装到 2.5.1，跟本项目自己 `requirements.txt` 里 pin 的
   `torch>=2.5.1` 一致），恢复旧默认行为。环境问题，未改代码。

3. **`segment.ipynb` 里官方预训练 checkpoint 的下载源已失效（唯一改了 notebook 代码的地方）**：
   官方 cell 是 `!wget https://www.dropbox.com/s/r1u8pvji5lbanyq/model_checkpoint_50000`，这个
   2021年左右的 Dropbox 旧式分享链接（`/s/...`）现在已经失效，下载回来的是一个 96KB 的 HTML 网页
   （Dropbox 的"链接失效"提示页），不是真正的权重文件，报错
   `_pickle.UnpicklingError: invalid load key, '<'.`（`<` 正是 HTML 的开头字符，说明下载内容不对）。
   加 `?dl=1` 参数强制直连也无效，确认链接是真的失效了，不是取参方式的问题。

   **修复**（改了 3 行 notebook 代码，都在 `segment.ipynb` 里，其余代码不变）：
   - 把下载源换成 `inference.ipynb` 里用的另一个官方 checkpoint（同样是论文作者发布的、
     通过 Google Drive/`gdown` 分发、目前仍然有效的权重，`model_checkpoint_10000`，训练了
     10000 轮，比原本要用的 50000 轮 checkpoint 训练量更少，但架构完全相同）
   - 把 `checkpoint = 'model_checkpoint_50000'` 改成 `checkpoint = 'model_checkpoint_10000'`
   - 给 `MtlsdModel` 里的 `UNet(...)` 补上 `constant_upsample=True`——这是发现的第二个真实
     不一致：`segment.ipynb` 自己定义模型时漏写了这个参数（默认值是 `False`），而
     `model_checkpoint_10000` 实际上是用 `constant_upsample=True` 的架构训练/保存的（这一点
     通过实测 `load_state_dict(strict=True)`：`constant_upsample=False` 会报
     `Missing key(s): "unet.r_up.0.0.up.weight", ...`，改成 `True` 后严格加载成功验证确认）。
     这不是"我们自己的架构"，是让权重能对上号所必需的、原本就该有的参数。

   以上 3 处改动都在补丁后的 `segment.ipynb` 里以 `# NOTE (reproduction fix): ...` 注释标出，
   原始未改版本保留在 `lsd_upstream/lsd/tutorial/notebooks/segment.ipynb`（干净的官方克隆）。

## 产出物位置

- 官方仓库克隆（未修改）：`20260813_lsd_reproduction/lsd_upstream/`
- 实际执行用的 notebook 副本 + 执行结果 + 下载的数据/checkpoint：外接硬盘
  `/media/joeylr/Joeylr/lsd_reproduction_run/`（约 3.3GB，含 `*_executed.ipynb` 可直接打开看
  每个 cell 的输出/图像）
- 隔离环境：conda env `lsd_repro`（不影响本项目原有的 `astro` 环境）
