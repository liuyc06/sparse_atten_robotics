# sparse_atten_robotics

M3 + Flow Matching · PickCube

这个独立仓库比较三种视觉读出。输入是基座相机冻结的 DINOv2 ViT-S/14 特征（224×224 图像、256 个 Patch）和当前夹爪的五个关键点。优化目标只有条件 Flow Matching 的速度 MSE。模型从零初始化，数据由外部路径传入。

| 实验 | Patch 如何进入模型 | 每个动作步看到的视觉表示 |
| --- | --- | --- |
| `m3_sparsemax` | 8 个查询对全部 Patch 做 Sparsemax 加权 | 前四槽、后四槽各自的均值，共 2 个向量 |
| `m3_softmax` | 相同的 8 个查询，归一化换成 Softmax | 同样的 2 个向量 |
| `full_patch` | 每个动作步直接对 256 个 Patch 做 Softmax | 全部 256 个向量 |

三组共用 Patch 投影、二维网格中每个位置的位置嵌入、逐动作步注意力读出与速度 MLP。输入 MLP 的查询由当前本体、噪声动作、动作步和积分时间组成。M3 的 8 个可学习查询比 Full-Patch 多 384 个参数。两组槽只按索引划分，本实验使用动作监督训练，不预设 State/Act 语义。

目标是未来 16 步的 5 个关键点，坐标原点为当前掌心，世界坐标轴方向保持不变。按训练轨迹计算归一化统计。对标准高斯噪声和干净动作做直线插值，回归两端之差，推理使用 10 步 Euler 积分。样本包含当前帧后的第 1 至 16 帧，轨迹尾部重复末帧。三个模型使用相同的共享层初值、训练索引、时间、噪声和留出评测噪声。

## 运行

在仓库根目录执行。需要 Python 3.10+、PyTorch、NumPy 和 h5py。单元测试使用自行生成的小样本，真实冒烟需要一对匹配的 PickCube HDF5 文件。

```bash
python -m pip install -e '.[test]'
python -m pytest -v -s tests/

python -m m3_flow.train \
  --trajectory /path/to/pickcube_visible/train.h5 \
  --cache /path/to/pickcube_visible/features.h5 \
  --output outputs/my-smoke --steps 8
```

命令依次训练三组。默认 CPU、batch 64、学习率 0.0003、种子 153、末 8 条轨迹留出。正式比较可将 `--steps` 改为 `1000`，并使用新的输出目录。每次运行保存三个检查点和含逐轨迹误差的 `metrics.json`。检查点保存模型构造参数、权重、归一化统计和缓存标识。已安装该包后，可用下列代码对同一骨干提取的特征采样。

```python
import torch
from m3_flow.model import FlowHead

ckpt = torch.load("outputs/my-smoke/full_patch.pt", map_location="cpu", weights_only=True)
model = FlowHead(**ckpt["model_config"]).eval()
model.load_state_dict(ckpt["state_dict"])
# patches: [B, 256, 384]，按行展开；ee: [B, 5, 3]，世界坐标，单位米
noise = torch.randn(len(ee), model.horizon, 15)
future = model.sample(patches, ee, noise)  # [B, 16, 5, 3]
```

轨迹文件包含 `traj_N/obs/extra/tcp_pose`（xyz、wxyz）和 `traj_N/obs/agent/qpos`（末两项为指关节）。缓存的 `traj_N/patch_feats` 按帧、视角、Patch、特征通道排列。读取时核对源文件 SHA-256、相机顺序、骨干、图像尺寸和逐轨迹帧数。训练入口只使用当前基座视角的二维 Patch 特征及五点本体输入。

## 本地冒烟

三组各更新 8 次，使用 88 条训练轨迹（6,712 个转移）和 8 条留出轨迹（668 个转移）。表中为全部留出转移在各预测步和五个关键点上平均的欧氏距离，单位 cm。[逐轨迹实测结果](results/smoke.json)

| 方法 | 前 4 步误差 | 全 16 步误差 | 平均正权重 Patch 数 |
| --- | ---: | ---: | ---: |
| M3-Sparsemax | 5.405 | 6.986 | 6.11 / 256 |
| M3-Softmax | 5.408 | 6.988 | 256 / 256 |
| Full-Patch | 5.392 | 6.976 | 256 / 256 |
| 重复当前夹爪姿态 | 1.262 | 4.145 | — |

M3 按槽统计正权重数，Full-Patch 按首个积分时刻的 16 个动作步查询统计。Full-Patch 在留出集上直接使用全部 256 个 Patch。8 次更新足以核验训练、积分和注意力路径；三组的动作误差仍高于保持姿态基线，现阶段不足以判断架构优劣。
