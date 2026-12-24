# 基于 SecretFlow 的差分隐私联邦学习

[实验报告](submission/题目5_差分隐私联邦学习实验报告.docx) · [汇报 PPT](submission/题目5_差分隐私联邦学习汇报_交付版.pptx) · [主实验汇总](results/heads/tables/aggregate.csv) · [原 CNN 调参对照](results/cnn_control/tables/final_metrics.csv)

主实验对比 FedAvg、仅裁剪、Global DP 和 Local DP。完整使用 MNIST、CIFAR-10、CIFAR-100 训练集与测试集。三次运行的种子为 2026、2027、2028。总预算 ε ∈ {2, 5, 10}，δ = 10⁻⁵，两个非私有对照均无 DP 保证。3 个数据集 × 8 组设置 × 3 个种子，共 72 次训练、864 条逐轮记录。

## 实验结果

第 12 轮测试准确率，单位为 %，均值 ± 样本标准差。下表两列 DP 结果均取 ε = 5。

| 数据集 | FedAvg | 仅裁剪 | Global DP | Local DP |
|---|---:|---:|---:|---:|
| MNIST | 80.59 ± 0.02 | 78.34 ± 0.08 | 78.49 ± 0.04 | 46.66 ± 2.50 |
| CIFAR-10 | 77.63 ± 0.02 | 76.33 ± 0.06 | 76.28 ± 0.34 | 35.86 ± 3.16 |
| CIFAR-100 | 48.01 ± 0.00 | 47.99 ± 0.07 | 36.87 ± 0.81 | 1.58 ± 0.14 |

![各预算下的准确率](results/heads/figures/budgets.png)

三个目录代表不同实验。不要将它们的原始记录放到一起汇总。

- `results/heads/` 是报告主实验。按 [Torchvision 的公开 ResNet-18 权重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 提取固定特征，联邦训练无偏置的线性分类层。验证阶段只使用 MNIST 训练集的 54,000 / 6,000 划分，记录在 `validation.csv`，不计入 72 次主实验。
- `results/cnn_control/` 是本次重新训练的原小型 CNN。10 个客户端、10 轮、学习率 0.03、裁剪阈值 0.002。FedAvg、Global DP、Local DP 各跑一次种子 2026，共 9 次。只统计完整运行。与主实验同时改变了表示、训练规模和会计方法，不能单独归因。
- 仓库原有 `results/raw/`、`results/tables/`、`results/figures/` 保留两客户端、五轮的早期数据。早期 FedAvg 预算列的 0 仅为占位符。原始实施指南记录早期配置，当前命令以本页为准。

## 算法和保护范围

[特征计算](src/features.py) 在推理模式下对每一张图做双线性缩放、ImageNet 标准化、冻结编码、开方、样本内中心化和 L₂ 归一化。灰度图通过广播扩为三通道。原始数据与特征均由模拟驱动进程初始化。该单机设置不提供对驱动进程的物理隔离。

[训练入口](src/train_head.py) 通过 SecretFlow 的 10 个 PYU 模拟 1,000 个等大客户端，每个 PYU 批量计算 100 个独立分片。每轮全参与，每份数据独立计算两次全批量梯度下降，步长 4。各分片共享初始全局模型，梯度和裁剪范数各自计算。驱动端仅取回各 PYU 的组均值。各组人数相同，组均值的均值等价于全体平均。

[保护机制](src/head.py) 自行实现，邻接定义为替换一个固定大小的客户端训练分片。假定各客户端按协议执行，人数、分片大小和参与情况公开。

- Global DP 逐客户端裁剪后分组，再对全局平均加一次噪声。可信协调端可见未加噪的组均值，外部发布的平均更新敏感度上界为 2C/K。
- Local DP 在每个分片独立裁剪和加噪后才分组求均值。单个上传的敏感度上界为 2C。操作系统随机字节经逆正态分布函数采样，不受训练种子控制。重复训练时数值会变化。
- 按 [Bun 与 Steinke 的 zCDP 组合](https://arxiv.org/abs/1605.02065) 计算每轮 ρ = Δ²/(2σ²)，累计后转为固定 δ 下的 ε。C = 0.75，K = 1,000，T = 12。ε = 5 时两种方案聚合后的逐坐标噪声标准差约为 0.00548 和 0.17328。预算适用于单次训练中的受保护输出，不能覆盖整套独立实验与非私有基线。
- 原 CNN 保留 [经典高斯机制](src/privacy.py) 与基本顺序组合。Global DP 在驱动端接收原始更新后逐个裁剪，求平均再加噪。Local DP 在 PYU 内扰动后上传。每轮 ε 不超过 1。
- [Sun 等的 LDP-FL](https://ijcai.org/proceedings/2021/0217.pdf) 使用分层范围和匿名参数打乱，本地高斯方案没有复刻这两步。[Geyer 等](https://arxiv.org/abs/1712.07557) 使用抽样、动态阈值和矩会计，本实验为固定全参与设置。论文对照详见报告 §1.2。

## 本地复现

所有命令从仓库根目录执行。训练和检查脚本只读取本地数据，不自动下载。Python 3.10 的 CPU 环境可运行完整流程。原始记录中固定特征由另一环境在 A100 上预计算，使用 Python 3.11.4、torch 2.10.0+cu129、torchvision 0.25.0+cu129、NumPy 2.4.2。联邦训练使用 Python 3.10.12、SecretFlow 1.12.0b0、Ray 2.42.0、PyTorch 2.5.1+cpu，主要依赖见 [requirements.txt](requirements.txt)。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
```

### 只复核提交的记录

无需特征缓存、数据集或检查点。脚本核对每次训练的 CSV 校验值、配置、预算与轮次，重新生成汇总与图。配置不一致时拒绝拼接。主实验要求 72 个完整且不重复的组合。

```bash
python src/summarize_head.py --root results/heads --strict
python src/summarize.py --input-dir results/cnn_control/raw --output-dir results/cnn_control
```

主实验的 `raw/` 含逐轮 CSV 和配套 JSON，`tables/final.csv` 为逐种子结果，`tables/aggregate.csv` 为跨种子统计，`tables/curves.csv` 为逐轮曲线数据。准确率原值在 0–1 之间。计时覆盖训练、聚合和评估，不含预处理、集群启动、初始分发和写盘。源代码与特征校验值写入 JSON，检查点保存在各自的 `checkpoints/`。

### 准备数据并运行训练

使用已有数据或按本机网络规则获取以下公开文件。原始数据、权重和派生特征不纳入 Git。

1. 在 `data/MNIST/raw/` 放入 [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) 四个 IDX 文件，支持原名 .gz 压缩包。也可在下方准备命令后传入 `--mnist-npz 路径/mnist.npz`，需要 x_train、y_train、x_test、y_test 四个数组。
2. 在 `data/` 放入多伦多大学的 [cifar-10-python.tar.gz](https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz)、[cifar-100-python.tar.gz](https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz) 和 [resnet18-f37072fd.pth](https://download.pytorch.org/models/resnet18-f37072fd.pth)。本次 CIFAR-100 来自 BrainChip 镜像，两个归档都通过 torchvision 的 MD5 校验。
3. 先验证数据，再提取特征。下列主实验命令使用独立目录，避免覆盖已提交结果。每次新实验使用新的输出目录。多次执行同一配置时，`--resume` 仅复用校验值一致的完整运行。

```bash
python scripts/prepare_cache.py --data-dir data
python src/features.py --data-dir data
python scripts/pilot.py --out results/reproduction/validation.csv
OUTPUT_DIR=results/reproduction bash scripts/run_heads.sh
python src/summarize_head.py --root results/reproduction --strict --verify-data data
OUTPUT_DIR=results/cnn_reproduction bash scripts/run_matrix.sh
python scripts/verify_cnn.py --root results/cnn_reproduction --data-dir data
```

若使用随交付包提供的原模型检查点，CNN 校验命令使用 `--root results/cnn_control`。主实验的 `--verify-data` 还需要与原运行哈希一致的特征缓存。自行重算特征时，不同平台可能产生数值差异，应配套使用新训练所得的检查点和特征。

### 一轮测试

```bash
OUTPUT_DIR=results/test_head bash scripts/run_heads.sh --datasets mnist --seeds 2026 --rounds 1 --budgets 5
for method in fedavg global_dp local_dp; do
  python src/train.py --dataset mnist --method "$method" --clients 2 --rounds 1 --epsilon 1 --delta 2e-6 --device cpu --data-dir data --output-dir results/test_cnn
done
```

主实验使用 zCDP 校准，单轮测试仍可使用总 ε = 5。原模型的单轮测试采用 ε = 1 以符合经典校准限制。正式实验与测试必须分目录运行，避免不同参数污染均值。
