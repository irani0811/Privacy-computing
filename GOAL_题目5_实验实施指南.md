# 题目5：差分隐私联邦学习实验实施指南

## 1. 课程要求与目标

课程题目5要求在 SecretFlow 中实现联邦学习的 Local DP 和 Global DP，并在 MNIST、CIFAR-10、CIFAR-100 上进行复现与评测。课程总要求是使用隐语框架完成隐私计算场景与性能评测，不能直接调用已有算法实现 API 代替复现。这里的实现应使用 SecretFlow 搭建参与方、数据与训练/聚合流程，并自行编写 DP 裁剪、扰动、隐私预算记录等算法步骤。

项目目标是完成可运行、可复现实验，并形成实验代码、实验结果、实验报告和汇报 PPT。重点比较无隐私保护的联邦基线、Local DP 与 Global DP 的模型效用和隐私成本。

## 2. 算法方案

### 联邦训练基础

- 用 SecretFlow 的本地模拟模式创建多个逻辑参与方。数据分片留在各参与方本地，参与方在本地训练，服务器侧聚合模型更新。
- 统一采用一个轻量 CNN 和一致的数据预处理、训练轮数、客户端数量、参与率、批量大小、优化器与随机种子。MNIST 先用于端到端调试，再扩展到 CIFAR-10 和 CIFAR-100。
- 实现普通 FedAvg 作为不加噪声基线。项目不能调用现成 DP-FL 算法 API，应在自有代码中实现裁剪、加噪、聚合及预算统计。

### Global DP

采用客户端级差分隐私的中心化聚合方案。每轮先计算每个客户端相对全局模型的更新，对每个客户端更新做 L2 范数裁剪，再由聚合端对裁剪后的更新和添加高斯噪声，最后按参与客户端数归一化并更新全局模型。记录采样率、裁剪阈值、噪声乘子、每轮及累计的 ε、δ。

在报告中明确 Global DP 的威胁模型假设聚合端可信，DP 噪声在可信聚合端加入，隐私单位按“客户端”定义。隐私预算 ε 应使用与抽样机制和轮数相匹配的 accountant 计算，不要只根据噪声标准差估算或把噪声乘子直接当作 ε。

### Local DP

在客户端本地训练后、上传更新前，由客户端自行对完整模型更新做 L2 裁剪并执行向量高斯机制，然后只上传随机化后的更新供聚合。随机噪声在客户端 PYU 中使用操作系统安全随机源生成。课程给出的 LDP-FL 论文作为相关工作参考，报告需说明本项目采用的是客户端级向量高斯机制，不能写成逐项复现了 LDP-FL 的层级自适应扰动和参数打乱算法。

逐项说明隐私定义、输入裁剪范围、随机机制、ε（如为近似 DP 则同时报告 δ）、组合方式和假设。每轮重复访问客户端会组合隐私损失，必须报告累计预算。不要把“客户端侧加了噪声”直接等同于已经给出有效的 Local DP 保证。

## 3. 实验矩阵与指标

### 必做比较

| 数据集 | 普通 FedAvg | Global DP | Local DP |
|---|---:|---:|---:|
| MNIST | 是 | 是 | 是 |
| CIFAR-10 | 是 | 是 | 是 |
| CIFAR-100 | 是 | 是 | 是 |

尽可能使用相同的客户端划分、模型、轮数和随机种子进行公平比较。资源有限时，先保证三种方法在三个数据集上都能完成一组可复现的主实验，再增加不同 ε、裁剪阈值或非 IID 程度的消融实验。至少用多个随机种子重复主实验，报告均值和标准差；如果算力不足导致重复次数减少，要在报告中如实说明。

### 记录指标

- 模型效用：每轮训练损失、验证/测试准确率，条件允许时记录测试损失。
- 隐私：机制类型、保护单位、ε、δ、裁剪阈值、噪声乘子、参与率、训练轮数与累计预算。
- 开销：总训练时间、每轮时间、通信轮数。可记录模型更新字节数作为通信量估算，并说明是否包含实际网络传输。
- 可复现性：软件版本、硬件/WSL 配置、数据划分方式、随机种子、完整配置文件和运行命令。

每次运行保存机器可读配置与结果，例如 CSV/JSON；绘制三数据集的准确率-轮数曲线，以及隐私预算-准确率或噪声强度-准确率对比图。保留失败运行日志和修复记录，但汇总图只使用标明配置的有效实验。

## 4. WSL2 本机运行路线

### Windows 侧

1. 在管理员 PowerShell 检查虚拟化与 WSL 状态。按需执行 `wsl --install -d Ubuntu-22.04`，安装后重启并首次启动 Ubuntu 创建 Linux 用户。
2. 执行 `wsl --update` 与 `wsl -l -v`，确认 Ubuntu 发行版的 VERSION 为 2。
3. 用 `nvidia-smi`（若机器有 NVIDIA GPU）和 WSL 内的 `nvidia-smi` 检查 GPU 是否可见。CPU 可完成小规模验证，CIFAR 的完整实验耗时会更长。

具体安装步骤以 Microsoft 当前 WSL 文档为准。WSL 内存/CPU 配额可在实验启动后根据机器配置调节，不预设机器硬件。

### Ubuntu / Python 环境

1. 将项目放在 WSL Linux 文件系统（例如 `~/privacy-dp-fl`），避免把大量数据集和训练中间文件放在 `/mnt/c` 下运行。
2. 创建独立 Conda/Miniforge 环境。SecretFlow 1.14 将联邦学习模块迁移到独立的 `sfl` 发行包，本项目固定使用仍包含 SecretFlow FL 仿真接口的 SecretFlow 1.13.0b0，并使用 Python 3.10。文档给出的建议最低资源为 8 核、16 GB 内存，机器配置需实测。
3. 完成 SecretFlow 导入和本地多参与方 smoke test，再启动自写的最小 MNIST FedAvg。通过后逐步加入 Global DP、Local DP，最后跑全数据集矩阵。
4. 单机模拟的多个逻辑参与方并不代表多台独立机器或生产环境部署。若课程要求的重点是算法复现，先采用本机模拟完成评测，并在报告中说明运行拓扑。

建议运行阶段：

1. 环境阶段：验证 `import secretflow`、版本输出、`sf.init(..., address="local")` 和参与方之间的最小任务。
2. 基线阶段：在小数据子集上跑通 FedAvg 与日志/检查点保存。
3. DP 阶段：分别运行 Global DP、Local DP 的小规模测试，验证裁剪、噪声、预算统计与异常处理。
4. 主实验阶段：MNIST 全量，再 CIFAR-10，最后 CIFAR-100；保存配置、日志、检查点和结果表。
5. 整理阶段：一键汇总表格与图，撰写报告并制作 PPT。

## 5. 建议仓库结构

```text
privacy-dp-fl/
├── README.md
├── environment.yml            # 或 requirements.txt，固定实际验证过的版本
├── configs/
│   ├── mnist.yaml
│   ├── cifar10.yaml
│   └── cifar100.yaml
├── src/
│   ├── data.py
│   ├── model.py
│   ├── client.py
│   ├── aggregation.py
│   ├── dp_local.py
│   ├── dp_global.py
│   ├── privacy_accountant.py
│   └── train.py
├── scripts/
│   ├── smoke_test.sh
│   ├── run_experiments.sh
│   └── summarize_results.py
├── results/
│   ├── raw/
│   ├── tables/
│   └── figures/
├── logs/
├── report/
│   └── 实验报告.md
└── presentation/
    └── 汇报PPT.pptx
```

数据集下载缓存、训练权重和大体积日志不要提交进代码仓库，README 中写清楚获取方式、输出目录及复现实验命令。

## 6. 三人平均分工方案

报告和 PPT 中保留三名成员的姓名栏，并按以下三个工作包平均划分。三人分别负责自己模块的实现、验证、结果解释和对应报告/PPT 页面，之后共同复核集成结果。

| 成员 | 工作包 | 交付内容 |
|---|---|---|
| 成员A | SecretFlow 环境与基础联邦学习 | WSL/SecretFlow 环境记录；MNIST、CIFAR 数据处理；CNN 与 FedAvg；数据划分和基线结果 |
| 成员B | Global DP 算法与实验 | 客户端更新裁剪、聚合端加噪、隐私会计与累计 ε/δ；三个数据集的 Global DP 结果与分析 |
| 成员C | Local DP 算法与实验及成果整合 | 客户端本地随机化、Local DP 预算与机制验证、三个数据集结果；整合图表、报告与 PPT |

所有成员共同确认实验设计、审阅隐私定义与结果、准备汇报答疑。成员姓名由小组填写，贡献描述应与实际完成情况一致。

## 7. 最终交付验收清单

- 实验代码：可读、依赖版本固定、包含运行入口和 README，不能依靠未说明的手工改动。
- 实验结果：三个数据集均有 FedAvg、Global DP、Local DP 的结果，包含曲线/表格、实验配置和隐私参数。
- 实验报告：背景与动机、算法概述、威胁模型和隐私定义、实验设计、环境、结果与分析、局限、三人分工、参考文献。
- 汇报 PPT：背景与动机、算法概述、实验设计、主要实验结果、组内分工，以及结论和答疑备份页。
- 复现检查：从 README 的命令可完成 smoke test 和至少一组主实验；图表能追溯到原始结果文件；不虚构数据、隐私保证或成员贡献。

## 8. 参考资料

- 课程选题要求：工作区文件 `隐私计算课程项目选题与要求.pdf`。
- SecretFlow 安装文档（含 WSL2、Python 环境与 smoke test）：https://secretflow.readthedocs.io/en/stable/getting_started/installation.html
- SecretFlow WSL 模拟部署说明：https://secretflow.readthedocs.io/en/stable/getting_started/deployment.html
- Sun, Qian, Chen, “LDP-FL: Practical Private Aggregation in Federated Learning with Local Differential Privacy,” IJCAI 2021：https://ijcai.org/proceedings/2021/217
- Geyer, Klein, Nabi, “Differentially Private Federated Learning: A Client Level Perspective”：https://arxiv.org/abs/1712.07557
- Microsoft WSL 安装文档：https://learn.microsoft.com/windows/wsl/install

## 9. 可直接用于后续 Goal 的执行指令

```text
请按工作区根目录的《GOAL_题目5_实验实施指南.md》完成课程题目5，最终交付可复现的实验代码、实验结果、实验报告和汇报PPT。先检查本机/WSL环境、SecretFlow可用版本及课程PDF要求，再按指南逐阶段实施，不要在环境尚未验证时假定依赖版本或硬件能力。必须用SecretFlow搭建联邦实验，并自行实现FedAvg、Local DP、Global DP的关键算法步骤，不得用现成DP-FL算法API代替复现。覆盖MNIST、CIFAR-10、CIFAR-100，并记录公平对照配置、准确率/损失、隐私参数与累计预算、运行时间及随机种子。资源不足时先完成三种方法在三个数据集上的可运行主实验，并如实记录缩减设置和限制。报告和PPT采用指南中的三人平均分工方案，成员姓名留待填写，最终自检所有交付文件和复现命令。
```
