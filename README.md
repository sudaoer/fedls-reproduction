# FedLS 联邦训练与推理联合优化复现

独立实现 Han 等人在 IEEE INFOCOM 2024 提出的 FedLS 及其基线。实验使用 CIFAR-10、Fashion-MNIST 和 SVHN，可重绘论文图 3–7。[论文 DOI](https://doi.org/10.1109/INFOCOM52122.2024.10621105)

## 快速开始

在 Linux x86-64 或 WSL2 中安装 Pixi。以下命令下载数据，并用 CPU 运行 10 轮 Fashion-MNIST，验证训练与推理流程。[Pixi 安装说明](https://pixi.prefix.dev/latest/installation/)

```bash
git clone https://github.com/sudaoer/fedls-reproduction.git
cd fedls-reproduction
pixi install --locked
pixi run --locked python -m fedls prepare --data data
pixi run --locked python -m fedls run --data data --output results/smoke \
  --checkpoint-dir checkpoints/smoke --case fashion-mnist-l12-fedls --device cpu --rounds 10
```

正式矩阵使用种子 `3407`，包含 30 组实验，每组 100 个客户端、10,000 轮。

- [运行指南](docs/running.md)涵盖完整实验、指定条件、断点续跑和图表生成。
- [论文笔记](docs/paper-notes.md)解释模型年龄、调度公式、复现设定及理论反例。
