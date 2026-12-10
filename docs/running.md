# 运行 FedLS 实验

从克隆得到的仓库根目录执行下文命令。`pixi.lock` 固定了 Linux x86-64 环境，含 Python 3.13 和 PyTorch 2.14.1（CUDA 13.0）。完整实验建议使用驱动兼容 CUDA 13.0 的 NVIDIA GPU。没有 GPU 时，给 `run` 加 `--device cpu`。[Pixi 安装说明](https://pixi.prefix.dev/latest/installation/)

```bash
pixi install --locked
pixi run --locked python -m fedls prepare --data data
```

也可以用 `pixi shell --locked` 激活环境，随后直接运行下文的 `python -m fedls` 命令。

`prepare` 从发布源下载 CIFAR-10、Fashion-MNIST 和 SVHN，核对文件校验和，生成 `data/manifest.json` 和 `data/partitions/` 下的客户端划分。重复执行会复用通过校验的文件。已有原始归档时，可放入下列目录后再次执行 `prepare`。

| 目录 | 文件 |
| --- | --- |
| `data/raw/cifar10/` | `cifar-10-python.tar.gz` |
| `data/raw/fashion-mnist/` | `train-images-idx3-ubyte.gz`、`train-labels-idx1-ubyte.gz`、`t10k-images-idx3-ubyte.gz`、`t10k-labels-idx1-ubyte.gz` |
| `data/raw/svhn/` | `train_32x32.mat`、`test_32x32.mat` |

## 完整矩阵与图表

正式实验默认按顺序执行 30 组条件，每组 10,000 轮。每组逐轮记录为数十至一百多 MiB，完整矩阵需预留数 GiB 的产物空间。

```bash
pixi run --locked python -m fedls run --data data --output results/formal \
  --checkpoint-dir checkpoints/formal --device cuda
pixi run --locked python -m fedls report --results results/formal --output results/figures
```

每个条件的目录保存 `run.json`、`slots.npz` 和 `final-model.pt`。`report` 校验完整矩阵及文件哈希，输出 `summary.csv`、`summary.json` 和图 3–7 的 PNG 与 PDF。图中中文标签可使用 Noto Sans CJK SC 字体。原论文图中的参考读数见 [paper-figures.json](../references/paper-figures.json)。

## 指定条件与续跑

用 `list` 查看条件标识、编号和超参数。重复传入 `--case` 或 `--case-index` 可以选择多个条件。

```bash
pixi run --locked python -m fedls list
pixi run --locked python -m fedls run --data data --output results/formal \
  --checkpoint-dir checkpoints/formal --case cifar10-l15-fedls --case cifar10-l15-baseline
```

默认每 250 轮保存一次检查点。中断后重新执行原命令即可继续，恢复依赖相同的数据、计算代码、运行环境、总轮数和检查点目录。`--stop-after` 可以在指定轮次保存后退出，继续时移除此参数。短跑用 `--rounds` 指定总轮数，并使用独立的输出和检查点目录。

```bash
pixi run --locked test
```
