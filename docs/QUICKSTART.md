# 新环境安装与正式评估准备

项目提供冻结模型的加载、检索、Winoground 评分和实验记录。图片、数据集与大型权重不随 Git 仓库分发。

## 1. 本机一键配置

使用 Python 3.11 或更新版本，建议 3.12。系统 Python 和 Git 需要预先安装；脚本不会安装系统软件或修改 GPU 驱动。

```bash
git clone https://github.com/jerryluo0517-cyber/CS5489-LanCE-Retrieval.git
cd CS5489-LanCE-Retrieval
python3 scripts/setup_project.py
```

Windows 在项目目录运行：

```powershell
py -3.12 scripts/setup_project.py
```

脚本负责：

1. 检查 Python 版本，创建或复用项目 `.venv`。
2. 安装项目、基本依赖和 pytest/Ruff。
3. 创建 `data/retrieval/images/`、`data/winoground/`、`output/local/`。
4. 生成 `configs/local.yaml`；存在时默认保留，避免覆盖已配置路径。
5. 执行测试、导入检查、`pip check` 和设备检测。
6. 报告数据是否就绪及下一条评估命令，将环境信息保存在 `.local/setup.json`。

默认不下载大型权重或数据，也不生成示例图片。测试使用小型替身和合成数据检查实现，与正式性能评估分开。

| 参数 | 用途 |
|---|---|
| `--python /path/to/python` | 指定创建环境所用的 Python；也用于 inplace 模式 |
| `--venv /path/to/env` | 使用指定的虚拟环境目录 |
| `--device cpu` / `mps` / `cuda` | 配置设备，默认 auto；不可用设备会报错 |
| `--images-root ... --manifest ...` | 第一次配置时指定现有图片目录和 YAML 清单 |
| `--overwrite-config` | 明确重新生成本地配置；更换路径／设备时使用 |
| `--with-data` | 额外安装 Hugging Face datasets 导出依赖 |
| `--download-model` | 按本地配置提前加载模型权重 |
| `--download-winoground` | 使用已有 HF 授权导出数据，同时安装 datasets |
| `--no-tests` | 跳过安装后的自动测试，保留环境检查 |
| `--check` | 只检查现有环境与配置，不安装或改动配置 |
| `--inplace` | 在现有专用环境安装，不创建 `.venv` |

只检查已有环境：

```bash
python3 scripts/setup_project.py --check
```

使用指定环境与配置检查：

```bash
python3 scripts/setup_project.py --check --venv .venv-clip --config configs/minimal.yaml
```

脚本保留已满足版本要求的依赖，不主动替换为特定 CPU/CUDA 发行版。GPU 需要机器上有兼容驱动与 PyTorch；检测到的实际设备、软件版本会写入报告。Windows/线上实验室环境尚未逐一实机验证。本地检查已在 macOS、Python 3.12、CPU 完成；安装流程与保护规则有离线测试。

## 2. 准备检索图片与描述

一键配置生成的 `configs/local.yaml` 默认指向 `data/retrieval/images/` 与 `data/retrieval/pairs.yaml`。需要准备真实图片与清单。旧的 `configs/minimal.yaml` 指向本机课程目录，不适合作为新机器的默认入口。

使用自己的图片时，准备图片目录与 YAML 清单：

```text
data/custom/
├── images/
│   ├── a.jpg
│   └── b.jpg
└── pairs.yaml
```

`pairs.yaml`：

```yaml
pairs:
  - image: a.jpg
    caption: a dog running on grass
  - image: a.jpg
    caption: a running dog outdoors
  - image: b.jpg
    caption: a cat sitting on a chair
```

图片与描述必须实际匹配。该例仅说明文件格式，不是正式测试集。

```bash
./scripts/run_minimal.sh \
  --images-root data/custom/images \
  --manifest data/custom/pairs.yaml \
  --output-dir output/custom \
  --query "a dog running on grass"
```

已激活环境时也可使用 `python -m clip_retrieval`，参数相同。数据路径覆盖只作用于检索任务。

默认设备为 CPU，GPU 不是运行基础检索的必要条件。具备兼容的 NVIDIA 驱动及 CUDA 版 PyTorch 时可增加 `--device cuda`；大型模型和正式批量评估更适合 GPU。

## 3. Colab 或已有线上实验室

Colab 可以使用与本机相同的代码，在单元格中执行：

```python
!git clone https://github.com/jerryluo0517-cyber/CS5489-LanCE-Retrieval.git
%cd /content/CS5489-LanCE-Retrieval
!python scripts/setup_project.py --inplace
```

已有专用线上实验室则在已激活的 Python 3.11+ 环境中执行：

```bash
python scripts/setup_project.py --inplace
```

`--inplace` 直接安装到当前解释器，不再创建虚拟环境；检查项目和生成的配置与本机模式相同。
需要 GPU 时，先在运行时设置中选择 GPU，再执行配置脚本，设备会自动检测。

准备好图片和 YAML 清单后，在 `configs/local.yaml` 中配置真实路径。Colab 运行示例：

```python
!python -m clip_retrieval --config configs/local.yaml --task retrieval
```

Colab 的 `/content` 是临时存储，需要持久保存的数据与结果应放在挂载的 Drive 或其他持久目录，并修改本地配置。无论本机还是 Colab，正式实验都应使用同一数据清单、权重、预处理和指标规则；`run.json` 记录实际设备和软件版本。

## 4. Winoground 与外部模型

- Winoground：需要自己的 Hugging Face 数据访问授权。完成数据条款确认和登录后，可运行 `python3 scripts/setup_project.py --download-winoground`；导出图片及本地 JSONL 后再评估。支持完整 400 组或明确报告的子集。
- CLIPS/CLIC-CLIPS：除权重外还需要官方 `clips` tokenizer 模块；不静默回退为普通 CLIP tokenizer。
- 本地 checkpoint：模型架构、预处理与 tokenizer 必须与训练设置匹配，加载时严格检查权重。

相关命令及配置见 [统一评估说明](EVALUATION.md)。先确认基础 CLIP 可用，再增加外部模型，便于定位问题。

## 5. 为什么 8 条样本不能支持性能结论

仓库的本地验证是 8 张同领域图片、每图一条描述。这个规模适合检查模型能否加载、排序是否正确、指标是否计算成功。

- 对每个方向的 8 个查询，单个查询对错会改变 R@1 **12.5 个百分点**。
- 只有 8 个候选，R@10 覆盖所有候选，必然为 100%，不能体现区分能力。
- 图片集中在甜点领域、描述人工选取，不能代表开放场景的检索表现。
- 在同一小样本上重复运行不会补足数据的多样性。

因此，87.5% 的示例 R@1 只能作为流程检查结果，不能写成正式基线成绩，也不能用于证明某种微调更好。

## 6. 建议的数据规模与评估步骤

| 阶段 | 建议规模 | 用途 |
|---|---|---|
| 实现检查 | 8–20 张真实图片 | 快速检查路径、编码、排序与导出 |
| 开发验证 | 固定 100–500 张验证图片及其全部 caption | 排查多 caption 规则、显存与运行速度；不是最终成绩 |
| 正式检索 | 从选定公开协议中固定约 1,000 张测试图片及其对应 caption，例如每图 5 条时为 5,000 条 | 统一候选池，比较模型，报告正式指标 |
| 组合性 | 完整 400 组 Winoground | Text/Image/Group 与逐组错误分析 |

检索数据建议优先 Flickr30K。它包含 31,783 张图片和 158,915 条 caption，数据访问和使用说明见 [数据集作者页面](https://shannon.cs.illinois.edu/DenotationGraph/)。具体划分应记录清单来源，使用所选文献协议，不能把不同划分或候选池的数字直接比较。

训练、验证、测试按图片 ID 分开，同图 caption 不跨划分。开发用 validation，最终比较用独立 test。不要从测试集反复挑出“表现好的”子集，也不要把开发中反复使用的小集合称为未见测试集。

对所有模型使用同一 manifest 与正例规则，分别使用匹配的预处理/tokenizer。保存 `metrics.json`、`run.json` 及逐样本预测。微调实验可报告不同随机种子的波动；评估不确定性时，按图片或完整组重采样，避免把同图 caption 误当独立样本。

当前已有评估器可读取整理后的 YAML 清单；尚无 Flickr30K 专用下载和标注转换工具。接下来应准备正式数据与 manifest，先完成冻结模型的正式评估，再进入微调。

Winoground 的数据规模与定义见 [原论文](https://arxiv.org/html/2204.03162)。目前本地并未完成官方全量评估。
