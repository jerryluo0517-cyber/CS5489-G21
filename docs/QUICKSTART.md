# 新环境安装与正式评估准备

项目提供冻结模型的加载、检索、Winoground 评分和实验记录。图片、数据集与大型权重不随 Git 仓库分发。

## 1. 安装

本地 Linux/macOS 使用 Python 3.11 或更新版本，建议 Python 3.12。首次模型加载需要联网获取预训练权重；也可以配置已有的本地完整编码器 checkpoint。

```bash
git clone https://github.com/jerryluo0517-cyber/CS5489-LanCE-Retrieval.git
cd CS5489-LanCE-Retrieval
./scripts/setup_environment.sh --dev
.venv/bin/python -m pytest -q
```

安装脚本创建 `.venv` 并安装依赖、可编辑项目及测试工具。自动测试不下载大型模型，也不要求本机有课程图片或官方 Winoground；使用的替身模型和合成数据仅检查实现。

Windows 可在 WSL 中执行 Bash 脚本，或按以下方式使用 Python 虚拟环境，在激活环境后运行 Python 模块入口：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

Windows/WSL/CUDA 未在本仓库当前机器上逐一验证，具体环境问题应根据报错排查。本地实际验证使用 macOS、Python 3.12 与 CPU。

## 2. 准备检索图片与描述

默认 `configs/minimal.yaml` 的图片路径是课程目录 `../Lecture7/Lecture7/data/dessert`，不包含在仓库中。新机器不能仅凭克隆仓库就运行这个默认示例。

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

## 3. Colab

先选择所需的运行时，再在 Colab 单元中执行：

```python
!git clone https://github.com/jerryluo0517-cyber/CS5489-LanCE-Retrieval.git
%cd /content/CS5489-LanCE-Retrieval
!./scripts/setup_environment.sh --inplace --dev
!python -m pytest -q
```

将自己的图片与清单放在 Colab 或挂载的 Drive，随后覆盖真实路径。例如：

```python
!python -m clip_retrieval --images-root /content/data/images --manifest /content/data/pairs.yaml --output-dir /content/output/clip --device cuda
```

`/content/data/images` 和 `pairs.yaml` 必须先准备好；不由以上命令自动创建。首次下载模型需要网络，长任务应将结果另存至持久存储。

## 4. Winoground 与外部模型

- Winoground：需要自己的 Hugging Face 数据访问授权，导出图片及本地 JSONL 后评估。支持完整 400 组或明确报告的子集。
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
