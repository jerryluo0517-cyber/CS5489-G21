# CS5489-G21：基于 CLIP 的自然语言图像检索

本项目使用预训练 CLIP 将图像和自然语言描述映射到同一特征空间，通过余弦相似度实现双向检索。Flickr30K 实验比较了原始 CLIP 和冻结图像编码器、微调文本编码器后的模型。

[报告摘要](docs/experiments/FLICKR30K_REPORT.md#报告摘要) · [完整实验记录](docs/experiments/FLICKR30K_REPORT.md) · [最新英文课程报告（Markdown）](docs/experiments/CS5489-G21_Flickr30K_Report.md) · [Flickr30K 复现指南](docs/experiments/FLICKR30K_REPRODUCTION.md)

## 仓库导航

| 分类 | 入口 |
|---|---|
| 安装和评估 | [快速开始](docs/QUICKSTART.md) · [评估配置与命令](docs/EVALUATION.md) |
| 课程资料 | [项目要求](docs/course/COURSE_REQUIREMENTS.md) · [评分表](docs/course/COURSE_RUBRIC.md) |
| 项目资料 | [当前进度](docs/project/PROJECT_STATUS.md) · [CLIP 优化说明](docs/project/CLIP_OPTIMIZATION_GUIDE.md) |
| 实验记录 | [Flickr30K 实验与原始指标](docs/experiments/) · [8 图流程验证](docs/experiments/MINIMAL_CLIP_RESULTS.md) |
| 代码 | [检索实现](src/clip_retrieval/) · [运行脚本](scripts/) · [配置](configs/) · [测试](tests/) |
| 报告和示例输出 | [报告配图](output/pdf/) · [8 图输出](output/minimal_clip/) |
| 历史资料 | [早期方案与旧课程记录](docs/archive/) |

## 功能

- 支持自定义英文描述搜索图片。
- 支持图像与文本双向检索。
- 支持一张图片对应多条 caption，每张图片只编码一次。
- 计算 Recall@1/5/10、Median Rank 和 mAP。
- 导出检索排名、相似度分数和结果可视化。
- 使用 YAML 配置模型、数据路径、设备和评估参数。
- 支持 OpenCLIP、HF 模型和严格加载本地 checkpoint；CLIPS 使用官方分词器。
- 统一计算 Winoground Text、Image、Group，保存逐组四个相似度。
- 为每次评估保存配置、manifest 指纹、权重信息和运行环境。

## 检索流程

```mermaid
flowchart LR
    A[图片与描述清单] --> B[图片去重与 caption 对应关系]
    B --> C[冻结 CLIP 图像编码器]
    B --> D[冻结 CLIP 文本编码器]
    C --> E[L2 归一化与余弦相似度]
    D --> E
    E --> F[双向 Top-K 排序]
    F --> G[检索指标]
    F --> H[JSON 与图片结果]
```

## 一键配置

支持在个人电脑或 Colab 上运行。

**个人电脑**：先安装 Python 3.11+（建议 3.12）与 Git，然后执行：

```bash
git clone https://github.com/jerryluo0517-cyber/CS5489-G21.git
cd CS5489-G21
python3 scripts/setup_project.py
```

Windows 在项目目录使用 `py -3.12 scripts/setup_project.py`。

**Colab**：在笔记本单元格执行：

```python
!git clone https://github.com/jerryluo0517-cyber/CS5489-G21.git
%cd /content/CS5489-G21
!python scripts/setup_project.py --inplace
```

本机模式创建 `.venv`；`--inplace` 安装到 Colab 当前运行时。两种模式生成相同格式的
本地配置并执行相同检查，后续使用相同的评估参数。


脚本安装依赖与测试工具、生成 `configs/local.yaml`，并执行测试、
依赖检查及设备检测。设备默认自动选择 CUDA、Apple MPS 或 CPU。
本地配置和 `.local/setup.json` 环境报告不纳入 Git；重复运行保留已编辑的配置。

已有图片与 YAML 清单时，可在第一次配置时一起指定：

```bash
python3 scripts/setup_project.py \
  --images-root /path/to/images \
  --manifest /path/to/pairs.yaml
```

没有提供数据时，脚本创建数据目录并提示补齐路径，不生成虚假测试样本。环境配置完成不等于
正式数据集已经下载。模型权重在首次评估时下载，也可加 `--download-model` 提前准备。

配置好真实数据后，使用本地配置运行：

```bash
.venv/bin/python -m clip_retrieval --config configs/local.yaml --task retrieval
```

Windows 使用 `.venv\Scripts\python.exe`；Colab 使用 `!python -m clip_retrieval --config configs/local.yaml --task retrieval`。也可使用
`./scripts/run_minimal.sh --config configs/local.yaml`。
更换数据路径或设备并重新生成配置时加 `--overwrite-config`；使用
`python3 scripts/setup_project.py --check` 仅检查已有环境与数据，不安装或改动配置。
完整参数与数据准备步骤见[安装与数据准备](docs/QUICKSTART.md)。

输入额外的英文描述搜索图片：

```bash
.venv/bin/python -m clip_retrieval --config configs/local.yaml \
  --query "a strawberry sundae with whipped cream in a glass"
```

本地配置的结果保存在 `output/local/retrieval/`（原始示例配置为 `output/minimal_clip/`）：

- `metrics.json`：清单中已标注图文对的双向指标。
- `run.json`：模型、配置、数据清单指纹、设备与代码版本。
- `rankings.json`：双向 Top-K 图片路径、caption 和余弦分数。
- `retrieval_grid.jpg`：清单中前几条 caption 的检索结果。
- `query_results.json` 和 `query_grid.jpg`：指定 `--query` 时生成。额外查询没有标注，
  不参与 Recall、mAP 等指标计算。

可以用 `--output-dir output/my_run` 保存到独立目录。

数据清单使用 YAML；同一路径出现多次表示一图多 caption：

```yaml
pairs:
  - image: examples/dog.jpg
    caption: a dog running on grass
  - image: examples/dog.jpg
    caption: a running dog outdoors
  - image: examples/cat.jpg
    caption: a cat sitting on a chair
```

路径相对于 `data.images_root`。每张图片只编码一次，所有 caption 按清单顺序保留，
评估时同图 caption 都是正例。自定义数据可用
`./scripts/run_minimal.sh --images-root /path/to/images --manifest /path/to/pairs.yaml`。
默认示例读取课程目录中的 8 张甜点图片，图片路径配置见 `configs/minimal.yaml`。使用自定义数据时，准备图片目录和对应的 YAML 清单。

本地配置默认自动选择设备，可修改 `configs/local.yaml` 中的 `model.device`，或在运行时指定：

```bash
.venv/bin/python -m clip_retrieval --config configs/local.yaml --device cuda
```

已有线上实验室或已激活的专用环境可使用 `python scripts/setup_project.py --inplace`，
在当前解释器中安装依赖，不再创建虚拟环境。

## 统一评估与模型切换

```bash
./scripts/run_minimal.sh --config configs/local.yaml --task retrieval
./scripts/run_minimal.sh --config configs/local.yaml --task winoground
./scripts/run_minimal.sh --config configs/local.yaml --task all
```

Winoground 使用本地图片与 JSONL 清单。`--task all` 共享一个模型实例，两项任务分别保存
`run.json`。模型及数据准备、CLIPS tokenizer、本地 checkpoint 和输出格式见
[统一评估说明](docs/EVALUATION.md)。`configs/clips.yaml` 和 `configs/clic_clips.yaml`
提供外部模型配置示例。

## 测试

一键配置会自动安装测试工具并运行测试。之后可手动复核：

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Windows 使用 `.venv\Scripts\python.exe` 和 `.venv\Scripts\ruff.exe`。

评估指标由 `src/clip_retrieval/metrics.py` 计算，默认报告 Recall@1/5/10、Median Rank 和
mAP。主流程通过图片索引生成相关性矩阵，同一图片对应的多条 caption 均为正例。`configs/minimal.yaml` 中的 `retrieval.k_values` 控制召回截断值。

## 代码结构

```text
configs/
├── minimal.yaml
├── minimal_pairs.yaml
├── evaluate.yaml
├── clips.yaml
└── clic_clips.yaml
src/clip_retrieval/
├── config.py
├── data.py
├── device.py
├── encoder.py
├── metrics.py
├── model_loader.py
├── evaluation.py
├── experiment.py
├── winoground.py
├── export_winoground.py
├── retrieval.py
├── results.py
├── visualization.py
└── minimal.py
scripts/
├── setup_project.py
├── setup_environment.sh
├── prepare_flickr30k.py
├── flickr30k_e1_cv.py
├── flickr30k_lora_pilot.py
├── flickr30k_cluster.py
├── flickr30k_text_fusion.py
├── flickr30k_pca_cv.py
└── run_minimal.sh
tests/
├── test_data.py
├── test_metrics.py
├── test_pipeline.py
├── test_model_loader.py
├── test_winoground.py
├── test_config.py
└── test_retrieval.py
```

阅读顺序建议：`data.py`（图片与 caption 对应关系）→ `model_loader.py`（模型与分词器）→
`encoder.py`（冻结图文编码）→
`retrieval.py`（余弦相似度与排序）→ `metrics.py`（指标）→ `results.py`（导出）。
`minimal.py` 按“读取 → 编码 → 排序 → 评估 → 保存”的顺序串联这些模块。

代码规范：

- Python 变量、函数和文件名使用英文 `snake_case`；
- 公开函数提供类型标注和简短英文 docstring；
- 数据路径、模型、设备与 batch size 不写死在代码中；
- Notebook 用于探索和展示，可复用的逻辑放在 `src/` 中；
- 输出以小体积 JSON、图片和日志为主，不提交大型数据与权重。

## 实验结果

从 OpenAI ViT-B/32 权重出发，在 29,000 张 Flickr30K 训练图上微调文本编码器。按 1,014 张验证图的双向 R@1 之和选出第 3 轮权重，在固定的 1,000 张测试图和 5,000 条描述上评估。

| 检索方向 | 原始 CLIP R@1 / R@5 / R@10 | 微调后 R@1 / R@5 / R@10 |
|---|---:|---:|
| 文本 → 图片 | 59.34% / 84.08% / 90.28% | **68.60%** / 90.20% / 94.86% |
| 图片 → 文本 | 78.50% / 95.00% / 98.30% | **86.70%** / 96.80% / 98.90% |

微调配置、逐查询排名变化及复现步骤见 [Flickr30K 实验报告](docs/experiments/FLICKR30K_REPORT.md)。安装流程中的 8 图示例用于检查检索链路，见 [8 图运行记录](docs/experiments/MINIMAL_CLIP_RESULTS.md)。

## 数据集选择

| 用途 | 数据集 | 适合研究的能力 |
|---|---|---|
| 主训练与检索评估 | [Flickr30K](https://shannon.cs.illinois.edu/DenotationGraph/)、[COCO Captions](https://cocodataset.org/#download) | 通用图文匹配、多 caption 对齐与检索适配 |
| 密集描述训练扩展 | [PixelProse-RedCaps](https://huggingface.co/datasets/tomg-group-umd/pixelprose) | 多正例、细粒度描述及 CLIC-inspired 训练 |
| 关系／属性训练扩展 | [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html) | 关系、属性绑定与区域语义 |
| 组合性评估 | [Winoground](https://huggingface.co/datasets/facebook/winoground)、[SugarCrepe++](https://github.com/Sri-Harsha/scpp)、[ARO](https://github.com/mertyg/vision-language-models-are-bows) | 词序、关系交换、属性与语义改写 |

优先使用一个主训练源并固定独立测试集；挑战性评估集用于检验泛化，不能混入训练后仍当作独立测试。
当前支持整理后的 YAML 图文清单和 Winoground JSONL，其他原始标注／评估协议需适配。
数据获取、处理成本与建议规模见[优化说明的数据集章节](docs/project/CLIP_OPTIMIZATION_GUIDE.md#11-可选择的训练数据与挑战性评估集)。

## 参考资料

- [CLIP 图文检索与组合性优化说明](docs/project/CLIP_OPTIMIZATION_GUIDE.md)
- [CLIP：Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/pdf/2103.00020)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
