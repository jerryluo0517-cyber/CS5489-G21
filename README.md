# CS5489：基于 CLIP 的自然语言图像检索

本项目使用预训练视觉语言模型将图像和自然语言描述映射到公共特征空间，通过余弦相似度实现文本检索图像和图像检索文本。模型编码器保持冻结，支持检索与 Winoground 组合性评估，结果以指标、JSON 和图片网格展示。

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

## 最小可运行流程

项目采用 Python 包结构，实验参数集中在 YAML。首次使用需准备 Python 3.11+、依赖、模型权重及图片／描述清单，完整步骤见[新环境安装与数据准备](docs/QUICKSTART.md)。默认示例的课程图片不在仓库中，运行前需准备对应图片或覆盖数据路径。

```bash
./scripts/setup_environment.sh
# 按实际数据路径运行
./scripts/run_minimal.sh --images-root /path/to/images --manifest /path/to/pairs.yaml
```

已有环境无需重新安装。脚本依次选择 `.venv`、`.venv-clip`，否则使用当前 PATH 中的
`python3`（适用于安装到运行时的 Colab）；也可用 `PYTHON_BIN` 指定解释器。

输入额外的英文描述搜索图片：

```bash
./scripts/run_minimal.sh --query "a strawberry sundae with whipped cream in a glass"
```

默认结果保存在 `output/minimal_clip/`：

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

默认使用 CPU。支持 GPU 的环境可以修改
[`configs/minimal.yaml`](configs/minimal.yaml) 中的 `model.device`，或运行：

```bash
./scripts/run_minimal.sh --device cuda
```

在 Colab 中不需要创建虚拟环境，可以直接安装到当前运行时：

```bash
./scripts/setup_environment.sh --inplace
./scripts/run_minimal.sh \
  --device cuda \
  --images-root /content/data/dessert
```

## 统一评估与模型切换

```bash
./scripts/run_minimal.sh --config configs/evaluate.yaml --task retrieval
./scripts/run_minimal.sh --config configs/evaluate.yaml --task winoground
./scripts/run_minimal.sh --config configs/evaluate.yaml --task all
```

Winoground 使用本地图片与 JSONL 清单。`--task all` 共享一个模型实例，两项任务分别保存
`run.json`。模型及数据准备、CLIPS tokenizer、本地 checkpoint 和输出格式见
[统一评估说明](docs/EVALUATION.md)。`configs/clips.yaml` 和 `configs/clic_clips.yaml`
提供外部模型配置示例。

## 测试

使用 `.venv-clip` 环境：

```bash
.venv-clip/bin/python -m pytest -q
.venv-clip/bin/ruff check .
.venv-clip/bin/ruff format --check .
```

如果按默认安装脚本新建 `.venv`，使用 `./scripts/setup_environment.sh --dev`
安装测试工具后运行：

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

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
├── setup_environment.sh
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

本地示例包含 8 张图片和 8 条描述，CLIP 模型为 `ViT-B-32-quickgelu`，使用 OpenAI 预训练权重。双向 Recall@1 均为 0.875；该小样本结果用于验证检索流程，不能代表正式数据集表现。8 个候选下 R@10 必然为 100%，R@1 每错一条变化 12.5 个百分点，正式比较应使用固定检索测试集及完整 Winoground。详细指标见 [CLIP 运行结果](MINIMAL_CLIP_RESULTS.md)。

## 参考资料

- [CLIP 图文检索与组合性优化说明](CLIP_OPTIMIZATION_GUIDE.md)
- [CLIP：Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/pdf/2103.00020)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
