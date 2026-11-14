# CS5489：基于 CLIP 的自然语言图像检索

> 依据主题 Image Retrieval with Natural Language 与 Course Project Rubric (1)，2026-11-15 更新方案。

系统以预训练 CLIP 公共表示实现图文双向检索，解释对比预训练，并比较轻量适配、关系难负样本和概念特征融合。研究检索性能变化是否伴随组合性评估变化；不预设方法必然提升。

当前实施路线见[项目方案](PROJECT_PLAN_CLIP_WINOGROUND.md)，已确认要求与评分分别见[课程要求](COURSE_REQUIREMENTS.md)和[评分表](COURSE_RUBRIC.md)。原 LanCE 方案及 PDF 保留为历史资料，完整 LanCE/DDO 不是当前主线。

已确认范围：仅以“概念特征融合（受 LanCE 启发）”作为 E4 对照，不完整复现 LanCE；概念融合为本项目设计。

## 项目流程示意

```mermaid
flowchart LR
    A[归档伙伴基线与数据协议] --> B[固定划分与特征缓存]
    B --> C[E1 原始 CLIP]
    B --> D[E2 InfoNCE Adapter]
    D --> E[E3 关系难负样本适配]
    B --> F[E4 概念特征融合]
    D --> G[训练集内 3-fold 调参]
    E --> G
    F --> G
    C --> H[统一独立检索测试与 Winoground]
    G --> H
    H --> I[数据探索与 PCA/KMeans]
    I --> J[结果讨论、系统展示与可复现代码]
```

图示为计划；各项实际完成情况见[项目当前进度](PROJECT_STATUS.md)。

## 当前状态

本地已完成 **CLIP 双向检索 smoke test**，正式数据集和新方法尚待接入：

团队补充（2026-11-15）：伙伴已报告双向检索与 Winoground 指标，待核验模型、数据划分和原始产物，见[伙伴评估结果](PARTNER_RESULTS.md)。下方清单描述本地仓库状态。

- [x] 项目方向、研究问题和实验方案
- [x] 主题与评分要求整理；历史 LanCE 方案 PDF
- [x] Python 包结构、环境脚本和 YAML 配置
- [x] CLIP 双向检索、Recall@1/5/10、Median Rank 和 mAP
- [x] 10 个单元测试、Ruff 检查和格式检查
- [ ] Flickr30K 正式数据管线
- [ ] 特征缓存
- [ ] Flickr30K E1 正式基线
- [ ] InfoNCE Adapter
- [ ] E3 关系难负样本适配
- [ ] E4 概念特征融合
- [ ] 交叉验证、Winoground 和降维聚类分析
- [ ] 最终报告、代码 ZIP、视频和贡献声明

完整说明见 [项目当前进度](PROJECT_STATUS.md)。

## 最小可运行流程

项目采用 Python 包结构，实验参数集中在 YAML，入口脚本只负责调用模块。

```bash
./scripts/setup_environment.sh
./scripts/run_minimal.sh
```

默认使用 CPU，因为当前本机 PyTorch 环境暂时无法启用 Apple MPS。支持 GPU 的环境可以修改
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

运行测试：

当前本地已有环境为 `.venv-clip`，可直接使用：

```bash
PYTHON_BIN="$PWD/.venv-clip/bin/python" ./scripts/run_minimal.sh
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
mAP。`compute_retrieval_metrics` 也接受相关性矩阵，可直接处理 Flickr30K 一张图对应多条
caption 的 ground truth；`configs/minimal.yaml` 中的 `retrieval.k_values` 控制召回截断值。

## 代码结构

```text
configs/
├── minimal.yaml
└── minimal_pairs.yaml
src/clip_retrieval/
├── config.py
├── data.py
├── device.py
├── encoder.py
├── metrics.py
├── retrieval.py
├── visualization.py
└── minimal.py
scripts/
├── setup_environment.sh
└── run_minimal.sh
tests/
├── test_metrics.py
└── test_retrieval.py
```

代码规范：

- Python 变量、函数和文件名使用英文 `snake_case`；
- 公开函数提供类型标注和简短英文 docstring；
- 数据路径、模型、设备与 batch size 不写死在代码中；
- Notebook 用于探索和展示，可复用的逻辑放在 `src/` 中；
- 输出以小体积 JSON、图片和日志为主，不提交大型数据与权重。

## 项目文档

- [当前项目方案与评分映射](PROJECT_PLAN_CLIP_WINOGROUND.md)
- [历史 LanCE 项目方案](PROJECT_PROPOSAL_LANCE_RETRIEVAL.md)
- [课程提交要求](COURSE_REQUIREMENTS.md)
- [课程评分表](COURSE_RUBRIC.md)
- [最小 CLIP 运行结果](MINIMAL_CLIP_RESULTS.md)
- [当前已完成与未完成](PROJECT_STATUS.md)
- [伙伴评估结果与待核验配置](PARTNER_RESULTS.md)
- [历史 LanCE 方案 PDF](output/pdf/CS5489_LanCE_Retrieval_Project_Proposal_CN.pdf)
- [PDF 生成脚本](tools/build_project_proposal_pdf.py)

## 实验路线

1. 原始 CLIP zero-shot 双向检索。
2. CLIP + InfoNCE Adapter。
3. CLIP + 关系难负样本 Adapter（同结构损失对照）。
4. CLIP + 概念空间相似度融合（新特征与评分对照）。
5. 训练集内 3-fold 调参、独立测试、PCA/KMeans、数据探索与组合性分析。

## 数据与提交说明

- 大型数据集和模型权重不提交到本仓库。
- 数据和特征通过 README 中的链接或预处理脚本获取。
- Colab 中的代码放在 `/content`，数据和结果缓存写入 Google Drive。
- 评分表明确评价展示与代码；具体截止日期、提交格式及视频时长/平台待原始提交说明核验。

