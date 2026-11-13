# CS5489-LanCE-Retrieval

> CS5489 课程项目：基于 LanCE 概念表示的自然语言图像检索

## 项目简介

本项目属于 CS5489 第五方向 **Multimodal Image Retrieval with Natural Language**。系统以 CLIP 的图文公共表示作为检索主干，并研究 LanCE 的概念激活、概念瓶颈和概念擦除能否改善双向图像-文本检索。

## 当前状态

当前完成到 **方案第 4 步的本地 smoke test**：

- [x] 项目方向、研究问题和实验方案
- [x] 课程要求与正式 PDF
- [x] Python 包结构、环境脚本和 YAML 配置
- [x] CLIP 双向检索、Recall@1/5/10、Median Rank 和 mAP
- [x] 10 个单元测试、Ruff 检查和格式检查
- [ ] Flickr30K 正式数据管线
- [ ] 特征缓存
- [ ] Flickr30K E1 正式基线
- [ ] InfoNCE Adapter
- [ ] LanCE 概念词表与概念分支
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

- [完整项目方案](PROJECT_PROPOSAL_LANCE_RETRIEVAL.md)
- [课程提交要求](COURSE_REQUIREMENTS.md)
- [最小 CLIP 运行结果](MINIMAL_CLIP_RESULTS.md)
- [当前已完成与未完成](PROJECT_STATUS.md)
- [正式方案 PDF](output/pdf/CS5489_LanCE_Retrieval_Project_Proposal_CN.pdf)
- [PDF 生成脚本](tools/build_project_proposal_pdf.py)

## 实验路线

1. 原始 CLIP zero-shot 双向检索。
2. CLIP + InfoNCE Adapter。
3. CLIP + LanCE concept residual。
4. LanCE concept erasing / DDO 变体。
5. 特征、降维、聚类和组合性分析。

## 数据与提交说明

- 大型数据集和模型权重不提交到本仓库。
- 数据和特征通过 README 中的链接或预处理脚本获取。
- Colab 中的代码放在 `/content`，数据和结果缓存写入 Google Drive。
- 最终课程提交仍需遵守 Canvas 的 PDF、ZIP、Panopto 视频和贡献声明要求。

