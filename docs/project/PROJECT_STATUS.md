# CS5489-G21 项目进度

已完成 Flickr30K 全量微调、独立测试、共享 PCA 三折交叉验证及英文报告。主分支的评估入口已复核两套权重的测试指标。 [Flickr30K 实验报告](../experiments/FLICKR30K_REPORT.md)

## 1. 完成情况

| 模块 | 状态 | 验证范围 |
|---|---|---|
| 基础 CLIP 双向检索 | 已完成 | 本地 8 图 CPU 实际推理 |
| 多 caption 正例评估、Top-K、文本查询 | 已完成 | 单元／主流程测试及实际检索 |
| 统一任务入口 | 已完成 | retrieval、winoground、all；all 共用一个模型实例 |
| OpenCLIP／HF 模型加载 | 已实现 | OpenAI CLIP 实际加载；外部 HF 分支测试 |
| 本地 checkpoint | 已实现 | 严格匹配、常见包装与前缀、safetensors、权重指纹测试 |
| CLIPS／CLIC-CLIPS 配置及专用 tokenizer | 已实现接口 | 替身模型测试；真实大型权重尚未下载验证 |
| Winoground 三项指标 | 已实现 | 严格比较、轴方向、平分失败、批处理与逐组分数测试 |
| Winoground 本地清单／HF 导出工具 | 已实现 | 本地清单和离线替身导出测试；官方数据尚未取得 |
| 统一实验记录 | 已完成 | run.json、manifest SHA-256、模型与环境信息、实际覆盖路径 |
| Flickr30K 独立测试 | 已完成 | 1,000 张图、5,000 条描述，两个模型共用候选池 |
| Flickr30K 文本编码器微调 | 已完成 | 通过实验分支脚本训练 3 轮，按独立验证划分选权重 |
| 本地 Gradio 双向检索 | 已验证 | 原始 CLIP 支持文字搜图和上传图片搜描述 |

主分支提供模型加载、冻结特征提取和评估。训练使用 [实验分支的微调脚本](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project/train_plain.py)。

## 2. 评估代码

- `model_loader.py`：集中管理模型、评估图像预处理与 tokenizer，支持本地完整编码器 checkpoint。
- `encoder.py`：统一图文编码，所有模型保持 `eval` 和冻结状态。
- `evaluation.py`：独立计算双向检索与 Winoground 指标，便于测试与复用。
- `winoground.py`：读取完整组 JSONL，保存每组 2×2 分数和三项通过标记；缺失或无效数据不静默跳过。
- `experiment.py`：保存实际输入路径、manifest 指纹、模型／tokenizer 配置、上下文长度、设备、Git 和依赖版本。
- `minimal.py`：保留原有检索入口，增加 `--task retrieval|winoground|all`。
- `export_winoground.py`：在用户具备数据访问权限时导出图片和本地清单；评估本身不依赖在线下载。
- `configs/evaluate.yaml`、`clips.yaml`、`clic_clips.yaml`：统一任务和模型对照配置。
- [评估使用说明](../EVALUATION.md)：模型切换、本地权重、数据准备、命令及输出格式。

CLIPS tokenizer 通过官方 `clips` 模块提供。依赖缺失直接报错，不静默改用普通 CLIP tokenizer。

## 3. 本机验证

- Flickr30K 文本搜图 R@1 从 59.34% 升至 68.60%。图片搜描述 R@1 从 78.50% 升至 86.70%。
- 三个 Flickr30K 划分的图片 ID 互斥。测试清单指纹与历史集群记录一致。
- 用统一评估入口回载最佳 E1 checkpoint，六项 Flickr30K 测试指标与实验分支一致。
- 已归档数据版本、清单指纹、训练设置和指标。 [机器可读结果](../experiments/flickr30k_results.json)

### 前期流程验证

- 49 个自动测试通过（包括新的一键配置流程测试）。
- Ruff 静态检查与格式检查通过。
- 原始 OpenAI `ViT-B-32-quickgelu` 使用缓存权重，在 CPU 实际运行统一 `--task all` 入口。
- 检索使用原有 8 图样例，双向指标与原产物一致；额外文本查询仍正确命中目标图片。
- 两组由本地样例构造的人工组跑通 Winoground 端到端评分与逐组导出，仅验证管线，不属于官方 Winoground 样本。
- 本次实际验证产物位于 `output/unified_eval_fixture/`，默认不提交；原有跟踪的 smoke-test 产物保持不变。

### 8 图检索结果

| 方向 | Recall@1 | Recall@5 | Recall@10 | Median Rank | mAP |
|---|---:|---:|---:|---:|---:|
| 文本→图像 | 0.875 | 1.000 | 1.000 | 1.0 | 0.917 |
| 图像→文本 | 0.875 | 1.000 | 1.000 | 1.0 | 0.938 |

该小样本用于流程验证。Flickr30K 的正式结果使用独立的 1,000 图候选库。

### 本机一键配置

- 新增 `scripts/setup_project.py`：检查 Python、创建／复用虚拟环境、安装依赖、生成本地配置、自动测试和环境／数据就绪检查。
- 支持本机和 Colab／线上实验室；本机创建虚拟环境，Colab／已有专用环境可选 inplace 模式，使用相同评估代码。
- 默认保留用户编辑的配置，覆盖需显式参数；本地配置与环境报告不提交 Git。
- 已在现有本机环境实际运行只检查模式；新环境安装流程和保护规则通过离线测试。没有为验证脚本而重新下载大型依赖或正式数据。

## 4. 实验覆盖范围

本机微调使用固定的训练、验证和测试划分及一个随机种子。共享 PCA 在训练子集上以三折交叉验证选维，再使用同一独立测试划分检验。难负例对照来自历史集群实验。 [PCA 原始指标](../experiments/flickr30k_pca_cv_results.json) · [早期研究方案](../archive/PROJECT_PLAN_CLIP_WINOGROUND.md)
