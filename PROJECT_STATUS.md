# 项目当前进度

> 更新：2026-11-15
>
> 当前阶段：冻结模型的统一加载与评估接口已实现；正式数据集评估与训练待开展。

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
| 训练、微调、交叉验证 | 未实现 | 下一阶段 |

当前实现是冻结模型推理与评估。支持加载外部已有权重，不代表已在本项目完成这些模型的训练。

## 2. 本轮代码变更

- `model_loader.py`：集中管理模型、评估图像预处理与 tokenizer，支持本地完整编码器 checkpoint。
- `encoder.py`：统一图文编码，所有模型保持 `eval` 和冻结状态。
- `evaluation.py`：独立计算双向检索与 Winoground 指标，便于测试与复用。
- `winoground.py`：读取完整组 JSONL，保存每组 2×2 分数和三项通过标记；缺失或无效数据不静默跳过。
- `experiment.py`：保存实际输入路径、manifest 指纹、模型／tokenizer 配置、上下文长度、设备、Git 和依赖版本。
- `minimal.py`：保留原有检索入口，增加 `--task retrieval|winoground|all`。
- `export_winoground.py`：在用户具备数据访问权限时导出图片和本地清单；评估本身不依赖在线下载。
- `configs/evaluate.yaml`、`clips.yaml`、`clic_clips.yaml`：统一任务和模型对照配置。
- [评估使用说明](docs/EVALUATION.md)：模型切换、本地权重、数据准备、命令及输出格式。

CLIPS tokenizer 通过官方 `clips` 模块提供。依赖缺失直接报错，不静默改用普通 CLIP tokenizer。

## 3. 本次验证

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

该小样本仅用于流程验证，不是正式数据集结果。官方 Winoground 全量分数和 CLIPS／CLIC-CLIPS 实测分数尚无本地验证结果。

### 本机一键配置

- 新增 `scripts/setup_project.py`：检查 Python、创建／复用虚拟环境、安装依赖、生成本地配置、自动测试和环境／数据就绪检查。
- 支持本机和 Colab／线上实验室；本机创建虚拟环境，Colab／已有专用环境可选 inplace 模式，使用相同评估代码。
- 默认保留用户编辑的配置，覆盖需显式参数；本地配置与环境报告不提交 Git。
- 已在现有本机环境实际运行只检查模式；新环境安装流程和保护规则通过离线测试。没有为验证脚本而重新下载大型依赖或正式数据。

## 4. 下一阶段

### 正式评估

- [ ] 准备并导出官方 Winoground，确认实际组数和数据版本。
- [ ] 统一检索数据集、固定 manifest、候选池与多 caption 规则。
- [ ] 在具备资源的环境评估原始 CLIP、原始 CLIPS 与 CLIPS + CLIC，并核验各自预处理与 tokenizer。
- [ ] 归档每次 run.json、指标及逐样本预测，区分外部权重评估与自有微调结果。
- [ ] 完成 Colab／CUDA 环境验证。

### 训练与优化

- [ ] 单独实现训练模块；评估中的 inference_mode 与 NumPy 排序不用于反向传播。
- [ ] 比较固定基座上的普通对比微调与组合性监督，记录训练层、损失和数据。
- [ ] 实现训练数据内的 3-fold 调参；最终测试数据不参与选择。
- [ ] 根据训练方式设计特征缓存：更新文本编码器时不能复用固定的最终文本向量。
- [ ] 视实验安排增加概念特征融合对照、PCA/KMeans、失败分析与展示。

研究设计见 [项目方案](PROJECT_PLAN_CLIP_WINOGROUND.md) 与 [优化说明](CLIP_OPTIMIZATION_GUIDE.md)。当前不包含 Adapter、LoRA、关系难负样本训练或完整 LanCE/DDO 复现。
