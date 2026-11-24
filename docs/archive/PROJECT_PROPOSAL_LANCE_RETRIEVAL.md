# CS5489 课程项目方案

## 基于 LanCE 概念表示的自然语言图像检索

> 课程方向：第五方向 Multimodal Image Retrieval with Natural Language  
> 提案日期：2026-11-13  
> 最终截止时间：2026-12-01 23:59（HKT）  
> 开发与实验平台：Google Colab

---

## 0. 填报信息

| 字段 | 内容 |
|---|---|
| 项目组编号 | 待填写 |
| 小组成员 | 待填写 |
| 项目题目 | 基于 LanCE 概念表示的自然语言图像检索 |
| 课程方向 | 第五方向：Image Retrieval with Natural Language |
| 目标平台 | Google Colab |
| 最终提交 | 报告 PDF、代码 ZIP、Panopto 演示视频、小组贡献声明 |

---

## 1. 项目摘要

本项目研究预训练视觉—语言模型在跨模态检索中的概念可解释性和组合性表现。系统以 CLIP 的图文公共表示空间为检索基础，实现文本检索图像和图像检索文本。项目进一步借鉴 LanCE 的概念瓶颈与概念擦除思想，在冻结的 CLIP 视觉特征上构建概念激活与概念适配分支，并比较原始 CLIP、轻量微调 CLIP 和 LanCE 概念增强 CLIP 的检索性能。

本项目不从头训练视觉语言基础模型，而是在 CLIP 特征空间中训练参数量较小的投影层或 Adapter。实验将在 Flickr30K、MSCOCO 检索子集和 Winoground 上比较 Recall@K、mAP、中位排名及组合性表现，并使用 PCA、t-SNE 和 KMeans 分析图像、文本和概念表示的结构及失败模式。

---

## 2. 课程要求映射

| 课程要求 | 本项目对应工作 |
|---|---|
| 使用预训练视觉—语言公共表示 | 使用冻结的 CLIP 图文双编码器 |
| 文本检索图像／图像检索文本 | 双向余弦相似度检索 |
| 分析对比预训练原理 | 解释对称 InfoNCE、温度系数、批内负样本和图文对齐 |
| 在特定或挑战性数据上微调 | 在 Flickr30K/COCO 训练子集上训练轻量投影头或 Adapter |
| 组合性挑战 | 使用 Winoground 评估对象、属性、关系及词序变化 |
| 多种方法比较 | 原始 CLIP、InfoNCE 适配、LanCE 概念增强、概念擦除 |
| 特征表示比较 | CLIP 原始特征、概念激活、融合特征和概念擦除特征 |
| 降维/聚类 | PCA、t-SNE、KMeans |
| 数据可视化与探索 | 图文配对、类别/长度/关系分布、检索案例与失败模式 |
| 有洞察的结果讨论 | 分析提升来源、概念子集差异、组合性失败和计算代价 |

---

## 3. 研究问题

### 主研究问题

**LanCE 的概念表示能否改善 CLIP 的自然语言图像检索，尤其是对属性、关系和组合性描述的理解？**

### 子问题

1. 原始 CLIP 的双向检索能力如何随 caption 长度、对象数量、动作复杂度和关系数量变化？
2. 只训练轻量投影头或 Adapter 的 InfoNCE 微调，能否在有限计算资源下改善检索？
3. 将 CLIP 视觉特征投影到概念空间后，检索是否对颜色、场景、物体、动作和关系更敏感？
4. LanCE 的概念擦除／正交约束是否会去除无关语义，还是也会损失有用信息？
5. 这些方法在 Winoground 的组合性样本上是否有效？
6. 概念增强的收益是否以更大的存储、计算成本或开放域泛化下降为代价？

### 实验假设

1. 原始 CLIP 在全局语义匹配上表现稳定，但在对象与属性错配、关系交换和词序变化上容易失败。
2. 使用对称 InfoNCE 的轻量适配有条件改善域内检索，但可能削弱零样本开放域能力。
3. LanCE 概念表示可以增强部分可解释语义，但不一定在所有 Recall@K 上优于原始 CLIP。
4. 概念增强的收益更可能体现在特定概念子集或失败案例分析中，而不是单一总体指标。

即使概念分支没有取得最高 Recall，分析其适用场景和退化原因仍是有效的实验结果。

---

## 4. 背景与方法依据

### 4.1 CLIP 对比预训练

CLIP 使用独立的图像编码器和文本编码器，将图像和文本映射到同一表示空间。训练时，一个 batch 中正确配对的图像和文本互为正样本，其他配对为负样本。对称 InfoNCE 损失为：

```text
L_img2txt = CE(similarity_matrix / temperature, labels)
L_txt2img = CE(similarity_matrix.T / temperature, labels)
L = (L_img2txt + L_txt2img) / 2
```

其中 `labels = [0, 1, ..., N-1]`，表示第 `i` 个图像与第 `i` 个文本配对。图像和文本特征应先进行 L2 归一化，再计算余弦相似度。

CLIP 的零样本检索依赖预训练阶段形成的图文对齐。它擅长对象和全局场景匹配，但不保证正确区分细粒度属性、空间关系和词序。

### 4.2 LanCE 的核心思想

LanCE 使用概念瓶颈模型将 CLIP 视觉特征映射到人类可理解的概念空间，并引入域描述符正交性（DDO）正则化，以降低领域特定概念对分类决策的影响。

LanCE 的可复用组成部分包括：

- CLIP 图像和文本编码器；
- 由文本 prompt 生成的概念嵌入；
- 图像特征与概念嵌入的相似度，即概念激活；
- 概念瓶颈／低维概念表示；
- 概念正交化与概念擦除思想；
- 概念激活的分析和可视化工具。

LanCE 原本不提供跨模态检索、检索排序和 Recall@K 评价，因此本项目需要新增这些部分。

### 4.3 本项目对 LanCE 的改造

记归一化后的 CLIP 图像特征为 `v_i`，文本特征为 `t_j`，概念嵌入矩阵为 `E`。

```text
v_i = normalize(CLIP_image(image_i))
t_j = normalize(CLIP_text(caption_j))
c_i = v_i E^T
```

- `c_i`：图像 `i` 的概念激活向量。
- `E`：概念 prompt 文本嵌入。

概念适配分支使用一个小型投影网络 `A(.)`：

```text
delta_i = A(c_i)
v'_i = normalize(v_i + lambda * delta_i)
```

文本端使用轻量投影 `B(.)`，确保文本特征与修改后的图像特征位于同一空间：

```text
t'_j = normalize(B(t_j))
```

训练目标使用对称 InfoNCE：

```text
similarity = v' t'^T / temperature
loss = (CE(similarity, labels) + CE(similarity.T, labels)) / 2
```

其中，CLIP 主编码器保持冻结，只训练 `A(.)`、`B(.)` 或更小的残差 Adapter。

---

## 5. 系统设计

### 5.1 基线：原始 CLIP

流程：

1. 使用 CLIP 图像编码器提取图像特征。
2. 使用 CLIP 文本编码器提取 caption 特征。
3. 分别进行 L2 归一化。
4. 计算完整相似度矩阵。
5. 对图像和文本相似度行分别排序。
6. 计算双向 Recall@K、mAP 和中位排名。

该基线不进行任何训练，作为零样本参照。

### 5.2 轻量 InfoNCE 微调

保持 CLIP 编码器冻结，仅训练：

- 图像投影头；
- 文本投影头；
- 可选的可学习温度；
- 可选的 LoRA 或 Adapter。

优点：

- 显存需求低；
- 适合 Colab T4/L4；
- 训练参数少；
- 可比较是否因微调而损失零样本能力。

### 5.3 LanCE 概念增强检索

在原始 CLIP 图像特征中加入概念激活残差：

```text
concept_activation = image_feature @ concept_embeddings.T
concept_residual = MLP(concept_activation)
enhanced_image_feature = normalize(
    image_feature + lambda * concept_residual
)
```

文本端使用独立投影头。通过 InfoNCE 训练概念残差分支和文本投影，使概念语义能够参与图文匹配。

### 5.4 概念擦除／正交变体

借鉴 LanCE 的 DDO 思想，增加一个概念正则项，尝试降低不相关信息或数据集特有概念的干扰。

可选方案：

- 对域描述符概念激活施加正交约束；
- 从视觉特征中减去指定概念方向；
- 对颜色、背景、数据集风格等域概念进行定向消融。

该变体是探索性实验，不应预设一定优于原始 CLIP。报告需要区分整体指标、子集指标和失败案例。

---

## 6. 数据集与数据划分

### 6.1 Flickr30K

用途：

- 轻量微调；
- 双向检索主实验；
- 消融实验与交叉验证。

建议：

- 使用官方训练／验证／测试划分；
- 将官方 validation 用于超参数选择；
- 最终 model 只在 held-out test 上评估一次；
- 在 Colab 时间有限时，可先使用训练集的固定子集完成开发。

### 6.2 MSCOCO Retrieval

用途：

- 验证模型是否可以泛化到更复杂场景；
- 测试领域迁移；
- 分析人物、动作和场景关系。

建议：

- 开发阶段使用固定的 COCO retrieval validation 子集；
- 不把完整 COCO 图片放入最终代码 ZIP；
- 预计算并缓存特征，避免重复编码。

### 6.3 Winoground

用途：

- 零样本组合性测试；
- 对象、属性、关系和词序变化分析；
- 不用于常规超参数调优。

评价：

- Text Score；
- Image Score；
- Group Score；
- 与原始 CLIP 的逐样本比较；
- 成功/失败样本的概念和 caption 差异分析。

### 6.4 交叉验证

为满足课程对训练／验证和参数调优的要求：

1. 从 Flickr30K 训练集构造固定 3-fold 子集。
2. 每一轮用两个 fold 训练，一个 fold 验证。
3. 调节以下参数：
   - 学习率；
   - 温度系数；
   - 概念残差权重 `lambda`；
   - 投影维度；
   - Adapter 是否需要。
4. 选择验证集平均表现最稳定的配置。
5. 只在官方 test split 上报告最终结果。

3-fold 只用于小规模超参数搜索，不要求对完整数据集进行高成本重复训练。

---

## 7. 实验矩阵

| 编号 | 方法 | CLIP 编码器 | 训练部分 | 目的 |
|---|---|---|---|---|
| E1 | CLIP Zero-shot | 冻结 | 无 | 零样本基线 |
| E2 | CLIP + InfoNCE Adapter | 冻结 | 双端投影/Adapter | 轻量跨模态微调 |
| E3 | CLIP + LanCE 概念残差 | 冻结 | 概念分支 + 文本投影 | 测试概念增强 |
| E4 | LanCE 概念擦除/DDO 变体 | 冻结 | 概念分支 + 正则化 | 测试概念干扰抑制 |
| E5 | 特征融合消融 | 冻结 | 单一变量 | 比较不同特征表示 |

### 7.1 特征表示比较

至少比较以下三类：

1. 原始 CLIP 图像／文本特征；
2. CLIP + InfoNCE Adapter 特征；
3. CLIP + LanCE 概念激活或概念融合特征。

可选扩展：

- CLIP ViT-B/32 与 ViT-L/14；
- 图像特征与文本特征分别进行 PCA 白化；
- 是否对特征做 L2 归一化；
- 是否加入难负样本。

### 7.2 超参数消融

- 概念残差权重：例如 `0.1, 0.3, 0.5`；
- 温度：例如 `0.05, 0.07, 0.1`；
- 投影维度：例如 `256, 512`；
- 概念数量：小型通用概念词表与扩展词表；
- 是否训练文本端投影；
- 是否加入 DDO/正交正则。

---

## 8. 评价指标

### 8.1 标准检索指标

- 文本检索图像：
  - Recall@1；
  - Recall@5；
  - Recall@10；
  - Median Rank；
- 图像检索文本：
  - Recall@1；
  - Recall@5；
  - Recall@10；
  - Median Rank；
- 总体 mAP。

### 8.2 组合性指标

- Winoground Text Score；
- Winoground Image Score；
- Winoground Group Score；
- 按 caption 变化类型分析成功率。

### 8.3 可解释性指标

- 概念激活与对象／属性／关系的对应关系；
- 检索成功和失败样本的概念差异；
- 移除或擦除概念后 Recall@K 的变化；
- 不同概念对图文相似度的贡献。

### 8.4 效率指标

- 特征维度；
- 额外参数量；
- 训练时间；
- 编码和检索延迟；
- 特征存储大小；
- 在 Colab GPU 上的峰值显存。

---

## 9. 降维、聚类与数据探索

### 9.1 数据探索

- 数据集规模与训练/验证/测试分布；
- caption 长度分布；
- 名词、动词、形容词和关系词数量；
- 单对象、多对象及复杂关系样本比例；
- 图像分辨率和长宽比分布；
- 重复 caption 或近似图像；
- 随机样本图文展示。

### 9.2 PCA

对以下特征进行 PCA：

- 原始 CLIP 图像特征；
- 原始 CLIP 文本特征；
- 概念激活；
- 概念增强特征；
- 检索错误样本特征。

报告：

- 前若干主成分累计解释方差；
- 二维 PCA 图；
- 图像和文本是否在相同区域形成对应结构；
- 概念增强前后分布是否发生明显变化。

### 9.3 t-SNE

对验证集图像和文本子集绘制 t-SNE，并按以下标签着色：

- 场景／对象类别；
- caption 长度；
- 对象数量；
- 是否包含人物；
- 是否正确检索；
- Winoground 成功/失败。

### 9.4 KMeans

在 PCA 空间中进行 KMeans：

- 图像聚类；
- 文本聚类；
- 概念激活聚类；
- 比较搜索簇和文本簇的关系；
- 使用 NMI、purity 或人工案例分析解释簇的含义；
- 检查错误检索是否集中在某些语义簇。

---

## 10. Colab 实施方案

### 10.1 硬件策略

| Colab 环境 | 实施范围 |
|---|---|
| T4 约 16 GB | ViT-B/32，冻结编码器，双端小投影，混合精度 |
| L4 等更大显存 | ViT-L/14，较大 batch，更多 Adapter 消融 |
| CPU runtime | 只做数据检查、结果分析，不训练 |

本项目不以全参数微调 CLIP 为目标。

### 10.2 存储策略

代码：

```text
/content/CS5489_Project/
```

持久化：

```text
/content/drive/MyDrive/CS5489_Project/
├── data/
├── features/
├── checkpoints/
├── outputs/
└── code_backup/
```

不将数据集和大权重提交到课程代码 ZIP。

### 10.3 Notebook 工作流

```text
notebooks/
├── 00_colab_setup.ipynb
├── 01_data_exploration.ipynb
├── 02_extract_clip_features.ipynb
├── 03_retrieval_baseline.ipynb
├── 04_train_adapter.ipynb
├── 05_train_lance_branch.ipynb
├── 06_cross_validation.ipynb
├── 07_winoground_eval.ipynb
└── 08_visualization_analysis.ipynb
```

每个阶段将特征、配置和指标保存到 Drive，避免 Colab 运行时重置导致重复计算。

### 10.4 运行原则

- 固定并记录随机种子；
- 所有配置保存为 YAML/JSON；
- 特征保存为 `.npy` 或 `.pt`；
- 混合精度训练；
- 只保存最佳 checkpoint 和必要日志；
- 每轮实验记录 GPU 型号、时间、显存和依赖版本；
- 先下载 1%-5% 数据验证流程，再扩展到完整子集。

---

## 11. 预期结果

### 预期结果 A：概念表示改善检索

- LanCE 概念增强在属性、场景和关系样本上提高 Recall@K；
- 概念激活帮助解释成功检索；
- 报告哪些概念最重要以及收益来自哪些样本。

### 预期结果 B：概念表示没有改善总体指标

- 分析在哪些子集改善、哪些子集退化；
- 解释附加概念约束是否造成信息瓶颈；
- 比较 Winoground 组合性失败和域内检索变化；
- 将负面结果作为对概念表示适用边界的实证分析。

### 预期结果 C：轻量微调改善域内但损害零样本

- 比较 Flickr30K/COCO 域内收益和 Winoground 零样本变化；
- 分析适配器过拟合和参数效率；
- 讨论域内检索与开放域组合性之间的权衡。

---

## 12. 交付物

### 报告

1. 任务定义和背景；
2. CLIP 与对比预训练分析；
3. LanCE 原理和检索化改造；
4. 数据集与预处理；
5. 系统架构；
6. 损失函数；
7. 实验设置；
8. 定量结果与消融；
9. 降维、聚类和数据可视化；
10. Winoground 组合性失败分析；
11. 方法局限和结论。

### 代码

```text
ProjectGroup_[组号]_Code/
├── README.md
├── requirements.txt
├── configs/
├── notebooks/
├── src/
│   ├── data/
│   ├── encoders/
│   ├── retrieval/
│   ├── losses/
│   ├── lance_concepts/
│   ├── evaluation/
│   └── visualization/
├── scripts/
└── results/
```

README 必须包括：

- 数据集准确 URL 和版本；
- 图片、标注和 Winoground 数据放置方式；
- 数据预处理命令；
- 特征缓存方式；
- 训练和评估命令；
- 预训练权重下载地址；
- 报告中每个结果对应的配置；
- Colab 环境说明。

### 视频

5 分钟内展示：

1. 研究问题；
2. CLIP 和 LanCE 的关系；
3. 系统架构；
4. 双向检索演示；
5. 主要定量比较；
6. PCA/t-SNE/聚类结果；
7. Winoground 典型案例；
8. 结论和局限。

---

## 13. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| LanCE 原本没有检索入口 | 不能直接运行 | 新建 CLIP 检索模块，仅复用概念表示思想 |
| 概念词表与检索数据不匹配 | 概念激活缺乏意义 | 构造通用概念集，并在 Flickr30K 子集上校验 |
| 概念增强未提高 Recall | 项目缺少正向结果 | 做分项、分概念、组合性和失败案例分析 |
| Colab 运行时断开 | 丢失训练进度 | checkpoint 和特征定期写 Drive |
| T4 显存或速度不足 | ViT-L/14 难以训练 | 主实验使用 ViT-B/32，ViT-L/14 仅推理 |
| 数据集过大 | 下载和存储耗时 | 使用官方 validation/test 和固定训练子集 |
| LanCE 仓库无明确许可证 | 代码再分发风险 | 联系作者确认；或只复现论文思想并自行实现 |
| Winoground 分数低 | 模型效果不理想 | 将组合性失败模式作为核心分析对象 |
| 微调后零样本退化 | 单一指标误判 | 同时报告域内和 Winoground 指标 |

---

## 14. 时间计划

| 日期 | 阶段 | 产出 |
|---|---|---|
| 11/13–11/14 | 确认选题与提交方案 | 项目提案、分工和目录 |
| 11/15–11/16 | Colab 与数据 | CLIP 环境、Flickr30K/COCO 子集、数据探索 |
| 11/17–11/18 | 基线 | 双向检索、Recall@K、随机案例 |
| 11/19–11/20 | 特征缓存 | 图像/文本特征保存、实验配置模板 |
| 11/21–11/23 | InfoNCE 轻量微调 | Adapter 训练、初步结果 |
| 11/24–11/26 | LanCE 概念分支 | 概念激活、融合表示、消融 |
| 11/26–11/27 | 组合性测试 | Winoground 指标与失败分析 |
| 11/27–11/28 | 降维与聚类 | PCA、t-SNE、KMeans、数据图表 |
| 11/28–11/29 | 交叉验证与最终评估 | 最终 test 结果、报告初稿 |
| 11/29–11/30 | 报告与演示 | PDF、5 分钟视频、代码 ZIP 初版 |
| 11/30–12/01 | 最终复核与提交 | README、复现实验、贡献声明 |

---

## 15. 分工建议

| 角色 | 工作 |
|---|---|
| 数据与基线 | 数据集、预处理、CLIP 特征缓存、检索基线 |
| 模型实验 | Adapter、InfoNCE、LanCE 概念分支和消融 |
| 评估与分析 | Recall@K、Winoground、PCA/t-SNE/KMeans |
| 报告与展示 | 论文阅读、图表、PDF、视频和代码整理 |

成员应共同参与实验设计和结果解释，贡献声明需与完成任务一致。

---

## 16. 最终项目陈述

本项目不是简单运行 LanCE 的分类代码，也不是把 CLIP 当作黑盒后只计算相似度。项目将研究：

> 概念瓶颈和概念擦除思想能否被有效迁移到 CLIP 的跨模态检索中？它们在哪些语义、数据集和组合性条件下有效？其收益与代价是什么？

该问题同时覆盖课程要求的对比预训练分析、双向检索、轻量微调、多方法比较、多特征表示、降维聚类、可视化及结果讨论。

---

## 17. 参考资料

- CLIP: Learning Transferable Visual Models From Natural Language Supervision  
  https://arxiv.org/pdf/2103.00020
- Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality  
  https://arxiv.org/pdf/2204.03162
- LanCE: Explaining Domain Shifts in Language: Concept Erasing for Interpretable Image Classification  
  https://arxiv.org/abs/2503.18483
- LanCE 官方代码  
  https://github.com/joeyz0z/LanCE

