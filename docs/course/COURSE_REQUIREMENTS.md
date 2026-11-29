# CS5489 项目主题与已确认要求

> 更新：2026-11-15；来源：用户在本聊天中提供的老师主题原文与 Course Project Rubric (1)。
>
> 本文件区分主题核心任务、评分要求、本组方法设计和尚未核实的提交规则。评分表另见 `COURSE_RUBRIC.md`。

## 1. 老师主题原文

**[Multi-Modal] Image Retrieval with Natural Language**

> Build a system that searches for images based on natural language descriptions. You main task is to utilize a pre-trained vision-language common representation (feature) space for cross-modal retrieval, i.e., using language to retrieve image or use image to retrieve language. Note, you are not asked to train a foundation model from scratch by yourself. Instead, you should analyze the concept of contrastive pre-training and explain how it works. Then, you can choose to finetune your model on some specific or challenging datasets such as winoground to improve the performance.

原文链接：[CLIP](https://arxiv.org/pdf/2103.00020)、[Winoground](https://arxiv.org/pdf/2204.03162)。页面尾注为 “This topic is closed for comments.”，不涉及实验要求。

## 2. 原文明示的核心任务

- 构建基于自然语言描述的图像检索系统。
- 使用预训练视觉语言模型的公共特征空间进行跨模态检索。
- 主题说明涵盖文本检索图像和图像检索文本；本组已实现双向流程并计划保留，原文使用的是 “or”，不据此断言两向都是独立硬性条款。
- 分析并解释对比预训练如何工作；本组用 CLIP 的图文双编码器、正负样本、归一化相似度、温度和对称对比损失展开说明。
- 不要求从头训练基础模型。

## 3. 老师明确允许的可选扩展

- 可在特定或有挑战性的数据集上微调模型以改善性能。
- Winoground 是原文明确举出的例子，因此可以用于微调；它不是必须只作测试集。
- 原文未要求必须微调、保证提升，或使用 LanCE。

## 4. 本组实现与评分对应

- 用 Flickr30K 独立测试划分比较原始 CLIP（E0）、文本塔普通微调（E1）与空间关系难负例（E2）。报告另列小规模实验的本地 CLIC-inspired 方法（E3）。
- 在训练子集内按图片做三折交叉验证以选择 E1 学习率，并保留独立测试划分评估所选配置。
- 用 caption 长度分布探索数据，用 K-means 查看检索改进在不同图像簇中的分布，并用 LoRA 和文本特征融合比较不同的特征适配方式。
- 使用 Winoground 评估外部组合性表现，报告 Text、Image 和 Group 分数。

[评分表](COURSE_RUBRIC.md) · [课程报告 Version 1](../experiments/CS5489-G21_Flickr30K_Report_v1.md) · [项目进度](../project/PROJECT_STATUS.md)
