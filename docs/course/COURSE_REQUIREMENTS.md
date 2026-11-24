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

## 4. 评分表补充与本组设计

- 沿用 CLIP 双向检索代码，归档伙伴实验，展示自然语言查询和 Top-K 图片结果。
- 为充分覆盖评分项，建议比较 E1 原始 CLIP、E2 InfoNCE Adapter、E3 关系难负样本适配、E4 概念特征融合；实验数量及具体方法是本组选择。
- 评分表明确评价方法多样性、不同特征、新方法和新特征；新方法满档要求超过一种，其“新”的范围未定义，不能保证这些设计自动取得满分。
- 实验设置满分档要求训练/验证与交叉验证调参。本组计划在训练数据内按 image ID 进行 3-fold，另保留独立最终测试；3-fold 的折数是本组选定。
- 降维/聚类、数据探索、方法理由、深入报告、结果讨论、图表、展示及代码均有独立分值。计划 PCA + KMeans 与数据探索；t-SNE 不作为必做。
- 默认建议在独立检索训练集微调、用 Winoground 做外部组合性评估；老师也允许 Winoground 微调，但需要独立组级划分。
- LanCE/DDO、额外数据集和多个 backbone 不是指定要求。
- R@1/5/10、Median Rank、mAP 和 Winoground 三项分数为本组建议指标。

## 5. Winoground 微调的评估边界

若使用完整 Winoground 作外部评估，不用其中样本训练或调参。

若选择在 Winoground 上微调：先按完整组固定 train/validation/test manifest，一组两张图片、两条 caption 不拆开；检查跨划分重复样本。使用 train 训练、validation 调参，只在 held-out test 比较原始 CLIP 与微调模型，报告组数、样本清单及随机种子。不能把训练组混入最终测试得分，也不能把该子集分数直接视作原论文完整 400 组的同协议结果。若伙伴已在全部 400 组上训练，必须披露这一点，不能把从这些训练组中抽出的样本称为该模型的独立测试集。

## 6. 尚未由已提供材料确认的事项

用户已经提供详细评分表，已整理到 [COURSE_RUBRIC.md](COURSE_RUBRIC.md)，原先“没有评分依据”的状态已更新。

截止日期、报告格式、视频时长/平台、代码包命名和贡献声明细则仍未由本次主题原文及评分表确认。2026-12-01 23:59 HKT、5 分钟 Panopto 等信息来自待核验的[旧课程记录](../archive/COURSE_REQUIREMENTS_LEGACY.md)。旧评分表的总分分布与本次提供的一致，但旧文档将具体方法写入评分项的部分仍是原方案映射，不是教师指定方法。

执行进度见[项目状态](../project/PROJECT_STATUS.md)，早期路线见 [CLIP 与 Winoground 研究方案](../archive/PROJECT_PLAN_CLIP_WINOGROUND.md)。
