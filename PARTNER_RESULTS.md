# 协作伙伴提供的评估结果

> 同步日期：2026-11-15
>
> 来源：用户转述，伙伴按老师给的方案复现。尚未收到代码、配置、日志和逐样本预测；以下为伙伴报告值，本地未复核。

### 可能的复现依据（用户补充，尚未确认）

用户表示伙伴可能基于以下两篇论文复现：

- [CLIP：Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/pdf/2103.00020)：提供图文双编码器及相似度匹配方法，附录 E.1 / Table 13 包含 Flickr30k 和 MSCOCO 双向检索评估。
- [Winoground：Probing Vision and Language Models for Visio-Linguistic Compositionality](https://arxiv.org/html/2204.03162)：提供组合性评估数据、Text/Image/Group 指标，并报告 CLIP 基线。

据此，当前工作假设为“CLIP 检索与 Winoground 评估复现”，仍需代码确认。论文链接不能确定伙伴实际使用的模型版本、数据划分、候选池或微调设置，也不能证明已实现 LanCE。LanCE 保留为项目方案中的后续方法扩展。

## 1. 双向检索

| 检索方向 | R@1 | R@5 | R@10 |
|---|---:|---:|---:|
| 文本 → 图片 | 59.34% | 84.08% | 90.28% |
| 图片 → 文本 | 78.50% | 95.00% | 98.30% |

数据集、划分、候选池大小、每图 caption 数、模型及权重均待确认。
当前不能将该结果直接指定为 Flickr30K E1，也不能与本地 8 张图片的 smoke test 比较提升幅度。

## 2. Winoground

| 指标 | 伙伴报告值 |
|---|---:|
| Text score | 31.25% |
| Image score | 11.00% |
| Group score | 8.75% |

原论文 Table 3 中 CLIP ViT-B/32 的对应结果为 30.75%、10.50%、8.00%。伙伴结果在数值上接近该参考，但模型及协议尚未确认，不能据此宣称复现完全一致或方法改进。

Winoground 的 Text score 要求一组内两张图片都选对 caption；Image score 要求两条 caption 都选对图片；Group score 要求上述条件同时满足。它们与常规检索 R@1 的候选集合和判定方式不同。

官方数据集有 400 组。若伙伴使用完整 400 组，三个得分分别对应 125、44、35 组通过；这是按报告值推算，实际样本数仍待确认。官方随机分数参考为 Text 25%、Image 25%、Group 16.67%；低分本身不能证明实现错误，也不能证明实现正确。

参考：[Winoground 原论文 §3.2 与 Table 3](https://arxiv.org/html/2204.03162)、[官方数据说明与随机分数推导](https://huggingface.co/datasets/facebook/winoground/blob/main/README.md)。

## 3. 需要归档的信息

- 模型架构、预训练权重、是否微调；两组评估是否使用同一 checkpoint。
- 检索数据集名称、版本、split、图片数与 caption 数、候选池及多 caption 正例处理。
- Winoground 实际评估组数、是否跳过样本、四个图文分数与严格比较逻辑。
- 运行代码版本、命令、配置、依赖环境和原始结果文件。
- 后续实验应使用同一检索协议；Winoground 作为评估集，不用于选择超参数。

## 4. 对当前进度的影响

团队已有伙伴报告的检索与 Winoground 数值，下一步优先接收并核验已有实验产物，再决定是否补跑。本地仓库目前仍只有小样本 CLIP 检索实现，没有伙伴评估代码。Adapter、LanCE、消融与课程分析没有新增完成证据。
