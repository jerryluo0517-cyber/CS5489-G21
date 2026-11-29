# CS5489-G21 项目进度

| 模块 | 已完成内容 | 记录 |
|---|---|---|
| 双向检索 | 文本搜图、图搜描述、多 caption 评分、Top-K 与输出导出 | [快速开始](../QUICKSTART.md) |
| 统一模型加载与评估 | OpenCLIP、Hugging Face 模型、本地 checkpoint、Winoground 逐组分数与运行记录 | [评估文档](../EVALUATION.md) |
| Flickr30K | 独立测试划分上的 E0/E1 对比、集群 E1/E2 难负例对比、三折学习率选择、LoRA、K-means 与文本特征融合 | [实验记录](../experiments/FLICKR30K_REPORT.md) · [复现指南](../experiments/FLICKR30K_REPRODUCTION.md) |
| Winoground | 400 组上的 E0–E2 配对比较、两随机种子的角色互换实验 | [复现指南与结果](../experiments/WINOGROUND_REPRODUCTION.md) |
| 小规模本地实验 | E0–E3 检索和 Winoground 对照，含 CLIC-inspired 训练 | [Version 1 补充实验](../experiments/CS5489-G21_Flickr30K_Report_v1.md#supplementary-small-scale-local-experiments) |

Flickr30K 正式检索在 1,000 张独立测试图和 5,000 条描述上评估。安装验证另有 [8 图流程检查](../experiments/MINIMAL_CLIP_RESULTS.md)。

[课程报告 Version 1](../experiments/CS5489-G21_Flickr30K_Report_v1.md)
