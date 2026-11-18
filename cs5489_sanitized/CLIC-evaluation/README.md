# 官方 CLIC 离线评测

Winoground 400 组已完成，Text 41.75%、Image 17.50%、Group 15.25%。

[结果与协议](../project/reports/official_clic_winoground/结果与协议.md)；[配置记录](evaluation_setup.json)。

提交入口：`bash ../CLIC-evaluation/submit.sh`。源码和模型读取自独立下载目录，实验输出写入 `cs5489/project/runs/official_clic_winoground_*`。


Flickr30k 测试也已完成，沿用项目测试清单与 Recall@K 实现。

- [全量结果对比](../project/全量实验对比.md)
- Flickr30k 提交：`bash ../CLIC-evaluation/submit_flickr.sh`
- [同协议独立复算检查](../project/reports/full_comparison/official_flickr_verification.json)
