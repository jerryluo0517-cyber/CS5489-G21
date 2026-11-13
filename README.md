# CS5489-LanCE-Retrieval

> CS5489 课程项目：基于 LanCE 概念表示的自然语言图像检索

## 项目简介

本项目属于 CS5489 第五方向 **Multimodal Image Retrieval with Natural Language**。系统以 CLIP 的图文公共表示作为检索主干，并研究 LanCE 的概念激活、概念瓶颈和概念擦除能否改善双向图像-文本检索。

## 当前状态

- [x] 选题与方案
- [x] 课程要求整理
- [x] 正式 PDF
- [x] 最小 CLIP 双向检索 smoke test
- [ ] Flickr30K 子集基线
- [ ] InfoNCE Adapter
- [ ] LanCE 概念分支
- [ ] 交叉验证与最终评估
- [ ] 报告、代码 ZIP 和演示视频

## 最小可运行流程

```bash
python3 -m venv --system-site-packages .venv-clip
.venv-clip/bin/python -m pip install -r requirements-clip.txt

PYTHONPATH=. TORCH_HOME=/tmp/cs5489-torch-cache \
  .venv-clip/bin/python src/minimal_clip_retrieval.py \
  --images-root ../Lecture7/Lecture7/data/dessert \
  --output-dir output/minimal_clip \
  --device cpu
```

如果运行环境支持 Apple Metal，可将 `--device cpu` 改为 `--device mps`。如果在 Colab 上运行，可改为 `--device cuda`。

## 项目文档

- [完整项目方案](PROJECT_PROPOSAL_LANCE_RETRIEVAL.md)
- [课程提交要求](COURSE_REQUIREMENTS.md)
- [最小 CLIP 运行结果](MINIMAL_CLIP_RESULTS.md)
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

