# CLIC 官方代码与作者最佳模型

下载日期：2026-11-15。代码与权重独立存放，未改动已有 `project/`。

## 位置

- 官方 Git 仓库：[`../CLIC/`](../CLIC/)，保留原始源码和 Git 历史。
- 选定模型：[`CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps/`](CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps/)。
- 源版本记录：[source_versions.json](source_versions.json)。
- 下载完成与逐文件校验记录：[download_manifest.json](download_manifest.json)。
- 完整性检查：[verification.json](verification.json)，8 个文件已验证，权重与官方 LFS SHA256 一致。
- 可恢复下载脚本：[download_official.py](download_official.py)。

## 选择依据

使用[论文表 5](https://arxiv.org/html/2505.24424#S4.T5)中作者称为最佳模型的 CLIPS + CLIC RedCaps/PixelProse，官方模型仓库为 [nmndeep/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps](https://huggingface.co/nmndeep/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps)，由作者[代码仓库 README](https://github.com/AmitPeleg/CLIC)链接。最佳并不表示所有指标都排名第一。

本模型是 CLIPS ViT-L/14；现有项目 E3 是 OpenAI CLIP ViT-B/32，不能把这个权重直接载入原 ViT-B/32 脚本。模型配置使用 224 像素图像、80 token 上限、BERT tokenizer，以及 ImageNet mean/std、bilinear/squash 预处理；加载时应按模型自带配置和官方 `clips/` 实现处理。

模型目录保存 safetensors 权重、`open_clip_config.json` 和 tokenizer 相关文件。同仓库的 `.bin` 是另一种权重封装，为避免重复占用空间未下载。

此次只下载和校验，不安装官方依赖、不修改训练实现、不启动 GPU 评测。需要在计算节点加载时，须先配置匹配 CLIPS 的环境和离线 tokenizer 路径，不能假定原项目环境已兼容全部官方代码。

恢复下载（如网络中断）：

```bash
cd ..
PYTHONDONTWRITEBYTECODE=1 project/.venv/bin/python CLIC-weights/download_official.py
```
