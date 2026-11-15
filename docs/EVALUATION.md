# 统一模型加载与评估

使用同一命令入口评估冻结的 CLIP、CLIPS 和 CLIC checkpoint，输出双向检索或 Winoground 指标及运行记录。模型加载、图文编码、指标计算与结果保存分开组织。

## 1. 命令入口

在项目根目录运行：

```bash
# 保持原有小样本检索命令
./scripts/run_minimal.sh

# 按配置评估检索
./scripts/run_minimal.sh --config configs/evaluate.yaml --task retrieval

# 按配置评估本地 Winoground
./scripts/run_minimal.sh --config configs/evaluate.yaml --task winoground

# 两项任务共享一个模型实例
./scripts/run_minimal.sh --config configs/evaluate.yaml --task all
```

`configs/evaluate.yaml` 默认检索数据仍是本地 8 张甜点图片，不能将其输出视作正式 Flickr30K 结果。正式检索数据通过 `data.images_root` 和 `data.manifest` 指定，清单格式见 README。

`--task all --output-dir output/my_run` 将两类结果分别保存到 `output/my_run/retrieval/` 与 `output/my_run/winoground/`。不指定该参数时分别使用配置中的输出目录。

`--images-root`、`--manifest`、`--query` 仅影响检索任务；Winoground 路径由 `winoground` 配置段指定。旧的 `python -m clip_retrieval` 及 `clip-retrieval-minimal` 入口保留，默认任务为检索。重新安装包后也可使用 `clip-retrieval-evaluate`。

## 2. 模型配置

| 配置文件 | 模型权重加载 | 文本分词 |
|---|---|---|
| `minimal.yaml` / `evaluate.yaml` | OpenAI CLIP，通过 OpenCLIP 加载 | OpenCLIP |
| `clips.yaml` | 官方 CLIPS 模块 | 官方 CLIPS |
| `clic_clips.yaml` | HF CLIC-CLIPS，通过 OpenCLIP 加载 | 官方 CLIPS |

Hugging Face 模型名使用 `hf-hub:组织/模型`，对应 `pretrained: null`；普通架构使用 `name` 与权重标签，如 `ViT-B-32-quickgelu` / `openai`。不提供权重、HF 模型或本地 checkpoint 时会报错，避免不小心评估随机初始化模型。

### 本地 checkpoint

```yaml
model:
  name: ViT-B-32-quickgelu
  pretrained: null
  checkpoint: checkpoints/my_clip.pt
  backend: open_clip
  tokenizer_backend: open_clip
  device: cpu
  image_batch_size: 8
  text_batch_size: 64
```

架构、激活函数、文本长度与预处理必须与训练时一致；仅权重形状匹配并不能证明配置正确。路径相对于配置中的 `project_root`。

支持原始 state dict、`state_dict` 或 `model` 字段包装，以及统一的 `module.` / `model.` 键前缀；支持 `.safetensors`。通过严格模式加载，键或维度不匹配直接报错，不忽略缺失参数。PyTorch 文件使用 `weights_only=True`，不自动退回任意对象反序列化。

若同时提供预训练模型与 `checkpoint`，先构造预训练模型，再严格加载本地权重。若希望仅从本地权重初始化，使用普通架构名与 `pretrained: null`，避免多余下载。HF 名称需要从对应仓库取得模型配置及基础组件。

本入口只加载完整 CLIP 编码器的 checkpoint；单独的 Adapter/LoRA 权重需要匹配的模型结构，不能直接作为完整 CLIP state dict 载入。

### CLIPS 分词器

CLIPS/CLIC-CLIPS 配置显式使用 `tokenizer_backend: clips`，默认 tokenizer 名为原始 CLIPS 模型，也可以用 `tokenizer_name` 指定。运行时向 tokenizer 传入模型自身的 `context_length`。

官方 CLIC 仓库带有 `clips` 模块。以 Colab 为例，在自己的工作目录准备该仓库后将其加入 Python 路径：

```bash
git clone https://github.com/AmitPeleg/CLIC.git /content/CLIC
export PYTHONPATH="/content/CLIC${PYTHONPATH:+:$PYTHONPATH}"
./scripts/run_minimal.sh --config configs/clic_clips.yaml --task all --device cuda
```

不自动下载或安装外部代码；缺少 `clips` 模块时给出明确错误，不改用普通 CLIP tokenizer。模型使用其加载器提供的评估图像预处理。

来源：[官方模型卡中的 tokenizer 用法](https://huggingface.co/nmndeep/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps#model-usage)、[CLIC 模型加载代码](https://github.com/AmitPeleg/CLIC/blob/master/models.py)。

## 3. 准备 Winoground

评估不依赖在线下载，读取本地图片与 JSONL 清单。完整 Winoground 有 400 组；也可评估指定子集，输出实际组数，不强行按 400 作分母。

每行是一组：

```json
{"id": 0, "image_0": "images/0000_0.png", "image_1": "images/0000_1.png", "caption_0": "The dog is chasing the cat.", "caption_1": "The cat is chasing the dog."}
```

示例描述仅说明格式，不是数据集记录。图片路径相对于 `winoground.images_root`；caption_0 与 image_0、caption_1 与 image_1 正确匹配。ID 必须唯一。缺图、缺字段或格式错误将终止评估，不静默跳过组。

### 从 Hugging Face 导出

先在自己的账号接受[官方数据集访问条款](https://huggingface.co/datasets/facebook/winoground)，并完成 Hugging Face 登录。项目不保存访问 token。

在已激活的项目环境中：

```bash
python -m pip install -e '.[data]'
python -m clip_retrieval.export_winoground --output-dir data/winoground
```

生成 `images/`、`examples.jsonl` 和 `source.json`。导出器不会覆盖已有 manifest。已经有本地清单时无需安装 `datasets` 或运行导出器；可直接修改配置路径。

仅评估 Winoground 的配置可以省略 `data` 和 `retrieval` 段，保留 `model` 与 `winoground` 即可。

## 4. 指标与结果文件

### 检索

- `metrics.json`：双向 R@1/5/10、Median Rank、mAP，分数为 0–1。
- `rankings.json`：双向 Top-K 结果。
- `retrieval_grid.jpg`：文本查询图片网格。
- `query_results.json`、`query_grid.jpg`：指定额外文本查询时生成，不计入有标注指标。
- `run.json`：运行配置、模型与数据来源记录。

检索矩阵按 `[图片, caption]` 排列，使用图片去重后的多 caption 正例矩阵；两向沿用同一套指标函数。

### Winoground

- `winoground_metrics.json`：`num_groups`、三项通过组数与 `text_score` / `image_score` / `group_score`，分数为 0–1。例如 `0.0875` 表示 8.75%。
- `winoground_predictions.json`：每组 ID、图片路径、caption、四个余弦分数及三项通过标记。
- `run.json`：实际组 ID 顺序、组数和评估协议等。

每组 `scores` 是 `[图片索引, caption 索引]` 的 2×2 矩阵：

```text
             caption_0  caption_1
image_0         s00        s01
image_1         s10        s11
```

Text 通过条件为 `s00 > s01` 且 `s11 > s10`；Image 为 `s00 > s10` 且 `s11 > s01`；Group 为两项同时通过。相等判失败。分组批次只影响计算量，不改变候选对或评分规则。[指标定义](https://arxiv.org/html/2204.03162#S3.SS2)

## 5. 实验记录

每项评估输出的 `run.json` 包含：

- 运行 ID、UTC 时间、任务类型、随机种子和配置。
- 实际使用的输入／输出路径及 manifest SHA-256。
- 模型加载与 tokenizer 后端、模型上下文长度、图像预处理和实际设备。
- 本地 checkpoint 的 SHA-256（使用 `checkpoint` 参数时）。
- Git 提交、工作区状态、Python 及关键依赖版本。
- 检索的图片顺序和 caption 对应索引，或 Winoground 组 ID 顺序。

命令行覆盖参数后的实际路径记录在 `resolved_inputs`，原始配置保留在 `config`。模型实际设备记录在 `model.resolved_device`。不同模型的比较应使用相同 manifest、候选池及评分协议，同时分别使用匹配的预处理和 tokenizer。

manifest 指纹不包含所有图片字节；远端模型名称也不等于固定的权重内容指纹。需要精确归档时保留数据版本、外部代码版本和本地 checkpoint。`data/`、`checkpoints/` 以及本次评估输出默认不纳入 Git。

## 6. 验证范围

评分公式、分组、模型加载分支、本地 checkpoint、元数据和共享入口有离线测试。原始 OpenAI CLIP 在本地 CPU 使用缓存权重进行了实际推理验证。

CLIPS/CLIC-CLIPS 分支通过替身模型测试了后端与 tokenizer 选择；尚未在本机下载大型权重或完成真实模型评估。官方 Winoground 全量数据未在本机取得；合成分组只验证管线，不能报告为正式 Winoground 结果。训练模块尚未实现。
