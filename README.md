# CS5489-G21 · Natural Language Image Retrieval with CLIP

We use pretrained CLIP to embed images and captions in a shared space and rank matches by cosine similarity. Flickr30K measures bidirectional retrieval. Winoground tests whether the model distinguishes changes in relations and word order.

[Report Version 2 (PDF)](docs/experiments/CS5489-G21_Flickr30K_Report_v2.pdf) · [Markdown](docs/experiments/CS5489-G21_Flickr30K_Report_v2.md) · [Experiment summary](docs/experiments/FLICKR30K_REPORT.md#summary) · [Full-data reproduction](docs/experiments/FLICKR30K_REPRODUCTION.md) · [Small-scale E0–E3 source and results](docs/experiments/FLICKR30K_LOCAL_REPRODUCTION.md)

## Repository guide

| Topic | Where to start |
|---|---|
| Installation and evaluation | [Quickstart](docs/QUICKSTART.md) · [Model configuration and evaluation commands](docs/EVALUATION.md) |
| Course documents | [Project requirements](docs/course/COURSE_REQUIREMENTS.md) · [Rubric](docs/course/COURSE_RUBRIC.md) · [Project status](docs/project/PROJECT_STATUS.md) |
| Experiments | [Results and figures](docs/experiments/) · [Winoground reproduction](docs/experiments/WINOGROUND_REPRODUCTION.md) |
| Code | [Retrieval package](src/clip_retrieval/) · [Experiment scripts](scripts/) · [Configurations](configs/) · [Tests](tests/) |
| Pipeline example | [Eight-image run](docs/experiments/MINIMAL_CLIP_RESULTS.md) · [Sample outputs](output/minimal_clip/) |

## Retrieval pipeline

```mermaid
flowchart LR
    A[Image and caption manifest] --> B[Unique images and caption mappings]
    B --> C[Frozen CLIP image encoder]
    B --> D[Frozen CLIP text encoder]
    C --> E[L2 normalization and cosine similarity]
    D --> E
    E --> F[Bidirectional top-K ranking]
    F --> G[Recall, median rank, and mAP]
    F --> H[JSON results and image grids]
```

## Setup

Install Git and Python 3.11 or later. Python 3.12 is recommended.

```bash
git clone https://github.com/jerryluo0517-cyber/CS5489-G21.git
cd CS5489-G21
python3 scripts/setup_project.py
```

On Windows, use `py -3.12 scripts/setup_project.py`. In Colab, run these commands in a notebook cell.

```python
!git clone https://github.com/jerryluo0517-cyber/CS5489-G21.git
%cd /content/CS5489-G21
!python scripts/setup_project.py --inplace
```

Local setup creates `.venv`. In a lab or Colab environment, use `--inplace` to install into the active interpreter. Both modes generate `configs/local.yaml`, run the tests and dependency checks, and detect CUDA, Apple MPS, or CPU. The setup report is written to `.local/setup.json`. Setup preserves an existing configuration. Use `--overwrite-config` to regenerate it or `--check` to inspect the environment and data paths.

If you have images and a YAML manifest, supply both paths during setup.

```bash
python3 scripts/setup_project.py \
  --images-root /path/to/images \
  --manifest /path/to/pairs.yaml
```

The model weights download on the first evaluation. Use `--download-model` during setup to fetch them earlier. See the [quickstart](docs/QUICKSTART.md) for all options and data preparation.

## Run retrieval

```bash
.venv/bin/python -m clip_retrieval --config configs/local.yaml --task retrieval
.venv/bin/python -m clip_retrieval --config configs/local.yaml \
  --query "a strawberry sundae with whipped cream in a glass"
```

On Windows, use `.venv\Scripts\python.exe`. In Colab, use `!python -m clip_retrieval --config configs/local.yaml --task retrieval`. In Bash, the wrapper `./scripts/run_minimal.sh --config configs/local.yaml` accepts the same options. Set `model.device` in YAML or pass `--device cuda` to change the selected device.

The retrieval manifest can assign several captions to the same image.

```yaml
pairs:
  - image: examples/dog.jpg
    caption: a dog running on grass
  - image: examples/dog.jpg
    caption: a running dog outdoors
  - image: examples/cat.jpg
    caption: a cat sitting on a chair
```

Paths are relative to `data.images_root`. Each image is encoded once. The evaluator preserves caption order and counts all captions associated with the same image as positives. To run with different inputs, pass `--images-root` and `--manifest`. The legacy `configs/minimal.yaml` uses eight dessert images from the course materials.

The local configuration writes to `output/local/retrieval/`. Use `--output-dir output/my_run` to choose another destination.

- `metrics.json` contains bidirectional Recall@1/5/10, median rank, and mAP.
- `rankings.json` contains top-K paths, captions, and cosine scores.
- `run.json` records the actual model, inputs, manifest hash, device, and code revision.
- `retrieval_grid.jpg` shows results for the first few labeled captions.
- `query_results.json` and `query_grid.jpg` show results for an optional `--query`. The query has no ground-truth label and is excluded from metrics.

## Model and task configuration

```bash
./scripts/run_minimal.sh --config configs/local.yaml --task retrieval
./scripts/run_minimal.sh --config configs/local.yaml --task winoground
./scripts/run_minimal.sh --config configs/local.yaml --task all
```

Winoground reads local images and a JSONL manifest. The `all` task shares a model instance and writes a separate run record for each evaluation. The evaluator supports OpenCLIP, Hugging Face models, and strictly loaded local checkpoints. CLIPS uses its official tokenizer. See the [evaluation guide](docs/EVALUATION.md) for configuration details and output formats.

## Tests

The setup script runs the tests. To check manually, run these commands from the repository root.

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

## Experiments

| Purpose | Source |
|---|---|
| Prepare the pinned Flickr30K data | [Data exporter](scripts/prepare_flickr30k.py) |
| Full-data text-tower fine-tuning | [Training and evaluation guide](docs/experiments/FLICKR30K_REPRODUCTION.md) |
| Small-scale E0–E3 study | [Training scripts](scripts/flickr30k_local/) · [Reproduction commands and S1–S3 results](docs/experiments/FLICKR30K_LOCAL_REPRODUCTION.md) |
| Flickr30K analysis | [Learning-rate cross-validation](scripts/flickr30k_e1_cv.py) · [LoRA](scripts/flickr30k_lora_pilot.py) · [Clustering](scripts/flickr30k_cluster.py) · [Text feature fusion](scripts/flickr30k_text_fusion.py) |
| Winoground paired comparisons and role swaps | [Training and scoring guide](docs/experiments/WINOGROUND_REPRODUCTION.md) |

For the full-data run, we fine-tuned the pretrained ViT-B/32 text encoder on 29,000 images. The sum of bidirectional R@1 on 1,014 validation images selected epoch 3. We evaluated on 1,000 held-out images and 5,000 captions.

| Direction | Pretrained CLIP R@1 / R@5 / R@10 | Fine-tuned CLIP R@1 / R@5 / R@10 |
|---|---:|---:|
| Text → image | 59.34% / 84.08% / 90.28% | **68.60%** / 90.20% / 94.86% |
| Image → text | 78.50% / 95.00% / 98.30% | **86.70%** / 96.80% / 98.90% |

[Experiment record and query-level analysis](docs/experiments/FLICKR30K_REPORT.md)

## Datasets

| Dataset | Project use |
|---|---|
| [Flickr30K](https://shannon.cs.illinois.edu/DenotationGraph/) | Image-disjoint training, validation, and test splits, with five labeled captions per image |
| [Winoground](https://huggingface.co/datasets/facebook/winoground) | Compositional matching on 400 complete groups, scored by Text, Image, and Group |

## References

- [CLIP](https://arxiv.org/pdf/2103.00020)
- [Winoground](https://arxiv.org/pdf/2204.03162)
- [OpenCLIP](https://github.com/mlfoundations/open_clip)
