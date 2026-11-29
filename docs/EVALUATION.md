# Model loading and evaluation

The evaluator uses one command-line entry point for frozen CLIP-family models, bidirectional retrieval, Winoground, and run records. Model loading, encoding, scoring, and output export are implemented separately.

## 1. Commands

Run from the repository root.

```bash
# The course example expects its eight local images.
./scripts/run_minimal.sh

# Use an explicit configuration for retrieval or Winoground.
./scripts/run_minimal.sh --config configs/evaluate.yaml --task retrieval
./scripts/run_minimal.sh --config configs/evaluate.yaml --task winoground

# Share a model instance across both tasks.
./scripts/run_minimal.sh --config configs/evaluate.yaml --task all
```

The default retrieval paths in `configs/evaluate.yaml` point to the eight-image course example. Set `data.images_root` and `data.manifest` for a different gallery. With `--task all --output-dir output/my_run`, the evaluator writes `retrieval/` and `winoground/` subdirectories. Otherwise it uses the task-specific output paths in the configuration.

The `--images-root`, `--manifest`, and `--query` options apply to retrieval. The `winoground` configuration controls the second task. The default task for `python -m clip_retrieval` and `clip-retrieval-minimal` is retrieval. An installed project also exposes `clip-retrieval-evaluate`.

## 2. Model configuration

| Configuration | Model loader | Text tokenizer |
|---|---|---|
| `minimal.yaml` / `evaluate.yaml` | OpenAI CLIP through OpenCLIP | OpenCLIP |
| `clips.yaml` | Official CLIPS module | Official CLIPS |
| `clic_clips.yaml` | Hugging Face CLIC-CLIPS through OpenCLIP | Official CLIPS |

Use `hf-hub:organization/model` with `pretrained: null` for Hugging Face. For a built-in architecture, use a model name and weight tag such as `ViT-B-32-quickgelu` and `openai`. Model loading requires a weight tag, a Hugging Face model, or a local checkpoint.

### Local checkpoints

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

Paths are relative to `project_root`. Match the training architecture, activation function, context length, preprocessing, and tokenizer. The loader accepts raw state dictionaries, `state_dict` and `model` wrappers, common `module.` or `model.` prefixes, and safetensors. Strict loading checks for missing keys and incompatible dimensions. PyTorch checkpoints load with `weights_only=True`.

If both a pretrained weight tag and a checkpoint are present, the loader constructs the pretrained model before applying the local weights. To load only the local weights, use a built-in architecture with `pretrained: null`. A standalone adapter or LoRA checkpoint needs a model that contains the corresponding adapter layers.

### CLIPS tokenizer

CLIPS and CLIC-CLIPS use `tokenizer_backend: clips`. The default tokenizer name comes from the original CLIPS model. The optional `tokenizer_name` overrides it. The tokenizer receives the model's context length.

The official CLIC repository supplies the `clips` module. In Colab, place it on the Python path before evaluation.

```bash
git clone https://github.com/AmitPeleg/CLIC.git /content/CLIC
export PYTHONPATH="/content/CLIC${PYTHONPATH:+:$PYTHONPATH}"
./scripts/run_minimal.sh --config configs/clic_clips.yaml --task all --device cuda
```

Import errors identify the missing module. The model uses the evaluation preprocessing returned by its loader. [Model card](https://huggingface.co/nmndeep/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps#model-usage) · [CLIC model loader](https://github.com/AmitPeleg/CLIC/blob/master/models.py)

## 3. Prepare Winoground

Evaluation reads local images and a JSONL manifest. A full evaluation has 400 groups. For a subset, the evaluator uses and reports the actual group count.

```json
{"id": 0, "image_0": "images/0000_0.png", "image_1": "images/0000_1.png", "caption_0": "The dog is chasing the cat.", "caption_1": "The cat is chasing the dog."}
```

Each line describes a group with a unique ID. Match `caption_0` with `image_0` and `caption_1` with `image_1`. Image paths are relative to `winoground.images_root`. Missing images, missing fields, and malformed records stop the evaluation. The example above illustrates the format.

### Export from Hugging Face

Accept the dataset terms and authenticate with your own account. The exporter creates `images/`, `examples.jsonl`, and `source.json`. It protects existing manifests from being overwritten. [Winoground dataset access](https://huggingface.co/datasets/facebook/winoground)

```bash
python -m pip install -e '.[data]'
python -m clip_retrieval.export_winoground --output-dir data/winoground
```

To use an existing manifest, set the corresponding paths in the configuration. A Winoground-only configuration needs `model` and `winoground`.

## 4. Metrics and outputs

### Retrieval

- `metrics.json` contains bidirectional Recall@1/5/10, median rank, and mAP. Recall and mAP are fractions.
- `rankings.json` contains bidirectional top-K results.
- `retrieval_grid.jpg` shows image results for labeled captions.
- `query_results.json` and `query_grid.jpg` show optional text-query results. These results are excluded from labeled metrics.
- `run.json` records the configuration, model, and input data.

The similarity matrix has one row per unique image and one column per caption. The relevance matrix includes every labeled caption for the image. Both directions use the same scoring implementation.

### Winoground

- `winoground_metrics.json` contains the group count, passes, and Text, Image, and Group scores as fractions.
- `winoground_predictions.json` contains the group ID, image paths, captions, four cosine scores, and pass flags.
- `run.json` records the evaluated group order and protocol.

Each score matrix has images on rows and captions on columns.

```text
             caption_0  caption_1
image_0         s00        s01
image_1         s10        s11
```

Text passes if `s00 > s01` and `s11 > s10`. Image passes if `s00 > s10` and `s11 > s01`. Group requires both. Ties fail the corresponding comparison. [Scoring protocol](https://arxiv.org/html/2204.03162#S3.SS2)

## 5. Run records

Each `run.json` records the run ID, UTC timestamp, task, seed, configuration, resolved inputs and output paths, and manifest SHA-256. It also records the model loader and tokenizer, context length, preprocessing, device, local checkpoint SHA-256 when supplied, Git revision, and package versions. Retrieval records include image and caption order. Winoground records include group IDs.

Use `resolved_inputs` for paths after command-line overrides, `config` for the original configuration, and `model.resolved_device` for the actual device. Keep the dataset revision and checkpoint fingerprint if you need to identify the image and weight bytes separately from the manifest.

## 6. Validation

The tests cover model loading, checkpoints, scoring, metadata, and the shared task entry point. The OpenAI CLIP pipeline was also run locally. Tests for the external CLIPS/CLIC-CLIPS branches use model substitutes. See the experiment guides for the runs on Flickr30K and the full 400-group Winoground benchmark. [Flickr30K experiments](experiments/FLICKR30K_REPRODUCTION.md) · [Winoground experiments](experiments/WINOGROUND_REPRODUCTION.md)
