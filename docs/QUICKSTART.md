# CS5489-G21 setup and evaluation

The project loads frozen models, runs bidirectional retrieval and Winoground evaluation, and records each run. Obtain images, datasets, and model weights from their original sources.

## 1. Local setup

Install Git and Python 3.11 or later. Python 3.12 is recommended.

```bash
git clone https://github.com/jerryluo0517-cyber/CS5489-G21.git
cd CS5489-G21
python3 scripts/setup_project.py
```

On Windows, run `py -3.12 scripts/setup_project.py`.

The script creates or reuses `.venv`, installs the project and development tools, creates the data and output directories, and writes `configs/local.yaml`. It checks imports, dependencies, devices, and data paths, then records the environment in `.local/setup.json`. By default, setup preserves your configuration and leaves the data directories ready for your own inputs.

| Option | Purpose |
|---|---|
| `--python /path/to/python` | Select the interpreter for setup or an existing environment |
| `--venv /path/to/env` | Select the virtual environment directory |
| `--device cpu` / `mps` / `cuda` | Set the device. The default is `auto`. Unavailable devices raise an error. |
| `--images-root ... --manifest ...` | Use an existing image directory and YAML manifest |
| `--overwrite-config` | Regenerate the local configuration with updated paths or device |
| `--with-data` | Install the Hugging Face datasets export dependency |
| `--download-model` | Load the configured model weights in advance |
| `--download-winoground` | Install the dataset dependency and export Winoground using existing access |
| `--no-tests` | Skip the post-install test suite and keep the environment checks |
| `--check` | Inspect the existing environment, configuration, and data paths |
| `--inplace` | Install into the active interpreter |

```bash
python3 scripts/setup_project.py --check
python3 scripts/setup_project.py --check --venv .venv-clip --config configs/minimal.yaml
```

Setup retains dependencies that already satisfy the version requirements. GPU use depends on a compatible PyTorch build and drivers. The report records the detected device and package versions. The setup flow has offline tests and was checked locally on macOS with Python 3.12.

## 2. Prepare retrieval inputs

Setup points `configs/local.yaml` to `data/retrieval/images/` and `data/retrieval/pairs.yaml`. The legacy minimal configuration uses data from the course materials. For a fresh checkout, supply your own image directory and manifest.

```text
data/custom/
├── images/
│   ├── a.jpg
│   └── b.jpg
└── pairs.yaml
```

Example `pairs.yaml`:

```yaml
pairs:
  - image: a.jpg
    caption: a dog running on grass
  - image: a.jpg
    caption: a running dog outdoors
  - image: b.jpg
    caption: a cat sitting on a chair
```

```bash
.venv/bin/python -m clip_retrieval --config configs/local.yaml \
  --images-root data/custom/images \
  --manifest data/custom/pairs.yaml \
  --output-dir output/custom \
  --query "a dog running on grass"
```

On Windows, use `.venv/Scripts/python.exe` as the interpreter. The image and manifest overrides apply to retrieval. CPU supports basic retrieval. Use `--device cuda` on a machine with a compatible NVIDIA setup.

## 3. Colab or an existing lab environment

In Colab, run the following in a notebook cell.

```python
!git clone https://github.com/jerryluo0517-cyber/CS5489-G21.git
%cd /content/CS5489-G21
!python scripts/setup_project.py --inplace
```

In an existing lab environment, activate Python 3.11 or later and run `python scripts/setup_project.py --inplace`. Both modes install into the active interpreter and produce the same configuration format as local setup. To use a Colab GPU, select the GPU runtime before setup.

Update `configs/local.yaml` with the actual image and manifest paths, then run:

```python
!python -m clip_retrieval --config configs/local.yaml --task retrieval
```

Keep data and results that you want to retain in persistent storage, such as a mounted Drive. Use the same manifest, weights, preprocessing, and scoring protocol when comparing devices. See `run.json` for the actual device and software versions.

## 4. Winoground and external models

- Winoground requires approved Hugging Face access. Authenticate, then run `python3 scripts/setup_project.py --download-winoground` to export local images and a JSONL manifest. The evaluator reports the actual number of groups.
- CLIPS and CLIC-CLIPS require the official `clips` tokenizer module.
- Local checkpoints must match the configured architecture, preprocessing, and tokenizer. Weight loading checks keys and dimensions strictly.

[Model configuration and evaluation commands](EVALUATION.md)

## 5. Pipeline checks and benchmark evaluation

The eight-image example checks model loading, ranking, and scoring on one caption per image. A single query changes either direction's R@1 by 12.5 percentage points, and R@10 covers the entire gallery. Its 87.5% R@1 describes that example.

| Stage | Typical scale | Purpose |
|---|---|---|
| Pipeline check | 8–20 images | Check paths, encoding, rankings, and outputs |
| Development | 100–500 validation images and their captions | Check multi-caption scoring and runtime |
| Retrieval benchmark | 1,000 held-out images and 5,000 captions under the project split | Compare models on a common gallery |
| Compositional benchmark | 400 Winoground groups | Compute Text, Image, and Group scores |

Keep all captions for an image in the same split. Use validation for development and an independent test split for final comparisons. Save the manifest, `metrics.json`, `run.json`, and any per-query or per-group predictions. For uncertainty estimates, sample by image or complete group to respect dependent captions.

The repository includes a pinned Flickr30K exporter and commands for the reported benchmark runs. [Flickr30K reproduction](experiments/FLICKR30K_REPRODUCTION.md) · [Winoground reproduction](experiments/WINOGROUND_REPRODUCTION.md)
