# CS5489-G21 project status

| Area | Completed work | Record |
|---|---|---|
| Bidirectional retrieval | Text-to-image and image-to-text retrieval, multi-caption scoring, top-K ranking, and exports | [Quickstart](../QUICKSTART.md) |
| Model loading and evaluation | OpenCLIP, Hugging Face models, local checkpoints, per-group Winoground scores, and run metadata | [Evaluation guide](../EVALUATION.md) |
| Full-data Flickr30K | Held-out E0/E1 results, archived E1/E2 comparison, three-fold learning-rate selection, LoRA, K-means, and text feature fusion | [Experiment record](../experiments/FLICKR30K_REPORT.md) · [Reproduction](../experiments/FLICKR30K_REPRODUCTION.md) |
| Winoground | E0–E2 comparison on 400 groups and role-swap experiments with two seeds | [Reproduction and scores](../experiments/WINOGROUND_REPRODUCTION.md) |
| Small-scale E0–E3 | Local retrieval and Winoground results with source, training histories, and reproduction commands | [S1–S3 materials](../experiments/FLICKR30K_LOCAL_REPRODUCTION.md) |

The Flickr30K benchmark uses 1,000 held-out images and 5,000 captions. The [eight-image example](../experiments/MINIMAL_CLIP_RESULTS.md) checks the pipeline.

[Course report Version 2](../experiments/CS5489-G21_Flickr30K_Report_v2.md)
