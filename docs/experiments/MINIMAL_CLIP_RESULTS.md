# Minimal CLIP Retrieval Baseline

This record documents the initial eight-image pipeline check. The held-out benchmark results are in the [Flickr30K experiment report](FLICKR30K_REPORT.md).

## What was run

A minimal bidirectional image-text retrieval pipeline using:

- **Model:** `ViT-B-32-quickgelu`
- **Pretrained weights:** OpenAI CLIP
- **Device:** CPU
- **Images:** 8 local dessert images
- **Captions:** 8 manually written image-specific descriptions
- **Feature normalization:** L2 normalization
- **Similarity:** cosine similarity

## Command

From the repository root:

```bash
./scripts/setup_environment.sh
./scripts/run_minimal.sh
```

The sample image list and captions are defined in
`configs/minimal_pairs.yaml`; model, device, batch size and output settings are in
`configs/minimal.yaml`.

## Results

| Direction | Recall@1 | Recall@5 | Recall@10 | Median Rank | mAP |
|---|---:|---:|---:|---:|---:|
| Text to image | 0.875 | 1.000 | 1.000 | 1.0 | 0.917 |
| Image to text | 0.875 | 1.000 | 1.000 | 1.0 | 0.938 |

With only 8 candidates, Recall@10 is trivially 1.0; the informative numbers here are
Recall@1, median rank and mAP. The metrics module now takes a relevance matrix, so the
same code will score Flickr30K's five-captions-per-image ground truth without changes;
these values also match a CPU rerun on 2026-11-15 after updating the basic CLIP code.
The updated CLI supports multiple captions per image through an explicit relevance
matrix and encodes each distinct image once. The sample remains 8 images with one
caption each; formal Flickr30K data splits and benchmark evaluation remain pending.

The first three text queries returned the correct image at rank 1:

1. Mixed ice cream bowls decorated with pineapple and fruit.
2. Strawberry sundae with whipped cream in a glass.
3. Pink ice cream scoop in a white cup.

## Interpretation

The pipeline is working end to end, but these values are only a smoke-test result:

- The sample has only 8 images.
- All images belong to two highly similar dessert classes.
- Several captions overlap in semantics.
- A single image may reasonably match multiple captions.
- Results are not a CLIP benchmark and must not be reported as the final project result.

The important signals are:

- the model loaded successfully;
- image and text features were encoded;
- bidirectional similarity ranking worked;
- metrics were computed without an indexing bug;
- a visual Top-3 result grid was produced.

## Output files

- `output/minimal_clip/metrics.json`
- `output/minimal_clip/retrieval_grid.jpg`

Each new run also writes `rankings.json` for both retrieval directions. Pass `--query`
to generate an additional text search (`query_results.json` and `query_grid.jpg`),
without including that unlabelled query in the evaluation metrics.

The 2026-11-15 verification run used `output/basic_clip_check/`, leaving the existing
tracked smoke-test artifacts untouched. The basic-CLIP update passed 20 tests. The later unified model/evaluation update passed 42 tests and Ruff checks; its CPU retrieval rerun in `output/unified_eval_fixture/retrieval/` reproduced these metrics. The synthetic grouped examples used alongside it were pipeline checks, not official Winoground results.

## Next step

Replace the 8-image smoke test with a fixed Flickr30K subset and evaluate:

- text-to-image Recall@1/5/10;
- image-to-text Recall@1/5/10;
- median rank;
- mAP;
- CLIP ViT-B/32 versus the selected final backbone.

After the baseline protocol is fixed, train the lightweight InfoNCE projection head.

