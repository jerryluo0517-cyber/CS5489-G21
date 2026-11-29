# CS5489-G21 · Flickr30K bidirectional retrieval

## Summary

We use pretrained CLIP for text-to-image and image-to-text retrieval. We froze the image encoder and fine-tuned the text encoder on 29,000 Flickr30K images. The 1,014-image validation split selected epoch 3. We evaluated on 1,000 test images and 5,000 captions. R@1 is the fraction of queries whose first result is a labeled match.

| Direction | Pretrained CLIP R@1 | Fine-tuned CLIP R@1 | Gain |
|---|---:|---:|---:|
| Text to image | 59.34% | **68.60%** | **9.26 percentage points** |
| Image to text | 78.50% | **86.70%** | **8.20 percentage points** |

- In the archived CUDA comparison, spatial hard negatives raised R@5 and R@10 in both directions and reduced R@1.
- LoRA trained 0.31% as many parameters as ordinary text fine-tuning. On validation, text-to-image R@1 rose slightly and image-to-text R@1 fell.

Three-fold cross-validation selected **5e-6** for one epoch on a 3,000-image subset. E1 improved text-to-image R@1 in all eight image clusters. Text feature fusion raised text-to-image R@1 by **0.70 percentage points** and reduced image-to-text R@1 by **0.10 points** relative to full-data E1. [Report Version 1](CS5489-G21_Flickr30K_Report_v1.md)

## Contrastive pretraining and retrieval

CLIP's image and text encoders convert a batch of paired images and captions into unit vectors. The similarity matrix has images on rows, captions on columns, and correct pairs on the diagonal. CLIP averages row-wise and column-wise cross-entropy to raise the scores of correct pairs relative to other candidates in the batch. Retrieval ranks candidates by cosine similarity. [CLIP paper](https://arxiv.org/abs/2103.00020)

## Data and experimental setup

The full-data E1 run took place on 20 November 2026. We extracted images and `original_alt_text` captions from the AnyModal Flickr30K Parquet mirror, revision `4e67dafc9f603fe99c42776c9c3e199d993c7872`. Each image has five captions and belongs to one split. [Flickr30K](https://shannon.cs.illinois.edu/DenotationGraph/) · [Pinned mirror](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)

| Split | Images | Captions | Purpose |
|---|---:|---:|---|
| Training | 29,000 | 145,000 | Fine-tune the text encoder |
| Validation | 1,014 | 5,070 | Select weights by the sum of bidirectional R@1 |
| Test | 1,000 | 5,000 | Compare E0 with E1 |

- **E0** uses pretrained OpenAI CLIP `ViT-B-32-quickgelu` to encode images and text.
- **E1** caches the frozen image features and updates the text encoder and logit scale. At each step, it samples one paired caption per image and applies symmetric contrastive loss. Training uses three epochs, AdamW, learning rate 1e-5, weight decay 0.01, batch size 64, and seed 5489.

Text-to-image retrieval ranks 1,000 images for each caption. Image-to-text retrieval ranks 5,000 captions for each image, with any labeled caption counting as a match. R@K measures the fraction of queries with a labeled match among the first K results. E0 and E1 share the candidate gallery and preprocessing.

## Validation and test results

Epoch 3 had the highest sum of bidirectional validation R@1.

| Epoch | Text → image R@1 | Image → text R@1 |
|---|---:|---:|
| 0 (E0) | 61.30% | 79.88% |
| 1 | 68.54% | 84.81% |
| 2 | 70.14% | 86.00% |
| 3 (selected) | **70.67%** | **86.49%** |

| Direction | Metric | E0 | E1 | Change (percentage points) |
|---|---|---:|---:|---:|
| Text → image | R@1 | 59.34% | **68.60%** | +9.26 |
| Text → image | R@5 | 84.08% | **90.20%** | +6.12 |
| Text → image | R@10 | 90.28% | **94.86%** | +4.58 |
| Image → text | R@1 | 78.50% | **86.70%** | +8.20 |
| Image → text | R@5 | 95.00% | **96.80%** | +1.80 |
| Image → text | R@10 | 98.30% | **98.90%** | +0.60 |

## Query-level rank changes

![Queries that gained or lost a first-rank match after fine-tuning](flickr30k_top1_transitions.png)

Bars show query proportions and labels show counts. Text-to-image retrieval gained 744 and lost 281 first-rank hits, a net gain of 463. Image-to-text retrieval gained 120 and lost 38, a net gain of 82.

For the description about people interacting with a street performer, the correct image moved from rank 31 to rank 1. For the description about two children holding hands on a bank, it fell from rank 1 to rank 10. The full-data local comparison used fixed splits and seed 5489. Each caption has one labeled image, so other images in the gallery may also fit the description.

## Spatial-relation hard negatives

E2 rewrites a spatial expression in caption $`c_i`$, for example changing “above” to “below”, to create a hard negative $`c_i^{-}`$. A margin loss raises the matched caption's score relative to the rewritten caption. The E1 and E2 comparison uses the same CUDA environment and test set. [Archived comparison](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project/%E5%85%A8%E9%87%8F%E5%AE%9E%E9%AA%8C%E5%AF%B9%E6%AF%94.md)

| Method | Text → image R@1 / R@5 / R@10 | Image → text R@1 / R@5 / R@10 |
|---|---:|---:|
| E1 ordinary fine-tuning | 68.66% / 90.18% / 94.86% | 86.70% / 96.80% / 98.90% |
| E2 with spatial-relation hard negatives | 68.60% / 90.34% / 95.16% | 85.70% / 97.00% / 99.00% |

E2 increased R@5 and R@10 in both directions. At rank one, it matched three fewer text queries (−0.06 points) and ten fewer image queries (−1.00 point). The spatial rules can edit 9,857 of 145,000 training captions (6.80%). The actual negatives depend on which captions are sampled. This limited coverage may explain the small changes. [Rule coverage](winoground_results.json)

## Winoground compositional evaluation

We recalculated results on all 400 test groups from archived similarities. E1 and E2 were trained and selected on Flickr30K. Each group contains two images and two captions. Text requires both images to select their matching captions. Image requires both captions to select their matching images. Group requires both conditions. [Results and provenance](winoground_results.json)

| Model | Text | Image | Group |
|---|---:|---:|---:|
| E0 pretrained CLIP | 31.25% (125) | 11.00% (44) | 8.75% (35) |
| E1 ordinary fine-tuning | 32.00% (128) | 9.25% (37) | 6.75% (27) |
| E2 spatial-relation hard negatives | 32.75% (131) | 10.75% (43) | 6.50% (26) |

[Paired results and analysis](CS5489-G21_Flickr30K_Report_v1.md#transfer-to-winoground)

## Text-side LoRA pilot

LoRA freezes CLIP's pretrained weights and adds low-rank updates to the query and value projections in text attention. We set $`r = 8`$ and $`\alpha_{\mathrm{LoRA}} = 16`$ and trained the low-rank weights and logit scale. Both runs used the same 3,000 images, 15,000 captions, and seed 5489 on Apple MPS, with one epoch and 188 updates. The two directions contribute equally to the contrastive loss. The learning rates were 1e-5 for ordinary fine-tuning and 1e-4 for LoRA. [LoRA paper](https://arxiv.org/abs/2106.09685)

| Method | Trainable parameters | Text → image R@1 / R@5 / R@10 | Image → text R@1 / R@5 / R@10 |
|---|---:|---:|---:|
| Ordinary text fine-tuning | 63,428,097 | 65.94% / 87.95% / 93.14% | 84.91% / 97.44% / 98.82% |
| Text-side LoRA | 196,609 | 66.27% / 88.15% / 93.23% | 82.84% / 96.94% / 98.72% |

On the 1,014-image validation split, LoRA gained 0.34 points in text-to-image R@1 and lost 2.07 points in image-to-text R@1. Rerunning both methods on Apple MPS reproduced the results. [Reproduction output](flickr30k_lora_pilot_results.json)

## Retrieval by image cluster

We sampled 3,000 training images with seed 5489 and encoded them on CPU into fixed 512-dimensional CLIP features. We fitted eight K-means clusters with ten initializations and assigned each of the 1,000 test images to its nearest center. E0 and E1 retrieved from the full gallery. Text queries were assigned by the labeled image and image queries by the query image.

| Cluster | Test images | Text → image R@1 (E0 → E1) | Change (points) | Image → text R@1 (E0 → E1) | Change (points) |
|---|---:|---:|---:|---:|---:|
| 1 | 112 | 59.64% → 74.11% | +14.46 | 78.57% → 91.96% | +13.39 |
| 2 | 104 | 61.35% → 69.23% | +7.88 | 80.77% → 85.58% | +4.81 |
| 3 | 129 | 72.25% → 78.60% | +6.36 | 86.82% → 92.25% | +5.43 |
| 4 | 122 | 57.54% → 64.26% | +6.72 | 78.69% → 88.52% | +9.84 |
| 5 | 184 | 52.50% → 59.89% | +7.39 | 69.57% → 84.78% | +15.22 |
| 6 | 72 | 54.72% → 60.83% | +6.11 | 72.22% → 76.39% | +4.17 |
| 7 | 167 | 66.35% → 75.45% | +9.10 | 89.82% → 89.82% | +0.00 |
| 8 | 110 | 47.82% → 64.73% | +16.91 | 68.18% → 79.09% | +10.91 |

![The four test images nearest each Flickr30K cluster center](flickr30k_cluster_representatives.jpg)

Text-to-image R@1 rose in all eight clusters. The largest gain was 16.91 points in cluster 8, whose representative images include skiing and swimming. Image-to-text R@1 gained most in cluster 5 (15.22 points) and stayed at 89.82% in cluster 7. [Cluster results](flickr30k_clustering_results.json) · [Analysis script](../../scripts/flickr30k_cluster.py)

## E1 three-fold cross-validation

We sampled 3,000 training images and kept all five captions for an image in the same fold. For each learning rate and fold, we started from the same CLIP weights, trained for one epoch on 2,000 images, and validated on 1,000 images and 5,000 captions. Each run used seed 5489, AdamW, weight decay 0.01, batch size 64, and 32 updates. We selected the learning rate with the highest mean bidirectional R@1 across the three folds.

| Learning rate | Fold 1 | Fold 2 | Fold 3 | Mean bidirectional R@1 | Sample SD (points) |
|---|---:|---:|---:|---:|---:|
| 5e-6 | 66.04% / 83.60% | 65.68% / 82.90% | 66.98% / 84.20% | 74.90% | 0.65 |
| 1e-5 | 65.26% / 81.60% | 64.06% / 82.10% | 65.98% / 83.30% | 73.72% | 0.82 |

Each fold shows text-to-image R@1 followed by image-to-text R@1. **5e-6** had the higher bidirectional mean in every fold. We refit for one epoch on all 3,000 sampled training images and evaluated on the 1,000-image test split. R@1/5/10 reached **65.50% / 88.68% / 94.02%** for text-to-image and **82.50% / 97.20% / 99.10%** for image-to-text. The full-data E1 run above used 29,000 images, three epochs, and 1e-5. [Fold results](flickr30k_e1_cv_results.json) · [Refit test results](flickr30k_e1_cv_refit.json)

## Fusion of pretrained and fine-tuned text features

We kept image features fixed and mixed the unit-normalized E0 and E1 text vectors, then normalized the result. On the 1,014-image validation split, we tried E1 weights of 0.25, 0.50, and 0.75. A weight of 0.75 gave the highest mean bidirectional R@1 (78.97%). All methods used the same test gallery.

| Text representation | Text → image R@1 / R@5 / R@10 | Image → text R@1 / R@5 / R@10 |
|---|---:|---:|
| E0 | 59.34% / 84.08% / 90.28% | 78.50% / 95.00% / 98.30% |
| E1 | 68.60% / 90.20% / 94.86% | 86.70% / 96.80% / 98.90% |
| Fusion | 69.30% / 90.72% / 95.22% | 86.60% / 97.80% / 99.10% |

Compared with E1, fusion gained **0.70 points** in text-to-image R@1 and lost **0.10 points** in image-to-text R@1. R@5 and R@10 rose in both directions. Fusion uses both text encoders at inference. [Validation and test results](flickr30k_text_fusion_results.json)

## Conclusion

Ordinary text fine-tuning improved all six Flickr30K recall metrics. Spatial hard negatives improved the archived R@5 and R@10 results. LoRA achieved similar text-to-image R@1 with fewer trainable parameters. Fusion gave the highest text-to-image R@1 on the common test gallery and required both text encoders. Cross-validation supported 5e-6 for a one-epoch run on the sampled 3,000 images.

## Reproduction

The guides cover data preparation, training, and evaluation. Manifest SHA-256 values verify the corresponding pinned data exports. [Full-data guide](FLICKR30K_REPRODUCTION.md) · [Small-scale E0–E3 guide](FLICKR30K_LOCAL_REPRODUCTION.md) · [Full-data results and fingerprints](flickr30k_results.json)
