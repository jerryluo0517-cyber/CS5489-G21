# Image Retrieval with Natural Language

*CLIP Fine-Tuning for Bidirectional Retrieval on Flickr30K*

CS5489-G21 Course Project Report \| Machine Learning: Algorithms and Applications · City University of Hong Kong, 2026/27 Semester A

## Abstract

On Flickr30K, fine-tuning CLIP’s text encoder raised first-result recall (R@1) from **59.34% to 68.60%** for text-to-image (T2I) and from **78.50% to 86.70%** for image-to-text (I2T). Text-to-image R@1 rose in all eight image clusters.

Pretrained CLIP passed **35 of 400 groups** in the archived Winoground comparison. Plain fine-tuning brought that count to 27. Adding spatial hard negatives improved Flickr30K recall at ranks 5 and 10 and raised Winoground’s Text and Image scores. The Group count fell to 26.

**Keywords** CLIP, cross-modal retrieval, contrastive pretraining, text-tower fine-tuning, Flickr30K, Winoground

## Project Goals and Retrieval Task

We use the pretrained OpenAI checkpoint for both zero-shot retrieval and the start of fine-tuning. The system caches gallery embeddings and ranks results by cosine similarity. A caption query has one labeled image. An image query can match any of its five labeled captions.

## Methods

### CLIP contrastive pretraining

OpenAI pretrained CLIP on 400 million web image–text pairs. For a batch of $`N`$ matched pairs $`\{(x_i, c_i)\}_{i=1}^{N}`$, the image encoder $`f_\theta`$ and text encoder $`g_\phi`$ produce unit vectors. [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html)

![Equation (1). The image and caption embeddings are each divided by their Euclidean norm.](equations/01-normalized-embeddings.svg)

The $`N \times N`$ matrix $`S`$ scores every image against every caption in the batch.

![Equation (2). S_ij equals alpha times the dot product of v_i and t_j. Alpha equals exp(s) and 1 divided by tau.](equations/02-clip-logits.svg)

Matched pairs sit on the diagonal. Each row compares captions for one image, and each column compares images for one caption. CLIP averages cross-entropy in those two directions, rewarding the matching pair over the other candidates. The learned log-scale is $`s`$ and the temperature is $`\tau`$.

![Equation (3). The CLIP objective averages the image-to-text and text-to-image cross-entropy losses.](equations/03-contrastive-loss.svg)

A larger $`\alpha`$ sharpens the training softmax. At retrieval time, cosine similarity gives the same ranking as the scaled scores.

#### Architecture of the CLIP backbone

The runs use the OpenAI weights for OpenCLIP’s `ViT-B-32-quickgelu` model. [OpenCLIP](https://github.com/mlfoundations/open_clip)

| Component | Local model configuration |
| --- | --- |
| Image preprocessing | RGB input resized and cropped to 224 × 224 |
| Image tokens | 49 patches of 32 × 32 pixels, plus a class token and positional embeddings |
| Visual Transformer | 12 layers, hidden width 768 |
| Text input | BPE tokenization, vocabulary of 49,408 tokens, context length 77 including special tokens |
| Text Transformer | 12 layers, hidden width 512, 8 attention heads, causal attention |
| Pooling and projection | Visual class-token representation and text end-of-text representation projected to 512 dimensions |
| Similarity | L2-normalized features compared by dot product, equivalent to cosine similarity |
| Activation | QuickGELU, matching the chosen pretrained weights |

```mermaid
flowchart LR
    I[Image] --> P[224 × 224 input<br/>49 patch tokens and class token]
    P --> V[12-layer visual Transformer<br/>width 768]
    V --> VP[Class-token projection<br/>512 dimensions and L2 normalization]
    C[Caption] --> B[BPE tokens<br/>77-position context]
    B --> T[12-layer text Transformer<br/>width 512]
    T --> TP[End-of-text projection<br/>512 dimensions and L2 normalization]
    VP --> S[Cosine similarity]
    TP --> S
    S --> R[Bidirectional candidate ranking]
```

### Zero-shot baseline and text-tower adaptation

**E0** ranks the pretrained model’s embeddings by cosine similarity. **E1** caches the frozen image embeddings and updates the text encoder and logit scale using Eq. (3). Each training step samples one caption per image. Evaluation uses all five.

### Spatial-relation hard-negative loss

E2 adds a margin to Eq. (3). When a sampled caption $`c_i`$ matches a spatial rule, we reverse one expression, such as “above” to “below.” The edited caption is $`c_i^{-}`$ and its unit vector is $`t_i^{-}`$. The batch indices with edits form $`H`$.

![Equation (4). The spatial margin loss averages the positive part of the margin minus the matched score plus the reversed-caption score.](equations/04-spatial-margin.svg)

The margin $`m`$ sets the desired gap between the original caption and the edited one. With $`[a]_+ = \max(a, 0)`$ and margin weight $`\lambda`$, the objective is $`\mathcal{L}_{\mathrm{CLIP}} + \lambda\,\mathcal{L}_{\mathrm{margin}}`$. The edit retains the objects and most of the wording. [Archived training code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)

### Text-side low-rank adaptation

LoRA adds low-rank updates to the query and value projections in each text attention block. The updates use rank $`r = 8`$ and scale $`\alpha_{\mathrm{LoRA}}/r`$, with $`\alpha_{\mathrm{LoRA}} = 16`$. We train the low-rank weights and logit scale and keep the pretrained weights frozen. [LoRA paper](https://arxiv.org/abs/2106.09685)

## Data and Experimental Setup

### Dataset and provenance

We used `original_alt_text` from the AnyModal Flickr30K Parquet mirror at revision `4e67dafc` and saved the RGB images at JPEG quality 95. The splits share no image IDs. [Flickr30K](https://aclanthology.org/Q14-1006/) · [Pinned data](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)

- **Train** — 29,000 images, 145,000 captions
- **Validation** — 1,014 images, 5,070 captions
- **Test** — 1,000 images, 5,000 captions. The manifest SHA-256 starts with b0b1c667. [Full hashes](flickr30k_results.json)

Caption lengths were similar across splits before tokenization. Each had a median of 11 words, a middle half from 9 to 15, and a 95th percentile of 22. Mean lengths were 12.26 words for training, 12.45 for validation, and 12.34 for testing (Fig. 1).

![Word-count distribution of Flickr30K captions across data splits](flickr30k_caption_length_distribution.png)

**Figure 1.** Caption length by split. The final bin covers captions of 29 words or more.

### Evaluation protocol

We measure recall at ranks 1, 5, and 10. For a query $`q \in Q`$, $`r_q`$ is the rank of its first labeled match.

![Equation (5). Recall at K is the fraction of queries with a labeled match at rank K or better.](equations/05-recall-at-k.svg)

Each text query searches 1,000 images. Each image query searches 5,000 captions. For a given comparison, the runs share candidates, preprocessing, and tokenization. Candidate order breaks ties.

### Training and checkpoint selection

The full-data E0 and E1 evaluations ran on Apple MPS. E1 used three epochs of AdamW with learning rate 1e-5, weight decay 0.01, batch size 64, and seed 5489. Training took about 1,106 seconds after image feature caching. Epoch 3 had the highest sum of validation T2I and I2T R@1.

The archived CUDA runs used the same model, splits, learning rate, batch size, seed, and three epochs for E1 and E2. Both used the epoch 3 checkpoint. E2 used margin $`m = 0.10`$ and weight $`\lambda = 0.50`$. [Archived runs](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)

## Experimental Results

### Local E1 validation and test performance

Validation R@1 rose in both directions through epoch 3. On the test set, rank one showed the largest gains, at 9.26 percentage points for T2I and 8.20 for I2T.

**Table 1.** Local validation R@1 by epoch.

| Epoch | T2I R@1 | I2T R@1 |
| :---- | ----: | ----: |
| 0 (E0) | 61.30% | 79.88% |
| 1 | 68.54% | 84.81% |
| 2 | 70.14% | 86.00% |
| 3 (selected) | **70.67%** | **86.49%** |

**Table 2.** Flickr30K test recall for E0 and E1. Change is E1 minus E0.

| Direction | Metric | E0 | E1 | Change (pp) |
| :---- | :---- | ----: | ----: | ----: |
| T2I | R@1 | 59.34% | **68.60%** | \+9.26 |
| T2I | R@5 | 84.08% | 90.20% | \+6.12 |
| T2I | R@10 | 90.28% | 94.86% | \+4.58 |
| I2T | R@1 | 78.50% | **86.70%** | \+8.20 |
| I2T | R@5 | 95.00% | 96.80% | \+1.80 |
| I2T | R@10 | 98.30% | 98.90% | \+0.60 |

For the same 5,000 T2I queries, E1 gained 744 first-rank hits and lost 281, a net gain of 463. The other queries split into 2,686 hits and 1,289 misses in both runs. Across 1,000 I2T queries, E1 gained 120 and lost 38, for a net gain of 82. Another 747 hit in both runs and 95 missed in both.

![Paired R@1 transitions between local E0 and E1](flickr30k_top1_transitions.png)

**Figure 2.** Gains and losses in first-rank matches for the same E0 and E1 queries. Bars show shares of queries.

### Archived hard-negative comparison

In the CUDA comparison, E2 lost three first-rank T2I matches (0.06 points) and ten I2T matches (1.00 point). R@5 and R@10 rose by 0.16 and 0.30 points for T2I, and by 0.20 and 0.10 points for I2T.

**Table 3.** Flickr30K test recall for the archived CUDA runs, in percent.

| Model | Direction | R@1 | R@5 | R@10 |
| :---- | :---- | ----: | ----: | ----: |
| E1 | T2I | 68.66 | 90.18 | 94.86 |
| E2 | T2I | 68.60 | 90.34 | 95.16 |
| E1 | I2T | 86.70 | 96.80 | 98.90 |
| E2 | I2T | 85.70 | 97.00 | 99.00 |

### Transfer to Winoground

Winoground tests two images and two captions at a time. Text passes when each image ranks its caption above the other caption. Image passes when each caption ranks its image above the other image. Group requires both. We rescored all 400 archived test groups for E0, E1, and E2. [Winoground paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf) · [Scores and provenance](winoground_results.json)

**Table 4.** Winoground scores with passing groups out of 400 in parentheses.

| Model | Text | Image | Group |
| :---- | ----: | ----: | ----: |
| E0 (pretrained CLIP) | 31.25% (125) | 11.00% (44) | 8.75% (35) |
| E1 (plain fine-tuning) | 32.00% (128) | 9.25% (37) | 6.75% (27) |
| E2 (spatial hard negatives) | 32.75% (131) | 10.75% (43) | 6.50% (26) |

#### Paired outcomes and role swaps

E2 passed three more groups on Text and six more on Image. At the Group level it corrected five E1 failures and lost six E1 passes, leaving 26 passes to E1’s 27 (two-sided exact McNemar p = 1.000). Both captions still favored the same image in 346 groups under E2, down from 354 under E1. Each such group fails Image and therefore Group. Pretrained CLIP passed 35 complete groups. [Paired decisions and scores](winoground_e1_e2.json)

To test negatives that keep the same words but swap their roles, we matched image batches and positive captions across training conditions within each seed. Each run saw all 145,000 Flickr30K captions once over five epochs. The table gives Group passes out of 400.

| Training negatives | Seed 5489 | Seed 5490 |
| :---- | ----: | ----: |
| Spatial substitutions (five-epoch E2 control) | 27 | 26 |
| 8,838 spatial substitutions and 2,046 role swaps | 28 | 28 |
| 2,046 role swaps only | 28 | 28 |
| 2,726 role swaps only | 29 | 24 |

With 2,046 role swaps, removing the spatial substitutions changed which groups passed. For each seed, four became passes and four became failures, leaving 28 passes. Adding 680 swaps gained two and lost one for seed 5489 (7.00% to 7.25%, p = 1.000). For seed 5490, it gained none and lost four (7.00% to 6.00%, p = 0.125). The larger set changed both the number and mix of negatives and gave no consistent gain on the same 400 groups. [Full results](winoground_role_swap_results.json) · [Per-group similarities](winoground_role_swap_scores.csv) · [Reproduction instructions](WINOGROUND_REPRODUCTION.md)

### Text-side LoRA pilot

The LoRA and plain runs started from the same weights and kept the image encoder frozen. On Apple MPS, each used one epoch on 3,000 images and 15,000 captions, with seed 5489, 188 AdamW updates, and weight decay 0.01. We gave each retrieval direction equal weight and computed I2T loss separately for each caption position. The learning rates were 1e-5 for plain fine-tuning and 1e-4 for LoRA.

**Table 5.** LoRA pilot on the fixed Flickr30K validation split with 1,014 images and 5,070 captions. Each recall cell reports R@1, R@5, and R@10, in that order.

| Method | Trainable parameters | T2I recall | I2T recall |
| --- | ---: | ---: | ---: |
| Ordinary text fine-tuning | 63,428,097 | 65.94% / 87.95% / 93.14% | 84.91% / 97.44% / 98.82% |
| Text-side LoRA | 196,609 | 66.27% / 88.15% / 93.23% | 82.84% / 96.94% / 98.72% |

LoRA trained 0.31% as many parameters as plain fine-tuning. On validation, it gained 0.34 percentage points in T2I R@1 and lost 2.07 points in I2T R@1. Reruns on Apple MPS matched the scores and parameter counts. [Reproduction output](flickr30k_lora_pilot_results.json)

### Retrieval performance across image clusters

We fit eight K-means clusters to normalized 512-dimensional features from 3,000 training images, using the frozen OpenAI image encoder on CPU, seed 5489, and ten initializations. Each of the 1,000 test images joined its nearest training cluster. Both models still searched the full gallery. We tallied T2I hits by the labeled image’s cluster and I2T hits by the query image’s cluster.

**Table 6.** R@1 by cluster. Arrows show E0 → E1. Changes use unrounded hit counts.

| Cluster | Test images | T2I R@1 | Change (pp) | I2T R@1 | Change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 112 | 59.64% → 74.11% | +14.46 | 78.57% → 91.96% | +13.39 |
| 2 | 104 | 61.35% → 69.23% | +7.88 | 80.77% → 85.58% | +4.81 |
| 3 | 129 | 72.25% → 78.60% | +6.36 | 86.82% → 92.25% | +5.43 |
| 4 | 122 | 57.54% → 64.26% | +6.72 | 78.69% → 88.52% | +9.84 |
| 5 | 184 | 52.50% → 59.89% | +7.39 | 69.57% → 84.78% | +15.22 |
| 6 | 72 | 54.72% → 60.83% | +6.11 | 72.22% → 76.39% | +4.17 |
| 7 | 167 | 66.35% → 75.45% | +9.10 | 89.82% → 89.82% | +0.00 |
| 8 | 110 | 47.82% → 64.73% | +16.91 | 68.18% → 79.09% | +10.91 |

![Four representative test images per Flickr30K cluster](flickr30k_cluster_representatives.jpg)

**Figure 3.** Four test images nearest the center of each cluster.

All eight clusters improved at T2I R@1. Cluster 8, whose nearest examples include skiing and swimming, gained the most (16.91 points). The largest I2T gain came in cluster 5 (15.22 points), which includes street scenes. Cluster 7 stayed at 89.82%. [Cluster counts](flickr30k_clustering_results.json) · [Analysis script](../../scripts/flickr30k_cluster.py)

### Three-fold learning-rate selection

We drew 3,000 training images with seed 5489 and kept each image and its captions in the same fold. Each run started from the OpenAI checkpoint, trained for one epoch on 2,000 images, and validated on the other 1,000 images and their 5,000 captions. On Apple MPS, we used AdamW with weight decay 0.01, batch size 64, and 32 updates. We ranked the learning rates by mean R@1 across directions and folds.

**Table 7.** Each fold shows T2I R@1 / I2T R@1. The sample SD is across the three fold means.

| Learning rate | Fold 1 | Fold 2 | Fold 3 | Mean R@1 | SD (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5e-6 | 66.04% / 83.60% | 65.68% / 82.90% | 66.98% / 84.20% | 74.90% | 0.65 |
| 1e-5 | 65.26% / 81.60% | 64.06% / 82.10% | 65.98% / 83.30% | 73.72% | 0.82 |

The 5e-6 rate had the higher mean in every fold. A one-epoch refit on all 3,000 sampled images reached **65.50% / 88.68% / 94.02%** T2I R@1/5/10 and **82.50% / 97.20% / 99.10%** I2T on the 1,000-image test gallery. Table 2 reports the separate 29,000-image run with three epochs at 1e-5. [Fold results](flickr30k_e1_cv_results.json) · [Refit test results](flickr30k_e1_cv_refit.json)

### Text feature fusion

For fusion, we averaged the unit E0 and E1 caption vectors with a weight on E1 and normalized the result. Image features stayed fixed. Of the three E1 weights tested on 1,014 validation images (0.25, 0.50, 0.75), 0.75 gave the highest mean R@1 (78.97%). We evaluated that weight on the same test gallery as E0 and E1.

**Table 8.** Test retrieval by caption feature representation. Each recall cell reports R@1, R@5, and R@10.

| Text representation | T2I recall | I2T recall |
| --- | ---: | ---: |
| E0 | 59.34% / 84.08% / 90.28% | 78.50% / 95.00% / 98.30% |
| E1 | 68.60% / 90.20% / 94.86% | 86.70% / 96.80% / 98.90% |
| fusion | 69.30% / 90.72% / 95.22% | 86.60% / 97.80% / 99.10% |

Fusion gained 0.70 points at T2I R@1 and lost 0.10 at I2T R@1 relative to E1. R@5 and R@10 rose in both directions. The fused caption features require both text encoders. [Validation and test results](flickr30k_text_fusion_results.json)

### Supplementary small-scale local experiments

For the local comparison, E1–E3 used the first 3,000 training images and 500 validation images in Flickr30K streaming order. All four models shared the test gallery of 1,000 images and 5,000 captions and the same 400 Winoground groups. The pinned export reproduces the original split manifests. [Data and run records](FLICKR30K_LOCAL_REPRODUCTION.md)

**Table S1.** Local training settings. E1–E3 start from the same CLIP weights, keep the image encoder frozen, and select the checkpoint by the sum of validation R@1 across directions. All three use seed 5489.

| Model | Training supervision | Epochs | Batch size | Learning rate | Best epoch | Training and validation time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E0 | Pretrained weights | — | — | — | — | — |
| E1 | Standard symmetric contrastive loss on 3,000 images | 3 | 64 | 1e-5 | 3 | 102.99 s |
| E2 | E1 supervision plus spatial margin loss, weight 0.5 and margin 0.1 | 3 | 64 | 1e-5 | 2 | 110.62 s |
| E3 | 1,000 composite pairs constructed from the 3,000-image subset, alternating with ordinary single-image training | 2 | 16 | 1e-6 | 2 | 123.55 s |

Timing starts after feature caching, epoch-zero validation, and the initial checkpoint write. It includes the training epochs, their validation passes, and checkpoint updates. AdamW weight decay was 0.01 for E1 and E2. E3 used 0.10 and betas (0.9, 0.98).

#### Local CLIC-inspired strategy

E3 takes the first 1,000 training images as anchors and pairs each with a randomly chosen image from the training subset. The two images occupy equal-width panels before standard CLIP preprocessing.

Two of the four positive descriptions concatenate the images’ first captions in opposite orders. The other two use different original captions. To make a negative, the rule swaps distinct words of at least four letters from the first captions while excluding a fixed list of frequent words. It generated a negative for all 1,000 pairs.

The composite update uses three loss terms.

```math
L_{composite}=0.5L_{multi-positive}+0.5L_{negative}+L_{order}.
```

The first term averages a symmetric CLIP loss for each of the four positives. The second applies softplus to the difference between scaled negative and positive similarities, averaged over valid pairs and all four positives. The third measures the Euclidean distance between the unit embeddings for the two opposite caption orders. It treats reordering the two complete captions as equivalent and leaves the order within each caption intact.

After each composite update, E3 takes a standard CLIP step on the anchor image and its first caption. Peleg et al. use part-of-speech tags to select swaps and train on larger sets with detailed captions. [CLIC paper](https://arxiv.org/abs/2505.24424v2)

**Table S2.** Local Flickr30K test recall in percent. E1, E2, and E3 start independently from E0.

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 — Original CLIP | 59.34 | 84.08 | 90.28 | 78.50 | 95.00 | 98.30 |
| E1 — Standard fine-tuning | 66.06 | 88.78 | 93.86 | 83.50 | 96.30 | 98.90 |
| E2 — Spatial hard negatives | 66.20 | 88.62 | 93.84 | 82.50 | 96.70 | 99.10 |
| E3 — Local CLIC adaptation | 60.16 | 85.06 | 91.28 | 79.10 | 95.60 | 99.00 |

**Table S3.** Local Winoground scores. The last column converts Group percentages into counts out of 400.

| Model | Text | Image | Group | Correct groups |
| --- | ---: | ---: | ---: | ---: |
| E0 — Original CLIP | 31.25% | 11.00% | 8.75% | 35/400 |
| E1 — Standard fine-tuning | 29.75% | 11.00% | 6.50% | 26/400 |
| E2 — Spatial hard negatives | 30.50% | 12.00% | 7.50% | 30/400 |
| E3 — Local CLIC adaptation | 31.25% | 10.75% | 8.50% | 34/400 |

#### Interpretation of the local progression

Plain fine-tuning raised local R@1 by 6.72 percentage points for T2I and 5.00 for I2T. Winoground Group passes fell from 35 to 26. The Flickr30K gains are consistent with better alignment of the sampled captions to the fixed image features.

Adding spatial negatives raised T2I R@1 by 0.14 points and lowered I2T R@1 by 1.00 point. E2 passed four more Winoground groups than E1 in this run and one fewer in the larger CUDA run. The runs used different training sizes, validation splits, and checkpoints. In the local run, the spatial rules could edit 1,029 of 15,000 captions across 722 images.

E3 passed 34 Winoground groups, one fewer than E0. Its Flickr30K R@1 in both directions sat between pretrained CLIP and the other two fine-tuned models. Resizing a composite can hide visual details, and an automatic word swap can produce an awkward sentence or one that still fits the image. To isolate the contribution of the composite loss, a follow-up could fix the optimizer, batch size, and update count across seeds.

The local Winoground logs contain aggregate scores. The archived paired analysis uses per-group records. [Local logs and scores](flickr30k_local/) · [Source and reproduction commands](FLICKR30K_LOCAL_REPRODUCTION.md)

## Discussion and Limitations

### How fine-tuning changed the rankings

The largest gains came at rank one. The pretrained model already reached 90.28% at T2I R@10 and 98.30% at I2T R@10.

For a caption about pedestrians and street performers, fine-tuning moved the labeled image from rank 31 to rank 1. The labeled image for children holding hands by a shore fell from rank 1 to rank 10. With one labeled image per caption, another plausible match still counts as a miss.

### Coverage of spatial hard negatives

The spatial rules could edit 9,857 of 145,000 training captions (6.80%). Which edits entered training depended on the sampled captions. A reversal can still describe a scene with several objects, so the margin can penalize a valid caption. Both limited coverage and label noise could help explain the small changes in recall. [Rule coverage](winoground_results.json)

### Scope and limitations

The full-data result comes from one fixed split and seed 5489. The three-fold experiment used the same seed and varied the validation fold within the training subset.

## Implementation and Reproducibility

The `src/clip_retrieval` package reads the input paths, checkpoint, and device from YAML. It records input hashes and package versions in `run.json`. The archived `train_plain.py` produced the full-data E1 checkpoint. The current evaluator reproduces its six test recall scores. [Source](../../src/clip_retrieval/) · [Archived training code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)

The setup script installs the environment and runs the 49 tests. The code passes Ruff checks. [Setup script](../../scripts/setup_project.py)

## Conclusion

Plain text-tower fine-tuning gave the clearest first-rank gain in both directions on Flickr30K. Fusion gave the highest T2I R@1 in the full-data comparison, with a small I2T drop and the cost of running both text encoders.

Pretrained CLIP remained ahead on Winoground Group in both comparisons. The local CLIC-inspired run came within one group of that baseline, with smaller first-rank gains on Flickr30K than E1 or E2.

## **Team contributions**

| Name | EID | Contribution | Share |
| :---- | :---- | :---- | ----: |
| Chen_Junjie |  | E3 method design, training, validation, and analysis |  |
| Junyi LUO | junyiluo2 | Bidirectional retrieval implementation using pretrained CLIP, full-data E1 reproduction and evaluation, cross-validation, LoRA and feature analysis, report writing, and code packaging. |  |
| **Total** |  |  |  |

## References

1. A. Radford et al., “Learning transferable visual models from natural language supervision,” in *Proceedings of the 38th International Conference on Machine Learning*, PMLR, vol. 139, pp. 8748–8763, 2021. [PMLR](https://proceedings.mlr.press/v139/radford21a.html)
2. ML Foundations, *OpenCLIP*, version 4.2.2. [Source code](https://github.com/mlfoundations/open_clip) · [PyPI release](https://pypi.org/project/open-clip-torch/4.2.2/)
3. CS5489 project team, *CS5489-G21*, archived CUDA training code and evaluation records, commit 8809f0e. [Archived experiment](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)
4. P. Young, A. Lai, M. Hodosh, and J. Hockenmaier, “From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions,” *Transactions of the Association for Computational Linguistics*, vol. 2, pp. 67–78, 2014. [ACL Anthology](https://aclanthology.org/Q14-1006/)
5. AnyModal, *Flickr30K* Parquet mirror, revision 4e67daf. [Pinned dataset](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)
6. CS5489 project team, *CS5489-G21*, application code, experiment records, and reproduction scripts, commit 19e9dc0. [Code submission snapshot](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/19e9dc0fb99acfe5c3d746da8f31c3a9f03d3cb0)
7. T. Thrush et al., “Winoground: Probing vision and language models for visio-linguistic compositionality,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 5238–5248, 2022. [CVF paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf) · [arXiv](https://arxiv.org/abs/2204.03162)
8. E. J. Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” in *International Conference on Learning Representations*, 2022. [Author record](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/) · [arXiv](https://arxiv.org/abs/2106.09685)
9. A. Peleg, N. D. Singh, and M. Hein, “Advancing Compositional Awareness in CLIP with Efficient Fine-Tuning,” in *Advances in Neural Information Processing Systems*, vol. 38, 2025. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/526bed91b080ef0cf7f23747215e6353-Abstract-Conference.html) · [arXiv v2](https://arxiv.org/abs/2505.24424v2)

## Appendix. Data and Reproduction Commands

We reproduced the three split manifests from pinned Parquet shards and matched their SHA-256 hashes to the original runs. The guide gives the data preparation, training, and evaluation commands. [Reproduction guide](FLICKR30K_REPRODUCTION.md) · [Data and checkpoint hashes](flickr30k_results.json)
