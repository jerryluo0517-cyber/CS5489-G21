# **Image Retrieval with Natural Language**

# **CLIP Fine-Tuning for Bidirectional Retrieval on Flickr30K**

CS5489-G21 Course Project Report \| Machine Learning: Algorithms and Applications · City University of Hong Kong, 2026/27 Semester A

# **Summary**

Our system uses pretrained CLIP to search for images by caption and captions by image. On Flickr30K, fine-tuning the text encoder raised first-result recall (R@1) from **59.34% to 68.60%** for text-to-image (T2I) search and from **78.50% to 86.70%** for image-to-text (I2T) search. T2I R@1 improved in all eight image clusters.

In the CUDA runs, spatial hard negatives raised R@5 and R@10 slightly and lowered R@1. In a validation pilot, LoRA used 0.31% of the plain run’s trainable parameters. Its T2I R@1 was 0.34 percentage points higher and its I2T R@1 was 2.07 points lower. On Winoground, the Group scores for E0, E1, and E2 were 8.75%, 6.75%, and 6.50%.

Cross-validation selected a learning rate of 5e-6 for a one-epoch run on 3,000 images. Mixing original and fine-tuned text features raised T2I R@1 by 0.70 points and lowered I2T R@1 by 0.10 points compared with full E1.

# **Project Goals and Retrieval Task**

CLIP maps images and text into a shared space. We precompute gallery features and rank candidates by cosine similarity. Each Flickr30K image has five captions. A caption query matches its labeled image, and an image query matches any of its five captions. In the score matrix, T2I ranks images down a caption’s column and I2T ranks captions across an image’s row.

We use the same OpenAI checkpoint for zero-shot retrieval and as the starting point for fine-tuning. We compare plain fine-tuning with spatial hard negatives and LoRA, test a mix of original and fine-tuned text features, and measure transfer on Winoground.

# **Methods**

# **CLIP contrastive pretraining**

OpenAI pretrained CLIP on 400 million web image–text pairs. For a batch of $`N`$ image–caption pairs $`\{(x_i, c_i)\}_{i=1}^{N}`$, the image encoder $`f_\theta`$ and text encoder $`g_\phi`$ produce unit vectors. [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html)

![Equation (1). The image and caption embeddings are each divided by their Euclidean norm.](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/equations/01-normalized-embeddings.svg)

The $`N \times N`$ matrix $`S`$ contains a scaled cosine score for each image–caption pair in the batch.

![Equation (2). S_ij equals alpha times the dot product of v_i and t_j. Alpha equals exp(s) and 1 divided by tau.](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/equations/02-clip-logits.svg)

The learned log-scale parameter is $`s`$ and the temperature is $`\tau`$. The diagonal contains matched pairs. The other entries serve as negatives. CLIP averages cross-entropy in both retrieval directions.

![Equation (3). The CLIP objective averages the image-to-text and text-to-image cross-entropy losses.](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/equations/03-contrastive-loss.svg)

Increasing $`\alpha`$ sharpens the training softmax. At inference, applying the same positive scale to every score preserves the ranking.

## **Architecture of the CLIP backbone**

The selected `ViT-B-32-quickgelu / openai` model has separate image and text encoders, followed by projections into a shared 512-dimensional space. The installed OpenCLIP model configuration specifies the following architecture.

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

The two encoders learn cross-modal alignment through paired training. At query time, cached gallery features support exact retrieval by matrix multiplication. Image-to-text retrieval selects captions already present in the gallery. In the adaptation experiments, freezing the visual tower allows its features to be precomputed while the text tower and logit scale are updated. The architecture details are also documented in the [local presentation](presentation.md).

# **Zero-shot baseline and text-tower adaptation**

- **E0 (zero-shot).** We use the OpenAI ViT-B-32-quickgelu checkpoint through OpenCLIP and rank 512-dimensional features by cosine similarity. [OpenCLIP](https://github.com/mlfoundations/open_clip)
- **E1 (text fine-tuning).** We cache the frozen image features and train the text encoder and logit scale. Each step samples one of the five captions per image and uses Eq. (3). Evaluation uses all five captions.

# **Spatial-relation hard-negative loss**

E2 adds a margin loss to Eq. (3). We reverse a spatial term such as “above” or “below” in each eligible caption $`c_i`$ to create the negative caption $`c_i^{-}`$. Its normalized text feature is $`t_i^{-}`$. The set $`H`$ contains the indices of the edited captions in the batch.

![Equation (4). The spatial margin loss averages the positive part of the margin minus the matched score plus the reversed-caption score.](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/equations/04-spatial-margin.svg)

Here $`[a]_+ = \max(a, 0)`$ and $`m`$ is the margin. The full loss is $`\mathcal{L}_{\mathrm{CLIP}} + \lambda\,\mathcal{L}_{\mathrm{margin}}`$, with $`\lambda`$ setting the margin weight. Swapping the spatial term keeps the objects and most of the wording fixed, so the extra loss targets the edited relation. Some edits produce another plausible caption. [Archived training code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)

## **Text-side low-rank adaptation**

To train fewer parameters, we freeze the pretrained weights and add low-rank updates to the query and value projections in each text attention block. We scale them by $`\alpha_{\mathrm{LoRA}}/r`$ with $`r = 8`$ and $`\alpha_{\mathrm{LoRA}} = 16`$. We train the low-rank weights and logit scale. [LoRA paper](https://arxiv.org/abs/2106.09685)

# **Data and Experimental Setup**

# **Dataset and provenance**

We use the original\_alt\_text captions from the AnyModal Flickr30K Parquet mirror, revision 4e67dafc. We saved RGB images at JPEG quality 95. Image IDs are disjoint across the three splits. [Flickr30K](https://aclanthology.org/Q14-1006/) · [Pinned data](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)

- **Train** — 29,000 images, 145,000 captions
- **Validation** — 1,014 images, 5,070 captions
- **Test** — 1,000 images, 5,000 captions. The manifest SHA-256 starts with b0b1c667. [Full hashes](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_results.json)

Before tokenization, captions have a median of 11 words in each split. The middle half spans 9–15 words, and the 95th percentile is 22. The means are 12.26 for training, 12.45 for validation, and 12.34 for testing (Fig. 1).

![Word-count distribution of Flickr30K captions across data splits](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_caption_length_distribution.png)

***Figure 1\.** Normalized word-count distributions for Flickr30K captions across train (145,000), validation (5,070), and test (5,000) splits. The final bin groups captions of 29 words or more.*

## **Evaluation protocol**

We report R@1, R@5, and R@10. For each query $`q \in Q`$, $`r_q`$ is the rank of its first labeled match.

![Equation (5). Recall at K is the fraction of queries with a labeled match at rank K or better.](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/equations/05-recall-at-k.svg)

T2I ranks 1,000 images for each of 5,000 captions. I2T ranks 5,000 captions for each of 1,000 images. The compared runs share candidates, preprocessing, and tokenization. Ties follow candidate order.

## **Training and checkpoint selection**

We evaluated E0 and E1 on Apple MPS. We trained E1 for three epochs with AdamW, learning rate 1e-5, weight decay 0.01, batch size 64, and seed 5489. Training took about 1,106 seconds after image features were cached. We chose epoch 3 by the sum of validation T2I and I2T R@1.

In the archived CUDA comparison, E1 and E2 shared the model, splits, learning rate, batch size, seed, and three-epoch schedule. Both used epoch 3. E2 used $`m = 0.10`$ and $`\lambda = 0.50`$. [Archived runs](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)

# **Experimental Results**

## **Local E1 validation and test performance**

Validation R@1 rose in both directions through epoch 3. E1 improved all six test scores in Table 2. The largest gains were at R@1, up 9.26 points for T2I and 8.20 for I2T.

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

Figure 2 tracks the same queries before and after fine-tuning. Of 5,000 T2I queries, 744 became hits and 281 became misses, for 463 more hits. Another 2,686 hit in both runs and 1,289 missed in both. Of 1,000 I2T queries, 120 became hits and 38 became misses, for 82 more hits. Another 747 hit in both runs and 95 missed in both.

![Paired R@1 transitions between local E0 and E1](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_top1_transitions.png)

**Figure 2.** R@1 changes from E0 to E1 for the same queries. Bars show proportions and labels give counts.

## **Archived hard-negative comparison**

Compared with E1 in the CUDA runs, E2 gained 0.16 and 0.30 points at T2I R@5 and R@10, and 0.20 and 0.10 points at I2T R@5 and R@10. R@1 fell by 0.06 points for T2I (3 queries) and 1.00 point for I2T (10 queries).

**Table 3.** Flickr30K test recall for the archived CUDA runs, in percent.

| Model | Direction | R@1 | R@5 | R@10 |
| :---- | :---- | ----: | ----: | ----: |
| E1 | T2I | 68.66 | 90.18 | 94.86 |
| E2 | T2I | 68.60 | 90.34 | 95.16 |
| E1 | I2T | 86.70 | 96.80 | 98.90 |
| E2 | I2T | 85.70 | 97.00 | 99.00 |

## **Transfer to Winoground**

We scored the archived E0, E1, and E2 predictions on all 400 Winoground test groups. A group contains two images and two captions. Text requires each image to rank its matching caption higher than the other caption. Image requires each caption to rank its matching image higher. Group requires both. [Winoground paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf) · [Scores and provenance](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/winoground_results.json)

**Table 4.** Winoground scores with passing groups out of 400 in parentheses.

| Model | Text | Image | Group |
| :---- | ----: | ----: | ----: |
| E0 (pretrained CLIP) | 31.25% (125) | 11.00% (44) | 8.75% (35) |
| E1 (plain fine-tuning) | 32.00% (128) | 9.25% (37) | 6.75% (27) |
| E2 (spatial hard negatives) | 32.75% (131) | 10.75% (43) | 6.50% (26) |

#### ***Analysis***

Compared with plain fine-tuning (E1), spatial hard negatives (E2) improved Text by 3 groups and Image by 6, yet Group fell from 27 to 26. Five groups changed from an E1 failure to an E2 success and six changed in the opposite direction (two-sided exact McNemar p = 1.000). Both captions favored the same image in 354 of 400 groups for E1 and 346 for E2. Whenever this happens, the model fails Image and therefore Group. The frozen CLIP baseline passed more complete groups (35) than either fine-tuned model. [Paired decisions and scores](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/winoground_e1_e2.json)

We then tested whether negatives that preserve the words but swap their roles transfer better. In this separate five-epoch experiment, each run saw all 145,000 Flickr30K training captions once. Within each seed, the image batches and positive captions were matched across training conditions. The table gives complete Winoground groups passed out of the same 400.

| Training negatives | Seed 5489 | Seed 5490 |
| :---- | ----: | ----: |
| Spatial substitutions (five-epoch E2 control) | 27 | 26 |
| 8,838 spatial substitutions and 2,046 role swaps | 28 | 28 |
| 2,046 role swaps only | 28 | 28 |
| 2,726 role swaps only | 29 | 24 |

Removing the spatial substitutions left the total at 28 for each seed, although four groups improved and four regressed in each run. Adding 680 more swaps then gained two groups and lost one for seed 5489 (7.00% to 7.25%, p = 1.000), but gained none and lost four for seed 5490 (7.00% to 6.00%, p = 0.125). The larger swap set therefore gave no consistent Group gain across these two seeds. Both seeds were evaluated on the same groups, and the expansion changed both the number and the mix of negatives. [Full results](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/winoground_role_swap_results.json) · [Per-group similarities](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/winoground_role_swap_scores.csv) · [Reproduction instructions](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/WINOGROUND_REPRODUCTION.md)

## **Text-side LoRA pilot**

Both runs used Apple MPS, the same initial weights, a frozen image encoder, and 3,000 training images with 15,000 captions. We used seed 5489, one epoch, 188 AdamW updates, and weight decay 0.01. Both runs weighted the two retrieval directions equally and computed I2T loss separately for each of the five caption positions. The plain run used learning rate 1e-5 and LoRA used 1e-4.

**Table 5.** LoRA pilot on the fixed Flickr30K validation split with 1,014 images and 5,070 captions. Each recall cell reports R@1, R@5, and R@10, in that order.

| Method | Trainable parameters | T2I recall | I2T recall |
| --- | ---: | ---: | ---: |
| Ordinary text fine-tuning | 63,428,097 | 65.94% / 87.95% / 93.14% | 84.91% / 97.44% / 98.82% |
| Text-side LoRA | 196,609 | 66.27% / 88.15% / 93.23% | 82.84% / 96.94% / 98.72% |

Rerunning both methods on Apple MPS reproduced the scores and parameter counts. [Reproduction output](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_lora_pilot_results.json)

## **Retrieval performance across image clusters**

We fit eight K-means clusters on normalized 512-dimensional features from 3,000 training images. We used the frozen OpenAI image encoder on CPU, seed 5489, and ten initializations. We assigned the 1,000 test images to the nearest training centers. E0 and E1 searched the full gallery. We grouped T2I queries by the correct image and I2T queries by the input image.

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

![Four representative test images per Flickr30K cluster](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_cluster_representatives.jpg)

**Figure 3.** Four test images nearest the center of each cluster.

T2I R@1 rose in all eight clusters, with the largest gain in cluster 8 (+16.91 points). Its representative images include skiing and swimming. I2T gained most in cluster 5 (+15.22 points), whose representatives include street scenes, and stayed at 89.82% in cluster 7. [Cluster counts](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_clustering_results.json) · [Analysis script](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/scripts/flickr30k_cluster.py)

## **Three-fold learning-rate selection**

We sampled 3,000 training images with seed 5489 and kept each image and its captions in the same fold. For each learning rate and fold, we started from the OpenAI checkpoint, trained on 2,000 images for one epoch, and validated on 1,000 images and 5,000 captions. The Apple MPS runs used AdamW, weight decay 0.01, batch size 64, and 32 updates. We selected the rate with the highest mean R@1 across directions and folds.

**Table 7.** Validation scores by learning rate. Each fold cell shows T2I R@1 / I2T R@1. The last column is the sample standard deviation of the three directional means.

| Learning rate | Fold 1 | Fold 2 | Fold 3 | Mean R@1 | SD (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5e-6 | 66.04% / 83.60% | 65.68% / 82.90% | 66.98% / 84.20% | 74.90% | 0.65 |
| 1e-5 | 65.26% / 81.60% | 64.06% / 82.10% | 65.98% / 83.30% | 73.72% | 0.82 |

The 5e-6 rate scored higher in all three folds. We fixed that rate and trained for one epoch on all 3,000 sampled images. On the 1,000-image test gallery, R@1/5/10 was **65.50% / 88.68% / 94.02%** for T2I and **82.50% / 97.20% / 99.10%** for I2T. The full E1 run in Table 2 used 29,000 images, three epochs, and learning rate 1e-5. [Fold results](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_e1_cv_results.json) · [Refit test results](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_e1_cv_refit.json)

## **Text feature fusion**

We kept the image features fixed and took a weighted average of the normalized E0 and E1 caption vectors, then normalized the result. On the 1,014-image validation split, we tried E1 weights of 0.25, 0.50, and 0.75. The weight of 0.75 gave the highest mean R@1 (78.97%). We used it on the same test gallery as E0 and E1.

**Table 8.** Test retrieval by caption feature representation. Each recall cell reports R@1, R@5, and R@10.

| Text representation | T2I recall | I2T recall |
| --- | ---: | ---: |
| E0 | 59.34% / 84.08% / 90.28% | 78.50% / 95.00% / 98.30% |
| E1 | 68.60% / 90.20% / 94.86% | 86.70% / 96.80% / 98.90% |
| fusion | 69.30% / 90.72% / 95.22% | 86.60% / 97.80% / 99.10% |

Compared with E1, fusion gained 0.70 points at T2I R@1 and lost 0.10 points at I2T R@1. R@5 and R@10 rose in both directions. Fusion uses both text encoders at inference. [Validation and test results](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_text_fusion_results.json)

## **Supplementary small-scale local experiments**

The local `project/` directory preserves an earlier four-model study, including a CLIC-inspired adaptation. These records add a smaller-budget comparison to the full-data and CUDA experiments above. Local E1/E2 use the first 3,000 training images and first 500 validation images in streaming order. All four local evaluations use 1,000 test images and 5,000 captions, plus 400 Winoground groups. The local dataset revision was unpinned at the time of those experiments. The full-data study above uses a pinned revision, 29,000 training images, and 1,014 validation images.

Local model labels E0–E3 refer to the runs in the following tables. Their selected checkpoints differ from the full-data and archived CUDA runs. In particular, local E1 has T2I R@1 of 66.06% and Winoground Group of 6.50%, while the full-data local E1 has T2I R@1 of 68.60% and the archived E1 has Group of 6.75%. Each value should remain associated with its own protocol.

**Table S1.** Small-scale local training settings. All adapted models start from the original CLIP weights, freeze the image encoder, and select by the sum of bidirectional validation R@1. The seed is 5489.

| Model | Training supervision | Epochs | Batch size | Learning rate | Best epoch | Training time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E0 | Pretrained weights | — | — | — | — | — |
| E1 | Standard symmetric contrastive loss on 3,000 images | 3 | 64 | 1e-5 | 3 | 102.99 s |
| E2 | E1 supervision plus spatial margin loss, weight 0.5 and margin 0.1 | 3 | 64 | 1e-5 | 2 | 110.62 s |
| E3 | 1,000 composite pairs constructed from the 3,000-image subset, alternating with ordinary single-image training | 2 | 16 | 1e-6 | 2 | 123.55 s |

Training times exclude initial downloads, image-feature precomputation, and model loading. E3's recorded field explicitly measures training only. Differences in workload and timing scope limit direct efficiency comparisons.

### **Local CLIC-inspired strategy**

E3 explores supervision that connects multiple visual entities with combined descriptions. The first 1,000 images in the local training subset serve as anchors and are randomly paired with other images from that subset. Each pair occupies equal-width left and right panels, and the composite is encoded using CLIP's standard image preprocessing.

Each composite has four positive descriptions. Two concatenate the images' first captions in opposite orders, and two combine other original captions. A negative swaps different content words between the first captions after excluding common function words. All 1,000 pairs received a generated negative in the saved run.

The composite training objective is

```math
L_{composite}=0.5L_{multi-positive}+0.5L_{negative}+L_{order}.
```

The multi-positive term averages four symmetric CLIP contrastive losses. The negative term applies a softplus penalty to scaled negative-minus-positive similarity, averaged over valid examples and the four positives. The order term minimizes the Euclidean distance between the normalized features of the two positive descriptions whose component-caption order is reversed. This consistency constraint operates on the ordering of two complete descriptions. Within-caption subject, action, and attribute relationships still carry semantic information.

Each composite update is followed by an ordinary single-image CLIP update, maintaining exposure to the standard retrieval input distribution. The local design follows the main CLIC ideas while changing important data-generation details. It uses heuristic word selection, short Flickr30k captions, and a small training budget. The paper uses part-of-speech-aware swaps and substantially larger detailed-caption data. These differences constrain reproduction claims. [CLIC paper](https://arxiv.org/abs/2505.24424)

**Table S2.** Historical small-scale local Flickr30k test recall, in percent. Each row adds a method to the E0/E1/E2/E3 comparison.

| Model | T2I R@1 | T2I R@5 | T2I R@10 | I2T R@1 | I2T R@5 | I2T R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 — Original CLIP | 59.34 | 84.08 | 90.28 | 78.50 | 95.00 | 98.30 |
| E1 — Standard fine-tuning | 66.06 | 88.78 | 93.86 | 83.50 | 96.30 | 98.90 |
| E2 — Spatial hard negatives | 66.20 | 88.62 | 93.84 | 82.50 | 96.70 | 99.10 |
| E3 — Local CLIC adaptation | 60.16 | 85.06 | 91.28 | 79.10 | 95.60 | 99.00 |

**Table S3.** Historical small-scale local Winoground results. Correct groups are derived from the saved Group scores over 400 groups.

| Model | Text | Image | Group | Correct groups |
| --- | ---: | ---: | ---: | ---: |
| E0 — Original CLIP | 31.25% | 11.00% | 8.75% | 35/400 |
| E1 — Standard fine-tuning | 29.75% | 11.00% | 6.50% | 26/400 |
| E2 — Spatial hard negatives | 30.50% | 12.00% | 7.50% | 30/400 |
| E3 — Local CLIC adaptation | 31.25% | 10.75% | 8.50% | 34/400 |

### **Interpretation of the local progression**

**E0 to E1.** Local standard fine-tuning improves T2I R@1 by 6.72 percentage points and I2T R@1 by 5.00 points. A plausible explanation is that text-side adaptation better aligns common Flickr30k descriptions with fixed visual features. Group score decreases from 35 to 26 correct groups. Standard in-batch discrimination may give limited supervision for role reversals or attribute binding, and adaptation to the small caption subset may change transfer behavior. The aggregate metrics leave these mechanisms unresolved.

**E1 to E2.** Local E2 raises T2I R@1 by 0.14 points and lowers I2T R@1 by 1.00 point. Group increases by 1.00 point, corresponding to four additional correct groups, while remaining below E0. Rules can edit 1,029 of 15,000 local training captions, covering 722 images. Limited coverage may restrict the effect. Some reversals also remain true in multi-object scenes, introducing label noise. The mixed metric changes and single seed provide insufficient evidence for a stable gain.

**E2 to E3.** E3 increases Group by 1.00 point relative to E2 and by 2.00 points relative to E1, reaching 34 correct groups. Retrieval R@1 remains below E1/E2 and slightly above E0. Its smaller learning rate, limited updates, and alternating standard training may preserve more of the pretrained alignment. Multi-positive and word-swap supervision may contribute to compositional matching. Component ablations are needed to distinguish these explanations.

Composite resizing can reduce visual detail, and heuristic swaps can be grammatically mismatched or semantically valid. These factors may limit E3's gains. E3 also changes batch size, learning rate, sample construction, and update schedule together. A compute-matched comparison and multiple seeds would be needed to attribute the results to the method. Its Group score differs from E0 by only one group.

The earlier local E2 improves Group relative to its local E1, whereas the archived CUDA E2 decreases Group by one group relative to its corresponding E1. Training scale, validation subset, selected checkpoints, and execution environment vary between these studies. Their differing trends motivate controlled repetitions and careful provenance tracking.

Local sources include [standard training history](results/plain_train.json), [hard-negative history](results/hard_train.json), [CLIC history](results/clic_local_train.json), and the model-specific `flickr30k_*.json` and `winoground_*.json` files in `results/`. The current local evaluator stores aggregate Winoground results. The paired significance analysis in the earlier archived section relies on separate per-group records. A comparable paired analysis of local E3 would require saving per-group similarities and decisions.

# **Discussion and Limitations**

## **How fine-tuning changed the rankings**

E1 changed the text features while keeping the image features and gallery fixed. The gains were largest at rank one. Baseline R@10 was already 90.28% for T2I and 98.30% for I2T.

For the caption about pedestrians and street performers, E1 moved the labeled image from rank 31 to rank 1. For the caption about children holding hands by a shore, it moved the labeled image from rank 1 to rank 10. Each caption has one labeled image, even when other images could fit the description.

## **Spatial hard negatives trade R@1 for deeper recall**

The spatial rule could edit 9,857 of 145,000 training captions (6.80%). The edits used in training depended on the captions sampled for each image. Limited coverage and plausible reversals may help explain the small changes in recall. [Rule coverage](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/winoground_results.json)

## **LoRA parameter efficiency**

LoRA trained 196,609 parameters and the plain run trained 63,428,097. In this pilot, the two methods used different learning rates and shared one seed and one epoch of training.

## **Scope and limitations**

We used seed 5489 for the local full-data run and the three-fold experiment. The full-data run used a fixed split, and cross-validation varied the split within a training subset.

# **Implementation and Reproducibility**

The src/clip\_retrieval package handles inference and evaluation. YAML sets input paths, the checkpoint, and device. The evaluator records inputs, hashes, and package versions in run.json. We used the archived train\_plain.py for full E1. The current evaluator reproduces all six test recall scores from that run. [Source](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/src/clip_retrieval/) · [Archived training code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)

The repository has an environment setup script, 49 passing tests, and Ruff checks. [Setup script](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/scripts/setup_project.py)

# **Conclusion**

Plain text fine-tuning gave the clearest improvement across both retrieval directions. E2 improved recall deeper in the list. LoRA trained fewer parameters and had lower I2T R@1 in validation. Fusion gave the highest T2I R@1 in the E0/E1/fusion comparison and uses both encoders at inference. The three-fold result favors 5e-6 for the one-epoch, 3,000-image setup.

The supplementary small-scale study adds a local CLIC adaptation and shows that improved Flickr30k retrieval can coexist with reduced Winoground Group performance. Its near-baseline CLIC Group score and limited retrieval gain motivate better negative validation and controlled multi-seed ablations.

## **Team contributions**

| Name | EID | Contribution | Share |
| :---- | :---- | :---- | ----: |
| Chen_Junjie |  | E3 method design, training, validation, and analysis |  |
| **Total** |  |  |  |

# **References**

1. A. Radford et al., “Learning transferable visual models from natural language supervision,” in *Proceedings of the 38th International Conference on Machine Learning*, PMLR, vol. 139, pp. 8748–8763, 2021. [PMLR](https://proceedings.mlr.press/v139/radford21a.html)
2. ML Foundations, *OpenCLIP*, version 4.2.2. [Source code](https://github.com/mlfoundations/open_clip) · [PyPI release](https://pypi.org/project/open-clip-torch/4.2.2/)
3. CS5489 project team, *CS5489-G21*, archived experiment code and cluster evaluation, commit 8809f0e. [Archived experiment](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)
4. P. Young, A. Lai, M. Hodosh, and J. Hockenmaier, “From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions,” *Transactions of the Association for Computational Linguistics*, vol. 2, pp. 67–78, 2014. [ACL Anthology](https://aclanthology.org/Q14-1006/)
5. AnyModal, *Flickr30K* Parquet mirror, revision 4e67daf. [Pinned dataset](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)
6. CS5489 project team, *CS5489-G21*, source code, experiment records, and course report, commit d299e01. [Pinned project version](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/d299e0120962b980b35d12d6abf2926fba21d343)
7. T. Thrush et al., “Winoground: Probing vision and language models for visio-linguistic compositionality,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 5238–5248, 2022. [CVF paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf)
8. E. J. Hu et al., “LoRA: Low-rank adaptation of large language models,” arXiv:2106.09685, 2021. [arXiv](https://arxiv.org/abs/2106.09685)

# **Appendix. Data and Reproduction Commands**

The guide covers data preparation, checkpoint verification, training, and evaluation. We rebuilt all three manifests from the pinned Parquet shards and matched their SHA-256 hashes to the original runs. [Reproduction guide](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/FLICKR30K_REPRODUCTION.md) · [Data and checkpoint hashes](https://github.com/jerryluo0517-cyber/CS5489-G21/blob/688a653/docs/experiments/flickr30k_results.json)
