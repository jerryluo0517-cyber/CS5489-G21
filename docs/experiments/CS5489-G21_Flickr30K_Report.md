# **Image Retrieval with Natural Language**

# **CLIP Fine-Tuning for Bidirectional Retrieval on Flickr30K**

CS5489-G21 Course Project Report \| Machine Learning: Algorithms and Applications · City University of Hong Kong, 2026/27 Semester A

# **Summary**

We built a bidirectional image–text retrieval system using pretrained OpenAI CLIP features, fine-tuning the text encoder while keeping the image encoder frozen. On the Flickr30K test set, Recall@1 rose from 59.34% to 68.60% for text-to-image (T2I) search and from 78.50% to 86.70% for image-to-text (I2T) search.

Spatial-relation hard negatives (E2) yielded small gains at R@5 and R@10 in the archived Flickr30K comparison, with lower R@1. A separate validation pilot found that LoRA used 0.31% as many trainable parameters as ordinary text fine-tuning, with a 0.34 percentage-point gain in T2I R@1 and a 2.07-point decline in I2T R@1. On Winoground, the Group scores for E0, E1, and E2 were 8.75%, 6.75%, and 6.50%.

Three-fold cross-validation on 3,000 training images selected a learning rate of 5e-6 for the one-epoch E1 setting. On Flickr30K, E1 improved T2I R@1 across all eight image clusters. Fusing the original and fine-tuned text vectors improved T2I R@1 by 0.70 percentage points over full E1 and lowered I2T R@1 by 0.10 points.

# **Project Goals and Retrieval Task**

Dual-encoder models like [CLIP](https://proceedings.mlr.press/v139/radford21a.html) map images and text into a shared embedding space via large-scale contrastive pretraining. Because gallery embeddings can be precomputed, a single cosine-similarity matrix supports both T2I and I2T retrieval.

Let the gallery contain M unique images x₁, …, x\_M, each paired with five human-written captions Cᵢ \= {c\_{i1}, …, c\_{i5}}. For a T2I query c\_{ij}, the ground truth is xᵢ; for an I2T query xᵢ, all five captions in Cᵢ are positives. Rows represent images and columns represent captions. T2I ranks images within the query caption’s column, and I2T ranks captions within the query image’s row.

Using the published OpenAI checkpoint as our zero-shot baseline and initialization, we investigate four questions:

1. Can text-only fine-tuning adapt CLIP to Flickr30K while the image encoder remains fixed?  
2. How does a spatial-relation margin loss affect Recall@1 versus deeper cutoffs (Recall@5, Recall@10)?  
3. How do the pretrained and Flickr30K-adapted models transfer to the Winoground compositionality benchmark?
4. How much retrieval performance does text-side LoRA retain with fewer trainable parameters?

# **Methods**

# **CLIP contrastive pretraining**

[CLIP](https://proceedings.mlr.press/v139/radford21a.html) jointly trains an image encoder f\_θ and a text encoder g\_φ on 400 million web image–text pairs. Given a minibatch of N matched pairs {(xᵢ, cᵢ)} for i \= 1, …, N, their L2-normalized embeddings are:

![Equation (1). The image and caption embeddings are each divided by their Euclidean norm.](equations/01-normalized-embeddings.svg)

The N × N logit matrix S has entries:

![Equation (2). S_ij equals alpha times the dot product of v_i and t_j. Alpha equals exp(s) and 1 divided by tau.](equations/02-clip-logits.svg)

where s is a learnable logit-scale parameter and τ is the temperature. Diagonal entries represent matched pairs and off-diagonal entries act as in-batch negatives. The symmetric cross-entropy loss is:

![Equation (3). The CLIP objective averages the image-to-text and text-to-image cross-entropy losses.](equations/03-contrastive-loss.svg)

While α sharpens the softmax distribution and its gradients during training, it does not affect inference-time cosine rankings.

# **Zero-shot baseline and text-tower adaptation**

* **E0 (Zero-shot baseline):** Evaluates the frozen OpenAI ViT-B-32-quickgelu checkpoint via [OpenCLIP](https://github.com/mlfoundations/open_clip) using cosine similarity over 512-dimensional embeddings.  
* **E1 (Text-tower fine-tuning):** Initializes from E0, freezes the image encoder, and trains the text encoder and logit scale. Image features are precomputed and cached. Each training step samples one of the five captions per image and optimizes Eq. (3), keeping one diagonal positive per image while exposing alternate phrasings across epochs. Evaluation retains all five captions.

# **Spatial-relation hard-negative loss**

* **E2 (Spatial margin):** Augments Eq. (3) with a margin loss on captions containing reversible spatial relations (e.g., above vs. below). For each eligible caption cᵢ, the training script generates a minimally edited negative cᵢ⁻ with normalized embedding tᵢ⁻. Over the eligible subset H in a batch, the margin term is:

![Equation (4). The spatial margin loss averages the positive part of the margin minus the matched score plus the reversed-caption score.](equations/04-spatial-margin.svg)

where \[a\]₊ \= max(a, 0\) and m is the margin. The total objective is L\_CLIP \+ λ L\_margin. The margin applies only to eligible descriptions. By holding the named entities and most of the wording fixed, the comparison tests whether explicit supervision on spatial relations improves ranking. A rule-generated reversal can still be ambiguous when both readings are plausible ([CS5489-G21 archived experiment code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)).

## **Text-side low-rank adaptation**

Low-rank adaptation (LoRA) freezes the pretrained weights and learns a low-rank update to selected weight matrices. We add separate rank-8 updates to the query and value projections in each CLIP text attention block and scale the updates by alpha divided by rank, with alpha set to 16. We train the low-rank weights and the logit scale. The pretrained image and text weights stay fixed. This tests whether a smaller set of trainable parameters can adapt retrieval to Flickr30K. [LoRA paper](https://arxiv.org/abs/2106.09685)

# **Data and Experimental Setup**

# **Dataset and provenance**

We use [Flickr30K](https://aclanthology.org/Q14-1006/) original\_alt\_text captions extracted from the pinned [AnyModal/flickr30k Parquet mirror](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872) (revision 4e67dafc) with RGB images saved at JPEG quality 95; unlike [Flickr30K Entities](https://openaccess.thecvf.com/content_iccv_2015/html/Plummer_Flickr30k_Entities_Collecting_ICCV_2015_paper.html), we evaluate strictly on image-level pairs. Splits are disjoint by image ID:

* **Train:** 29,000 images / 145,000 captions  
* **Validation:** 1,014 images / 5,070 captions  
* **Test:** 1,000 images / 5,000 captions (manifest SHA-256 prefix b0b1c667; full digest in the appendix and [CS5489-G21 repository](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/e1a89fd9c6fc69eea402eb3ba6d498bee376fa2c))

Pre-tokenization word counts are consistent across splits: median 11 words (IQR 9–15, 95th percentile 22), with means of 12.26 (train), 12.45 (validation), and 12.34 (test), as shown in Fig. 1  

![Word-count distribution of Flickr30K captions across data splits](flickr30k_caption_length_distribution.png)

***Figure 1\.** Normalized word-count distributions for Flickr30K captions across train (145,000), validation (5,070), and test (5,000) splits. The final bin groups captions of 29 words or more.*

## **Evaluation protocol**

We report Recall@K for K ∈ {1, 5, 10}. For query q, let r\_q be the rank of its highest-ranked ground-truth match; over query set Q, we compute

![Equation (5). Recall at K is the fraction of queries with a labeled match at rank K or better.](equations/05-recall-at-k.svg)

T2I evaluates 5,000 caption queries against 1,000 images; I2T evaluates 1,000 image queries against 5,000 captions, succeeding when any of the image's five captions appears in the top K. All comparisons share the exact candidate pool, preprocessing, tokenizer, and deterministic tie handling.

## **Training and checkpoint selection**

Local E0 and E1 runs use Apple MPS. E1 trains for 3 epochs with AdamW (learning rate 10⁻⁵, weight decay 0.01, batch size 64, seed 5489), taking \~1,106 seconds after image feature caching. We select the checkpoint maximizing the sum of validation T2I and I2T R@1 (epoch 3\) and evaluate it against E0 on the test split.  
Archived cluster runs compare E1 and E2 on CUDA under the same model, splits, learning rate, batch size, seed, and 3-epoch schedule (both selecting epoch 3\) ([CS5489-G21 archived cluster evaluation](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)), with m \= 0.10 and λ \= 0.50 for E2.

# **Experimental Results**

## **Local E1 validation and test performance**

Validation performance improves steadily through epoch 3 (Table 1). On the held-out test split (Table 2), E1 outperforms E0 across all cutoffs, with the largest gains at R@1 (+9.26 pp for T2I, \+8.20 pp for I2T).  
**Table 1\.** Local E1 validation history on the fixed validation split.

| Epoch | T2I R@1 | I2T R@1 |
| :---- | ----: | ----: |
| 0 (E0) | 61.30% | 79.88% |
| 1 | 68.54% | 84.81% |
| 2 | 70.14% | 86.00% |
| 3 (selected) | **70.67%** | **86.49%** |

**Table 2\.** Held-out Flickr30K retrieval for local E0 and E1. Change denotes E1 minus E0.

| Direction | Metric | E0 | E1 | Change (pp) |
| :---- | :---- | ----: | ----: | ----: |
| T2I | R@1 | 59.34% | **68.60%** | \+9.26 |
| T2I | R@5 | 84.08% | 90.20% | \+6.12 |
| T2I | R@10 | 90.28% | 94.86% | \+4.58 |
| I2T | R@1 | 78.50% | **86.70%** | \+8.20 |
| I2T | R@5 | 95.00% | 96.80% | \+1.80 |
| I2T | R@10 | 98.30% | 98.90% | \+0.60 |

Query-level analysis (Fig. 2\) shows that aggregate gains mask substantial rank turnover. Among 5,000 T2I queries, 744 move from miss to hit and 281 regress from hit to miss (+463 net hits; 2,686 hit in both, 1,289 miss in both). Among 1,000 I2T queries, 120 move from miss to hit and 38 regress (+82 net hits; 747 hit in both, 95 miss in both).  

![Paired R@1 transitions between local E0 and E1](flickr30k_top1_transitions.png)

***Figure 2\.** Paired R@1 transitions between local E0 and E1. Bar lengths show query proportions; labels show query counts.*

## **Archived hard-negative comparison**

To control for hardware differences (MPS vs. CUDA), Table 3 compares E2 against the matched CUDA E1 run. E2 shifts T2I recall by −0.06 pp (R@1), \+0.16 pp (R@5), and \+0.30 pp (R@10), and I2T recall by −1.00 pp (R@1), \+0.20 pp (R@5), and \+0.10 pp (R@10). At R@1, this corresponds to a net drop of 3 T2I queries and 10 I2T queries.  
**Table 3\.** Historical cluster method comparison on the same Flickr30K test manifest. All scores are percentages.

| Model | Direction | R@1 | R@5 | R@10 |
| :---- | :---- | ----: | ----: | ----: |
| E1 | T2I | 68.66 | 90.18 | 94.86 |
| E2 | T2I | 68.60 | 90.34 | 95.16 |
| E1 | I2T | 86.70 | 96.80 | 98.90 |
| E2 | I2T | 85.70 | 97.00 | 99.00 |

## **Transfer to Winoground**

We re-scored archived CUDA similarity matrices for E0, E1, and E2 across all 400 groups of the [Winoground](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf) test split ([archived cluster evaluation](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)). Each group pairs two images and two captions: Text passes when both images rank their matching caption higher, Image passes when both captions rank their matching image higher, and Group requires both under strict inequalities. [Scores and provenance](winoground_results.json)  
**Table 4\.** Winoground results from archived CUDA predictions. Each value includes the number of passing groups out of 400\.

| Model | Text | Image | Group |
| :---- | ----: | ----: | ----: |
| E0 (pretrained CLIP) | 31.25% (125) | 11.00% (44) | 8.75% (35) |
| E1 (plain fine-tuning) | 32.00% (128) | 9.25% (37) | 6.75% (27) |
| E2 (spatial hard negatives) | 32.75% (131) | 10.75% (43) | 6.50% (26) |

#### ***Analysis***

## **Text-side LoRA pilot**

We compared LoRA with ordinary text-encoder fine-tuning on Apple MPS. Both runs started from the same pretrained checkpoint, kept the image encoder frozen, and used the same 3,000 training images and 15,000 captions. Each run used seed 5489, one epoch, 188 AdamW updates, weight decay 0.01, and equal weights for the two contrastive directions. Both encoded all five captions per image and computed the image-to-text cross-entropy separately for each caption position, with one correct caption per image in each position. The learning rate was 1e-5 for ordinary fine-tuning and 1e-4 for LoRA.

**Table 5.** LoRA pilot on the fixed Flickr30K validation split with 1,014 images and 5,070 captions. Each recall cell reports R@1, R@5, and R@10, in that order.

| Method | Trainable parameters | T2I recall | I2T recall |
| --- | ---: | ---: | ---: |
| Ordinary text fine-tuning | 63,428,097 | 65.94% / 87.95% / 93.14% | 84.91% / 97.44% / 98.82% |
| Text-side LoRA | 196,609 | 66.27% / 88.15% / 93.23% | 82.84% / 96.94% / 98.72% |

A rerun of both arms on Apple MPS reproduced all reported recall scores and trainable parameter counts. [Reproduction output](flickr30k_lora_pilot_results.json)

## **Retrieval performance across image clusters**

We used K-means to examine where text fine-tuning helped. Using seed 5489, we sampled 3,000 Flickr30K training images, encoded them on CPU with the frozen OpenAI CLIP image encoder, and fitted eight clusters with ten initializations on the normalized 512-dimensional features. Each of the 1,000 test images was assigned to its nearest training cluster center. Both E0 and E1 used the same image features and cluster assignments. We ranked the full test gallery and then grouped the queries by the correct image for T2I and the input image for I2T.

**Table 6.** R@1 by image cluster for local E0 and E1. The arrows show E0 to E1, and changes in percentage points are computed from the unrounded hit counts.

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

**Figure 3.** The four test images closest to each cluster center among the test images assigned to that cluster.

T2I R@1 rose in all eight clusters. The largest gain was in cluster 8 (+16.91 pp), whose representatives include skiing, swimming, and other sports. I2T showed a different pattern. Cluster 5, whose representatives include urban street scenes, gained 15.22 pp, while cluster 7 stayed at 89.82%. These examples describe the nearest images to the centers. The clusters are defined by CLIP embeddings, so their scores describe variation across groups of queries rather than performance on labeled scene categories. [Cluster counts and provenance](flickr30k_clustering_results.json) · [Analysis script](../../scripts/flickr30k_cluster.py)

## **Three-fold learning-rate selection**

We sampled 3,000 distinct images from the Flickr30K training split using seed 5489. We assigned entire images and their five captions to three disjoint folds. For each of the two learning rates, we reset the model to the same OpenAI checkpoint and trained the text encoder and logit scale for one epoch on the other 2,000 images. On Apple MPS, each run used AdamW with weight decay 0.01, batch size 64, and 32 updates. The 1,000 images in each held-out fold and their 5,000 captions formed its retrieval gallery. The selection criterion was the mean of T2I and I2T R@1 averaged over folds.

**Table 7.** Validation scores by learning rate. Each fold cell shows T2I R@1 / I2T R@1. The last column is the sample standard deviation of the three directional means.

| Learning rate | Fold 1 | Fold 2 | Fold 3 | Mean R@1 | SD (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5e-6 | 66.04% / 83.60% | 65.68% / 82.90% | 66.98% / 84.20% | 74.90% | 0.65 |
| 1e-5 | 65.26% / 81.60% | 64.06% / 82.10% | 65.98% / 83.30% | 73.72% | 0.82 |

The 5e-6 setting had the higher mean in each fold. After locking it, we refit on all 3,000 sampled training images for one epoch and evaluated on the fixed 1,000-image test gallery. Its R@1 / R@5 / R@10 were **65.50% / 88.68% / 94.02%** for T2I and **82.50% / 97.20% / 99.10%** for I2T. Table 2 reports the original 29,000-image, three-epoch E1 run at 1e-5. The cross-validation result supports the smaller learning rate under this subset and training budget. [Fold results](flickr30k_e1_cv_results.json) · [Refit test results](flickr30k_e1_cv_refit.json)

## **Text feature fusion**

E0 and E1 share a frozen image encoder. We represent each caption by a weighted average of its original and fine-tuned normalized text vectors, then normalize the average for cosine scoring. We tested E1 weights of 0.25, 0.50, and 0.75 on the original 1,014-image validation split and selected 0.75, which gave the highest mean of the two directional R@1 scores among the mixtures (78.97%). We evaluated the selected mixture on the same test candidates as E0 and E1.

**Table 8.** Test retrieval by caption feature representation. Each recall cell reports R@1, R@5, and R@10.

| Text representation | T2I recall | I2T recall |
| --- | ---: | ---: |
| E0 | 59.34% / 84.08% / 90.28% | 78.50% / 95.00% / 98.30% |
| E1 | 68.60% / 90.20% / 94.86% | 86.70% / 96.80% / 98.90% |
| fusion | 69.30% / 90.72% / 95.22% | 86.60% / 97.80% / 99.10% |

The mixture improved T2I R@1 by 0.70 percentage points over E1 and reduced I2T R@1 by 0.10 points. Its R@5 and R@10 were higher in both directions. This is a comparison of representations on one fixed test split. At inference, fusion uses outputs from both text encoders. [Validation selection and test results](flickr30k_text_fusion_results.json)

# **Discussion and Limitations**

## **Text adaptation drives R@1 gains with query-level turnover**

The frozen image encoder and fixed gallery isolate changes in the text features as the source of the ranking changes. E1 may have adapted to Flickr30K caption phrasing and annotation conventions. The experiment did not measure those effects separately. The gains were largest at R@1, and the high baseline R@10 scores (90.28% T2I, 98.30% I2T) leave less room for improvement at that cutoff.

Individual examples illustrate the turnover in Fig. 2: a query describing pedestrians with street performers improves from rank 31 to rank 1, whereas a query describing two children holding hands by a shore drops from rank 1 to rank 10\. Because Flickr30K treats only one image per caption as positive, some apparent regressions may reflect plausible alternative matches rather than true retrieval errors.

## **Spatial hard negatives trade R@1 for deeper recall**

In the archived comparison, adding E2 changed T2I R@1 by three fewer hits out of 5,000 queries and I2T R@1 by ten fewer hits out of 1,000 queries. Both directions showed small gains at R@5 and R@10. The spatial rule could edit 9,857 of 145,000 training captions (6.80%). This measures rule eligibility. Actual exposure to edits depended on which caption was sampled for each image. Limited coverage and ambiguous reversals are possible explanations for the modest changes. The single run and the aggregate recall metrics do not isolate their effects. [Rule coverage record](winoground_results.json)

## **Parameter efficiency and retrieval trade-off**

LoRA updated 0.31% as many parameters as ordinary text fine-tuning. Its validation R@1 changed by +0.34 percentage points for T2I and −2.07 points for I2T relative to the pilot control. This comparison reflects the specific learning rates used for the two methods and one training seed. The pilot scores describe validation performance after one epoch on the training subset.

## **Scope and limitations**

The full-data local comparison uses one fixed train/validation/test split and one training seed (5489). The three-fold experiment measures variation across folds of a training subset using the same seed. The retrieval results are specific to Flickr30K’s image-level annotations and candidate gallery.

# **Implementation and Reproducibility**

Inference and evaluation are implemented in src/clip\_retrieval/ ([CS5489-G21 repository](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/e1a89fd9c6fc69eea402eb3ba6d498bee376fa2c)). A YAML configuration specifies paths, checkpoints, devices, and deterministic scoring; each run logs resolved inputs, manifest and checkpoint SHA-256 digests, and software versions to run.json. A separate module implements [Winoground](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf)'s Text, Image, and Group metrics.  
The environment setup script (scripts/setup\_project.py), unit test suite (49 passing pytest tests), Ruff checks, and the paired transition figure live on the main branch ([CS5489-G21 repository](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/e1a89fd9c6fc69eea402eb3ba6d498bee376fa2c)). The archived cluster revision (cs5489\_sanitized/project/) contains the full-run training script train\_plain.py ([archived experiment code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)). The local evaluator reproduces all six test recalls from the archived evaluator.

# **Conclusion**

Freezing the image encoder and fine-tuning the text encoder improved all six Flickr30K recall metrics. Full E1 raised R@1 by 9.26 percentage points for text-to-image retrieval and 8.20 points for image-to-text retrieval. The cluster analysis found T2I gains in all eight clusters, with the size of the gain varying across groups. Three-fold cross-validation favored 5e-6 over 1e-5 for the 3,000-image, one-epoch training setting used in that comparison.

E2 improved recall at deeper cutoffs while lowering R@1 in the archived Flickr30K comparison. LoRA reduced the number of trainable parameters to 0.31% of the plain pilot and retained similar T2I R@1, with lower I2T R@1. The validation-selected text mixture raised test T2I R@1 by 0.70 points over full E1 and lowered I2T R@1 by 0.10 points. It requires both text encoders at inference.

## **Team contributions**

| Name | EID | Contribution | Share |
| :---- | :---- | :---- | ----: |
|  |  |  |  |
| **Total** |  |  |  |

# **References**

1\. A. Radford et al., “Learning transferable visual models from natural language supervision,” in Proceedings of the 38th International Conference on Machine Learning, PMLR, vol. 139, pp. 8748–8763, 2021\. [\[Online version\]](https://proceedings.mlr.press/v139/radford21a.html)  
2\. ML Foundations, OpenCLIP, open-source software. [\[Online version\]](https://github.com/mlfoundations/open_clip)  
3\. CS5489 project team, CS5489-G21, archived experiment code and cluster evaluation, commit 8809f0e. [\[Online version\]](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)  
4\. P. Young, A. Lai, M. Hodosh, and J. Hockenmaier, “From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions,” Transactions of the Association for Computational Linguistics, vol. 2, pp. 67–78, 2014\. [\[Online version\]](https://aclanthology.org/Q14-1006/)  
5\. B. A. Plummer, L. Wang, C. M. Cervantes, J. C. Caicedo, J. Hockenmaier, and S. Lazebnik, “Flickr30k Entities: Collecting region-to-phrase correspondences for richer image-to-sentence models,” in Proceedings of the IEEE International Conference on Computer Vision, 2015, pp. 2641–2649. [\[Online version\]](https://openaccess.thecvf.com/content_iccv_2015/html/Plummer_Flickr30k_Entities_Collecting_ICCV_2015_paper.html)  
6\. AnyModal, Flickr30K, Parquet mirror. [\[Online version\]](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)  
7\. CS5489 project team, CS5489-G21, implementation, experiment records, and course report, commit e1a89fd. [\[Online version\]](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/e1a89fd9c6fc69eea402eb3ba6d498bee376fa2c)  
8\. T. Thrush et al., “Winoground: Probing vision and language models for visio-linguistic compositionality,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2022, pp. 5238–5248. [\[Online version\]](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf)

9\. E. J. Hu et al., “LoRA: Low-rank adaptation of large language models,” arXiv:2106.09685, 2021. [\[Online version\]](https://arxiv.org/abs/2106.09685)

# **Appendix. Data and Reproduction Commands**

The reproduction guide starts from a clean checkout and lists the pinned data preparation, checkpoint verification, full E0 and E1 runs, three-fold experiment, matched LoRA pilot, and feature analyses. The exporter regenerated all three manifests in a clean directory from the original Parquet shards. Their SHA-256 values match the recorded splits. [Reproduction guide](FLICKR30K_REPRODUCTION.md) · [Full-run data and checkpoint digests](flickr30k_results.json)
