# **Image Retrieval with Natural Language**

# **CLIP Fine-Tuning for Bidirectional Retrieval on Flickr30K**

CS5489-G21 Course Project Report \| Machine Learning: Algorithms and Applications · City University of Hong Kong, 2026/27 Semester A

# **Summary**

We built a bidirectional image–text retrieval system using pretrained OpenAI CLIP features, fine-tuning the text encoder while keeping the image encoder frozen. On the Flickr30K test set, Recall@1 rose from 59.34% to 68.60% for text-to-image (T2I) search and from 78.50% to 86.70% for image-to-text (I2T) search.

In archived cluster runs, adding a spatial-relation hard-negative margin yielded slight gains at Recall@5 and Recall@10 while lowering Recall@1 on Flickr30K. On Winoground, neither E1 nor E2 improves overall Group accuracy (dropping from 8.75% to 6.75% and 6.50%).

A smaller Flickr30K validation experiment compares ordinary text fine-tuning with low-rank adaptation (LoRA). LoRA uses 0.31% as many trainable parameters and yields similar T2I R@1 with lower I2T R@1.

# **Project Goals and Retrieval Task**

Dual-encoder models like [CLIP](https://proceedings.mlr.press/v139/radford21a.html) map images and text into a shared embedding space via large-scale contrastive pretraining. Because gallery embeddings can be precomputed, a single cosine-similarity matrix supports both T2I and I2T retrieval.

Let the gallery contain M unique images x₁, …, x\_M, each paired with five human-written captions Cᵢ \= {c\_{i1}, …, c\_{i5}}. For a T2I query c\_{ij}, the ground truth is xᵢ; for an I2T query xᵢ, all five captions in Cᵢ are positives. T2I ranks image columns given a caption, and I2T ranks caption rows given an image.

Using the published OpenAI checkpoint as our zero-shot baseline and initialization, we investigate three questions:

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

where \[a\]₊ \= max(a, 0\) and m is the margin. The total objective is L\_CLIP \+ λ L\_margin; when H is empty, the margin term is omitted. Preserving entities and phrasing forces the model to rely on the altered spatial relation, though rule-based reversals can introduce ambiguity when both readings are plausible ([CS5489-G21 archived experiment code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)).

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

# **Discussion and Limitations**

## **Text adaptation drives R@1 gains with query-level turnover**

With the image encoder frozen, all ranking improvements in E1 come from adapting the text tower to Flickr30K caption phrasing and annotation conventions. Gains concentrate at R@1 because baseline R@10 scores are already high (90.28% T2I, 98.30% I2T), leaving limited headroom at larger cutoffs.  
Individual examples illustrate the turnover in Fig. 2: a query describing pedestrians with street performers improves from rank 31 to rank 1, whereas a query describing two children holding hands by a shore drops from rank 1 to rank 10\. Because Flickr30K treats only one image per caption as positive, some apparent regressions may reflect plausible alternative matches rather than true retrieval errors.

## **Spatial hard negatives trade R@1 for deeper recall**

Adding the spatial-relation margin alters local score ordering for closely matched candidates, lifting R@5 and R@10 slightly at the expense of R@1. Two factors limit this approach: the margin applies only to captions with reversible spatial phrases, and a frozen global image embedding often captures object identities more strongly than fine-grained spatial relations. In addition, rule-based reversals can be noisy when the reversed caption remains visually plausible.

## **Parameter efficiency and retrieval trade-off**

LoRA updated 0.31% as many parameters as ordinary text fine-tuning. Its validation R@1 changed by +0.34 percentage points for T2I and −2.07 points for I2T relative to the pilot control. This comparison reflects the specific learning rates used for the two methods and one training seed. The pilot scores describe validation performance after one epoch on the training subset.

## **Scope and limitations**

Our local comparison uses a single train/validation/test split and one random seed (5489), and evaluates retrieval strictly under Flickr30K's image-level annotations rather than general visual reasoning.

# **Implementation and Reproducibility**

Inference and evaluation are implemented in src/clip\_retrieval/ ([CS5489-G21 repository](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/e1a89fd9c6fc69eea402eb3ba6d498bee376fa2c)). A YAML configuration specifies paths, checkpoints, devices, and deterministic scoring; each run logs resolved inputs, manifest and checkpoint SHA-256 digests, and software versions to run.json. A separate module implements [Winoground](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf)'s Text, Image, and Group metrics.  
The environment setup script (scripts/setup\_project.py), unit test suite (49 passing pytest tests), Ruff checks, and the paired transition figure live on the main branch ([CS5489-G21 repository](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/e1a89fd9c6fc69eea402eb3ba6d498bee376fa2c)). The archived cluster revision (cs5489\_sanitized/project/) contains train\_plain.py and the interactive Gradio demo app.py ([archived experiment code](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)). The local evaluator reproduces all six test recalls from the archived evaluator.

# **Conclusion**

Text-only fine-tuning of CLIP on Flickr30K improves held-out retrieval across all evaluated cutoffs, raising R@1 by 9.26 pp for T2I and 8.20 pp for I2T. Adding a spatial-relation hard-negative margin produces small gains at R@5 and R@10 but lowers R@1 on Flickr30K, and neither E1 nor E2 improves overall Group accuracy on Winoground. The LoRA pilot retained similar text-to-image recall with fewer trainable parameters and showed a larger drop in image-to-text R@1.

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

The held-out Flickr30K manifest SHA-256 is b0b1c667fce3c1c1c01bb67bb524ebcd8389f7500b318d20d353d257a85f17a2.  
The pinned mirror revision is 4e67dafc9f603fe99c42776c9c3e199d993c7872.  
The manifest and checkpoint digests are available with the [Flickr30K results file](flickr30k_results.json).  
Use the archived project environment with the pinned manifests data/flickr30k/train.json, data/flickr30k/validation.json, and data/flickr30k/test.json and their referenced images. The local report records PyTorch 2.14.1, OpenCLIP 4.2.2, and Pillow 12.3.0. From cs5489\_sanitized/project/, the following commands run the local protocol on Apple MPS and rebuild evaluation embeddings.

```sh
export CS5489_RUN_DIR="$PWD/runs/flickr30k"
checkpoint="$CS5489_RUN_DIR/checkpoints/plain_text_tower_best.pt"
python baseline.py flickr --device mps \
  --batch-size 32 --rebuild
python train_plain.py --device mps \
  --train-limit 0 --val-limit 0 --epochs 3 \
  --batch-size 64 --lr 1e-5 --seed 5489
python baseline.py flickr --device mps \
  --batch-size 32 --rebuild \
  --checkpoint "$checkpoint"
```
