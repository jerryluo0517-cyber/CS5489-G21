# Image Retrieval with Natural Language

**CLIP Adaptation and PCA on Flickr30K**

CS5489-G21 Course Project Report

Machine Learning: Algorithms and Applications · City University of Hong Kong, 2026/27 Semester A

## Summary

We built a system that finds images from a written description and captions for a given image. Both searches use pretrained OpenAI CLIP features. We fine-tuned the text encoder while keeping the image encoder fixed. On the Flickr30K test set, the share of queries with a correct first result (Recall@1) rose from 59.34% to 68.60% for text-to-image search and from 78.50% to 86.70% for image-to-text search.

In the archived cluster runs, spatial hard negatives gave small gains at Recall@5 and Recall@10 and lowered Recall@1 on Flickr30K. On Winoground, both directional scores rose relative to plain fine-tuning, while Group changed from 6.75% to 6.50%. In a separate test on zero-shot features, shared PCA retained 93.09% of development variance at 256 dimensions. That compression lowered Recall@1 by 10.94 percentage points for text-to-image search and 38.70 for image-to-text search.

## Project Goals and Retrieval Task

Natural-language image retrieval ranks a gallery using a text description as the query. The reverse task retrieves captions for an input image. A dual encoder makes both operations feasible with the same scoring function because a gallery can be encoded before a query arrives. CLIP learns a shared feature space through large-scale contrastive pretraining [1]. We use the published OpenAI checkpoint for zero-shot retrieval and as the starting point for supervised adaptation. Our project training uses paired Flickr30K photographs and descriptions to adapt the text side of the pretrained feature space.

Let the gallery contain $`M`$ unique images $`x_1,\ldots,x_M`$, with the five human-written captions for image $`i`$ denoted by $`C_i=\{c_{i1},\ldots,c_{i5}\}`$. The ground truth for a text-to-image (T2I) query $`c_{ij}`$ is the associated image $`x_i`$. For an image-to-text (I2T) query $`x_i`$, all five captions in $`C_i`$ are relevant. The system encodes each gallery image once and retains the link from each caption to its image ID. The same image–caption similarity matrix serves both directions. T2I ranks a column of image scores given a caption, and I2T ranks a row of caption scores given an image.

We address three questions. First, can a text encoder adapt CLIP to Flickr30K while the image encoder stays fixed? This tests whether the text side can use the available visual representation more effectively under the benchmark's caption and matching conventions. Second, how does a targeted spatial-relation margin loss affect first-rank success and recall at larger cutoffs? Third, does retaining most of the joint embedding variance preserve the ordering that cross-modal retrieval depends on?

## Methods

### CLIP contrastive pretraining

The original CLIP study jointly trained the image and text encoders with 400 million image–text pairs collected from the web [1]. The supervision comes from the observed pairings. A single caption can describe several objects, attributes, or actions, so a batch of paired descriptions can teach the model to associate visual features with many kinds of language without a predefined set of object classes.

Given a minibatch of $`N`$ matched image–caption pairs $`\{(x_i,c_i)\}_{i=1}^{N}`$, an image encoder $`f_\theta`$ and a text encoder $`g_\phi`$ produce embeddings in a common feature space. Their normalized outputs are

![Equation (1). Image and caption embeddings are each divided by their L2 norm.](equations/01-normalized-embeddings.svg)

The $`N\times N`$ logit matrix $`S`$ has entries

![Equation (2). The pair logit is the dot product of normalized embeddings times alpha, where alpha is exp(s), or one over temperature.](equations/02-clip-logits.svg)

where $`s`$ is a learnable logit-scale parameter and $`\tau`$ is the corresponding temperature. Normalization makes the unscaled dot product a cosine score. A larger scale sharpens the softmax over candidates and changes the gradients even when the order of the raw similarities stays fixed. A common positive scale has no effect on an inference-time ranking.

The diagonal entries correspond to annotated matches. The remaining entries provide in-batch negatives. The symmetric cross-entropy objective is

![Equation (3). The symmetric CLIP loss averages image-to-text and text-to-image cross-entropy over the N matched pairs.](equations/03-contrastive-loss.svg)

The first term trains image-to-text matching and the second trains text-to-image matching. Each denominator compares one annotated match with alternatives from the same batch. In either softmax, an off-diagonal logit with a large probability contributes a larger gradient than an easily rejected negative. If two descriptions are plausible for the same photograph, an off-diagonal pair can still be penalized because the supervision follows the observed pairings. At inference the encoders map a new query and its candidates into the same learned space, where their relative cosine scores determine the ranking.

### Zero-shot baseline and text-tower adaptation

E0 uses the OpenAI `ViT-B-32-quickgelu` checkpoint through OpenCLIP [2]. Both encoders remain frozen, and ranking uses cosine similarity over the original 512-dimensional embeddings. This reference measures retrieval using the transferable alignment provided by pretraining.

E1 initializes from the same checkpoint. The image encoder remains frozen, and the text encoder and logit scale are trainable. Image features are precomputed and cached for training and validation. Training draws one of the five annotated captions for each image in a batch and applies Eq. (3). The draw supplies alternate phrasings across visits to the same image while keeping one diagonal positive per image within each step. Validation and testing retain all five captions.

Freezing the vision tower preserves the image features and removes vision backpropagation and repeated image encoding during training. Updating the text tower lets the model change which phrases align most closely with those fixed image features. Its ability to resolve a visual distinction still depends on the information encoded in the image features. Text-side updates can also change the original alignment for individual descriptions, so we measure both overall recall and per-query changes.

### Spatial-relation hard-negative loss

E2 adds a margin loss for captions with an eligible spatial expression. From a positive caption $`c_i`$, the training script creates a minimally edited caption $`c_i^{-}`$ by reversing a spatial relation, such as above and below. Let $`t_i^{-}`$ denote the normalized embedding of the edited caption and let $`H`$ be the set of eligible examples in the batch. The additional term for that set is

![Equation (4). The spatial margin loss averages the positive part of the margin minus the positive score plus the reversed-caption score over the eligible set.](equations/04-spatial-margin.svg)

where $`[a]_+=\max(a,0)`$ and $`m`$ is the margin. The model minimizes $`\mathcal L_{\mathrm{CLIP}}+\lambda\mathcal L_{\mathrm{margin}}`$, with $`\lambda`$ weighting the additional term. Batches without an eligible caption use the base objective. A small relation edit preserves most of the wording and the named entities. The margin term therefore encourages the model to use the changed relation when scoring the two captions. A rule-generated negative can be ambiguous when the original caption or relation has multiple plausible readings [3].

### Shared PCA for image and text features

The compression experiment uses E0 features. Let $`\overline v`$ and $`\overline t`$ be the image and caption means in the fitting partition. We define a shared mean $`\mu=(\overline v+\overline t)/2`$, then form a covariance with equal weight for each modality,

![Equation (5). The shared covariance averages the centered outer products within each modality with equal weight.](equations/05-shared-covariance.svg)

Here $`n_v`$ and $`n_t`$ are the numbers of fitting images and captions. Equal modality weights give the caption cloud the same total weight as the image cloud even though there are five descriptions for each image. Let $`U_d`$ contain the leading $`d`$ eigenvectors of $`\Sigma`$. Both modalities use the same transformed feature,

![Equation (6). Project the centered vector onto the retained PCA axes and divide by its L2 norm.](equations/06-pca-projection.svg)

Using shared axes keeps image and text features comparable in one compressed space. L2 re-normalization allows cosine ranking by dot product. We evaluate $`d\in\{64,128,256\}`$ and use the original 512-dimensional cosine embeddings as the reference. PCA optimizes a variance criterion on the development data. Relevance labels enter through the validation metric for selecting $`d`$, rather than through the covariance fit.

## Data and Experimental Setup

### Dataset and provenance

Flickr30K provides human descriptions paired with photographs [4]. Flickr30K Entities extends these descriptions with phrase-to-region correspondences [5]. Our evaluation uses the image-level pairs and original sentences. We extracted the original Parquet shards of the pinned `AnyModal/flickr30k` mirror, revision `4e67dafc` [6]. Images were decoded as RGB and saved at JPEG quality 95 following the archived extraction procedure. We use the `original_alt_text` field and retain five descriptions for every image.

The training split contains 29,000 images and 145,000 captions, the validation split contains 1,014 images and 5,070 captions, and the test split contains 1,000 images and 5,000 captions. Image IDs are disjoint across these splits. All captions attached to an image stay in that image's split. Grouping by image ID prevents a model from seeing a photograph in training through one description and being evaluated on that photographic content through another description. The held-out test manifest SHA-256 begins with `b0b1c667`; the full digest is provided in the appendix and the repository results files [7].

Annotators may describe different entities or events in the same photograph. We retain all five descriptions in evaluation so an image query can succeed through any of its annotated captions. During training, sampling a single caption per image preserves the one-positive-per-row and one-positive-per-column structure of Eq. (3).

We count whitespace-delimited words in the original descriptions before CLIP tokenization. The median is 11 words in each split, with an interquartile range of 9–15 words and a 95th percentile of 22 words. The means are 12.26 words for training, 12.45 for validation, and 12.34 for testing. Fig. 1 shows the distribution normalized within each split. These summaries indicate similar caption lengths across the three splits.

![Distribution of Flickr30K caption lengths for the training, validation, and test splits.](flickr30k_caption_length_distribution.png)

**Figure 1.** Length distributions for the original Flickr30K captions. Each bar gives the share of a split's captions in the labeled word-count interval. The final bin groups captions of 29 words or more. Training, validation, and test contain 145,000, 5,070, and 5,000 captions, respectively.

### Evaluation protocol

We evaluate both directions at $`K\in\{1,5,10\}`$. For query $`q`$, let $`r_q`$ be the rank of its most highly ranked labeled positive. Over the query set $`Q`$, we compute

![Equation (7). Recall at K is the fraction of queries whose highest-ranked labeled match is at rank K or better.](equations/07-recall-at-k.svg)

T2I evaluates the 5,000 caption queries over a gallery of 1,000 images. I2T evaluates the 1,000 image queries over 5,000 captions. In the latter task a top-$`K`$ list succeeds when it contains at least one of the image's annotated captions. R@1 is the fraction of queries for which the first result is labeled relevant. This definition distinguishes the metric from a fraction of all relevant captions recovered.

Comparisons within each protocol share the candidate pool, manifest ordering, preprocessing, and tokenizer. Scores are sorted in descending order with stable handling of ties. Recall at the listed cutoffs measures whether a user can find a reference match in the first result or within a short list.

### Local training and checkpoint selection

The local E0 and E1 evaluations use Apple MPS. E1 uses AdamW with learning rate $`10^{-5}`$, weight decay $`0.01`$, batch size 64, and seed 5489. It runs for three epochs, sampling one caption per image per batch. The training log records approximately 1,106 seconds after image encoding. We begin with the epoch-zero validation result and select the checkpoint with the largest sum of validation T2I and I2T R@1. The selected checkpoint is from epoch 3. The fixed test split supplies the final comparison of the selected checkpoint with E0.

The archived comparison uses two CUDA runs with the same pretrained model, training and validation split sizes, learning rate, batch size, seed, and three-epoch schedule [3]. Both runs select epoch 3. The hard-negative run enables the margin term with $`m=0.10`$ and $`\lambda=0.50`$. Both checkpoints were evaluated on the same test manifest. We compare E2 with the E1 checkpoint from the cluster protocol.

### Three-fold PCA model selection

We sample 3,000 images from the training split using seed 5489 and retain their 15,000 captions. The three folds are disjoint in image ID. For each fold we fit PCA on 2,000 images and their captions and measure retrieval on the remaining 1,000 images and their captions. Each fold has its own estimated mean and projection axes. We compute the average of the two directional R@1 values per fold and select the dimension with the highest mean across folds among the compressed candidates. The 512-dimensional original representation is a comparison condition. The reported variability is the standard deviation across the three fold scores in percentage points (pp).

After selecting a dimension, we refit the transform on all 3,000 development images and their captions. We then apply the fitted transform to the independent 1,000-image test set. The PCA experiment uses local Apple MPS feature encoding. Cross-validation selects the PCA dimension, and the fixed validation split selects the E1 checkpoint.

## Experimental Results

### Validation and held-out performance of local E1

Table 1 shows the fixed validation split. Both directions improve through epoch 3, which achieves the highest selection score among the recorded epochs. Table 2 presents the independent test comparison with the selected checkpoint. The improvements are largest at R@1, with 9.26 pp for T2I and 8.20 pp for I2T. Both directions also improve at the higher cutoffs.

**Table 1.** Local E1 validation history on the fixed validation split.

| Epoch | T2I R@1 | I2T R@1 |
| --- | ---: | ---: |
| 0 (E0) | 61.30% | 79.88% |
| 1 | 68.54% | 84.81% |
| 2 | 70.14% | 86.00% |
| 3 (selected) | **70.67%** | **86.49%** |

**Table 2.** Held-out Flickr30K retrieval for local E0 and E1. Change denotes E1 minus E0.

| Direction | Metric | E0 | E1 | Change (pp) |
| --- | --- | ---: | ---: | ---: |
| T2I | R@1 | 59.34% | **68.60%** | +9.26 |
|  | R@5 | 84.08% | 90.20% | +6.12 |
|  | R@10 | 90.28% | 94.86% | +4.58 |
| I2T | R@1 | 78.50% | **86.70%** | +8.20 |
|  | R@5 | 95.00% | 96.80% | +1.80 |
|  | R@10 | 98.30% | 98.90% | +0.60 |

Aggregate recall can hide turnover in the set of successful queries. Fig. 2 pairs each query with itself across the two models. Among the 5,000 T2I queries, 744 change from miss to hit and 281 change from hit to miss, yielding 463 additional hits. Another 2,686 queries hit in both models and 1,289 miss in both. Among the 1,000 I2T queries, 120 change from miss to hit and 38 change from hit to miss. There are 747 hits in both models and 95 misses in both, yielding 82 additional hits overall.

![Miss-to-hit and hit-to-miss changes at rank one for text-to-image and image-to-text search.](flickr30k_top1_transitions.png)

**Figure 2.** Paired first-rank changes between local E0 and E1. Bar lengths show shares of queries in each direction. Labels show query counts. The left side denotes hits that become misses and the right side denotes misses that become hits.

### Historical hard-negative comparison

Table 3 compares E1 and E2 within the archived cluster evaluation. In T2I, E2 changes R@1 by $`-0.06`$ pp, R@5 by $`+0.16`$ pp, and R@10 by $`+0.30`$ pp. The corresponding I2T changes are $`-1.00`$ pp, $`+0.20`$ pp, and $`+0.10`$ pp. The R@1 differences correspond to a net loss of three text queries and ten image queries at the first rank. These are descriptive differences from one training seed.

**Table 3.** Historical cluster method comparison on the same Flickr30K test manifest. All scores are percentages.

| Model | Direction | R@1 | R@5 | R@10 |
| --- | --- | ---: | ---: | ---: |
| E1 | T2I | 68.66 | 90.18 | 94.86 |
| E2 | T2I | 68.60 | 90.34 | 95.16 |
| E1 | I2T | 86.70 | 96.80 | 98.90 |
| E2 | I2T | 85.70 | 97.00 | 99.00 |

### Transfer to Winoground

We re-scored archived CUDA similarities for E0 and the same E1 and E2 checkpoints on all 400 groups of the official Winoground test split [3, 8]. Both fine-tuned checkpoints were trained and selected on Flickr30K. Each Winoground group has two images and two captions. Text passes when both images rank their correct caption higher, and Image passes when both captions rank their correct image higher. Group requires both conditions on the same example. All comparisons use strict inequalities. The re-scored values match the original runs. [Scores and provenance](winoground_results.json)

**Table 4.** Winoground results from archived CUDA predictions. Each value includes the number of passing groups out of 400.

| Model | Text | Image | Group |
| --- | ---: | ---: | ---: |
| E0 (pretrained CLIP) | 31.25% (125) | 11.00% (44) | 8.75% (35) |
| E1 (plain fine-tuning) | 32.00% (128) | 9.25% (37) | 6.75% (27) |
| E2 (spatial hard negatives) | 32.75% (131) | 10.75% (43) | 6.50% (26) |

Relative to E1, E2 passed 3 more groups on Text and 6 more on Image. On Group, 5 examples changed from fail to pass and 6 changed from pass to fail. The net loss was one group, or 0.25 percentage points. The exact two-sided McNemar test on those 11 changed Group outcomes gives *p* = 1.00.

#### Why the Group score stayed roughly flat

The number of groups passing only one direction increased. From E1 to E2, the number passing only Text rose from 101 to 105, and the number passing only Image rose from 10 to 17. Group measures the overlap between the two sets of successes, which changed from 27 to 26 groups. [Paired group counts](winoground_results.json)

Two properties of the training signal may limit its transfer. First, the archived E2 rule could generate an edit for 9,857 of the 145,000 Flickr30K training descriptions (6.80%). This measures eligibility under the rule. The captions actually used depend on which description was sampled for each image during training. Second, the added margin teaches one image to prefer its original caption to a spatial-word substitution, such as “above” changed to “below.” Winoground uses the same words or morphemes in different orders and requires matching in both directions, including cases that change who performs an action or which object has an attribute [3, 8]. The restricted coverage and difference in training signal are plausible explanations. The small Group difference from one training seed leaves their individual effects unresolved.

### Shared PCA model selection and test performance

Table 5 reports cross-validation. The mean directional R@1 improves as more components are retained. Of the compressed conditions, the 256-dimensional representation performs best at $`44.60\%\pm0.77`$ pp. The original 512-dimensional representation is stronger at $`70.84\%\pm0.62`$ pp.

**Table 5.** PCA selection on 3,000 development images. The score averages directional R@1 values. Variability is the sample standard deviation across folds.

| Representation | Mean R@1 | SD (pp) |
| --- | ---: | ---: |
| Original 512-D | 70.84% | 0.62 |
| Shared PCA 64-D | 24.35% | 0.86 |
| Shared PCA 128-D | 37.43% | 0.58 |
| Shared PCA 256-D (selected) | 44.60% | 0.77 |

**Table 6.** Held-out retrieval with the original and PCA-compressed E0 features. All scores are percentages. The 256-D projection retains 93.09% of explained development variance.

| Representation | Direction | R@1 | R@5 | R@10 |
| --- | --- | ---: | ---: | ---: |
| Original 512-D | T2I | 59.34 | 84.08 | 90.28 |
| Shared PCA 256-D | T2I | 48.40 | 73.80 | 81.60 |
| Original 512-D | I2T | 78.50 | 95.00 | 98.30 |
| Shared PCA 256-D | I2T | 39.80 | 62.90 | 73.30 |

On the independent test gallery, the original condition reproduces the six E0 metrics in Table 2. The selected projection retains 93.09% of the development variance and uses half as many feature dimensions. Nevertheless, T2I R@1 falls by 10.94 pp and I2T R@1 by 38.70 pp, and both directions show lower R@5 and R@10. Table 6 reports the full comparison. It tests the effect of the complete shared centering, projection, and re-normalization pipeline.

## Discussion and Limitations

### Text adaptation yields the largest gains at rank one

The fixed image encoder constrains the interpretation of the local comparison. E1 changes the caption representation and logit scale while the image representation stays fixed. A positive global logit scale cannot itself change the inference-time order, so the ranking differences arise from the learned text representations under identical retrieval inputs. The contrastive objective supervises which annotated pairing should outrank nearby candidates. A plausible explanation for the observed gain is that adjustment to Flickr30K descriptions shifts task-relevant wording into better alignment with the available image features. This is a domain-adaptation hypothesis, since the experiment does not label captions by phrasing or measure individual sources of improvement.

The relatively high baseline R@10 values leave less room for improvement at that cutoff. An annotated match that moves from second to first contributes to the R@1 gain while remaining a hit at R@5 and R@10. The paired changes in Fig. 2 also establish that some queries regressed at the first rank even as aggregate recall rose.

Two queries illustrate the range of changes. For a description of pedestrians interacting with street performers, the annotated image moves from rank 31 to rank 1. This is a substantial ranking correction even at a cutoff of ten. For a description of two children holding hands while sitting by a shore, the annotated image falls from rank 1 to rank 10. That query loses first-rank success and remains a hit at R@10. The latter case illustrates why a larger-cutoff metric can look stable even when the first result changes in an important way.

Flickr30K supplies reference matches for scoring. More than one gallery image can plausibly satisfy a caption, and an unpaired caption can plausibly describe an image. Such cases might contribute to errors measured against the annotations. The inspected rank changes establish what happened to the labeled pairing. They leave open how many regressions arise from alternative valid results or which semantic cues drove either ranking. A systematic error attribution would require inspecting and labeling a larger sample of retrieved alternatives.

### The hard-negative margin changes the cutoff trade-off

The additional loss directly compares a photograph with its true description and a synthetic relation reversal. This changes the training signal for those pairs. The Flickr30K test ranks original captions and photographs, so the extra loss can influence these rankings indirectly. Changing the relative positions of closely matched items could admit some positives to a short list while displacing other positives from first rank. Aggregate recall supports the existence of a cutoff trade-off under this configuration. Query-level results for both cluster checkpoints would be needed to trace those changes to individual examples.

The margin term acts only on eligible phrases, so it provides uneven supervision across caption types. A frozen global image embedding may represent the entities in a scene strongly while encoding a spatial contrast weakly. In such cases a text-side margin can alter score ordering while the image feature still offers limited evidence for the relationship. Rule-generated negatives can also be noisy when a reversal does not clearly contradict the scene. Evaluating dedicated relation pairs would help separate relational discrimination from overall retrieval changes.

### High retained variance can coexist with large recall losses

The PCA objective depends on the distribution of features rather than the differences between scores for a labeled match and a competitive distractor. A component with low variance across all data can resolve a close ranking decision. Conversely, a direction that explains a large amount of variation can describe an attribute common to unrelated images or a systematic difference between the two modalities. Both cases weaken the connection between explained variance and retrieval.

The covariance decomposition makes the modality effect explicit. If $`\Sigma_v`$ and $`\Sigma_t`$ are the within-modality centered covariances, the shared covariance can also be written as

![Equation (8). The shared covariance is half of each within-modality covariance plus one quarter of the outer product of the mean difference.](equations/08-covariance-decomposition.svg)

The last term can favor axes associated with separation between modality means. Equal modality weights balance their contributions to fitting, while shared centering still leaves residual offsets for the two modality clouds. The weight assigned to between-modality directions in any particular basis is an empirical question. The algebra explains why optimizing joint variance gives no direct constraint on matching neighborhoods.

In the original representation the score is $`v^\top t`$. After PCA with $`P_d=U_dU_d^\top`$, the score is

![Equation (9). After projection, the cosine score is the centered projected inner product divided by the product of the two projected norms.](equations/09-projected-cosine.svg)

Centering changes pairwise angles, projection removes components, and normalization rescales each retained vector separately. As a result, even a high variance-retention ratio does not bound the change in rank for an annotated match. A small change in relative similarity can reverse the order when the original score margin is narrow. The experiment combines these transformations, so the observed recall drop describes the pipeline. A full-dimensional centered control would help isolate centering, and additional projections could test whether label-aware compression better preserves the desired ordering.

The I2T loss at R@1 is much larger than the T2I loss. The two tasks rank different conditional sets despite sharing a score matrix. Each image query competes over 5,000 captions, while each text query competes over 1,000 images. A larger gallery provides more opportunities for an unrelated item to attain a high score. Five relevant captions per image provide multiple chances to succeed, which can offset some of that effect. Changes to modality-specific norms and within-modality competition after projection could influence the two directions differently. Gallery size and modality-gap geometry are plausible contributors to the asymmetry. The present study holds both fixed and cannot identify their individual effects.

The selected 256-dimensional pipeline halves the number of stored feature values per embedding. A storage, memory, or latency profile would be needed to turn that structural reduction into a measured deployment benefit. With the observed loss at every cutoff, the original features are the better-supported choice when retrieval quality is the primary objective.

### Threats to validity

The local E1 result is based on a single fixed split and seed 5489. Candidate pools are identical across models, and the test set is independent of training and checkpoint selection. Training randomness and performance across alternative splits remain unmeasured. The PCA standard deviation describes differences among the three validation folds used for dimension selection. It provides neither uncertainty for E1 nor a confidence interval for future test performance. The cluster comparison supplies complementary evidence under its own protocol.

The Flickr30K measurements characterize ranking under the supplied image-level annotations. They cannot establish general visual reasoning or the transfer of the same fine-tuning hyperparameters across domains. Image-ID disjointness establishes independence from the project fine-tuning set. The web data used to pretrain the published checkpoint are outside the scope of this overlap check.

## Implementation and Reproducibility

The repository implements inference and evaluation under `src/clip_retrieval/` [7]. The data loader reads the manifest, deduplicates image inputs, and retains the image ID associated with each caption. The model loader resolves the checkpoint, tokenizer, and preprocessing. At query time, the encoder maps an input description or image to one normalized vector. The system scores it against the encoded gallery, sorts the scores in descending order, and maps the leading indices to image paths or captions. The same scoring and relevance functions evaluate both directions. The evaluator supports median rank and mean average precision in addition to recall. A separate module implements Winoground's paired Text, Image, and Group scoring [8].

A YAML configuration controls paths, models, devices, and evaluation parameters. Each evaluation can write `run.json` with resolved inputs, the manifest SHA-256, the checkpoint SHA-256 when supplying a local checkpoint, model and preprocessing metadata, and the software environment. The run artifacts retain the ordering used to construct the query and gallery correspondence. Stable ranking and explicit image–caption links allow paired error analysis across configurations. Feature caches can be rebuilt when weights change. The test manifest digest verifies manifest identity. The pinned dataset revision and extraction procedure establish the source of the image assets.

The setup script `scripts/setup_project.py` installs the evaluation environment. The main evaluator loads the complete E1 checkpoint and reproduced all six local test recalls computed by the archived evaluator. The main branch also provides the PCA cross-validation script, result JSON files, and paired rank-change figure [7]. The archived experiment revision contains the training script `train_plain.py` and the standalone Gradio application `app.py`. They reside in `cs5489_sanitized/project/` in that revision. The application exposes both search directions for local use [3]. The main repository recorded 49 passing pytest tests and a passing Ruff check. Fixture-based smoke tests verify the execution paths separately from the Flickr30K benchmark.

## Conclusion

The pretrained CLIP space supports bidirectional retrieval with one cosine scoring function. In the local comparison with 512-dimensional features, plain text-tower adaptation improved all six held-out recalls over zero-shot CLIP. It raised R@1 by 9.26 pp for text-to-image and 8.20 pp for image-to-text. In the archived cluster comparison, adding the spatial-relation margin left text-to-image R@1 nearly unchanged and reduced image-to-text R@1 by 1.00 pp, with small gains at deeper cutoffs. In a separate comparison on zero-shot CLIP features, the shared 256-dimensional PCA projection retained 93.09% of development variance and reduced held-out recall at every cutoff compared with the original 512-dimensional space.

### Team contributions

| Name | EID | Contribution | Share |
| --- | --- | --- | ---: |
|  |  |  |  |
|  |  |  |  |
| Total |  |  |  |

## References

1. A. Radford *et al.*, “Learning transferable visual models from natural language supervision,” in *Proceedings of the 38th International Conference on Machine Learning*, PMLR, vol. 139, pp. 8748–8763, 2021. [Online version](https://proceedings.mlr.press/v139/radford21a.html)
2. ML Foundations, *OpenCLIP*, open-source software. [Online version](https://github.com/mlfoundations/open_clip)
3. CS5489 project team, *CS5489-G21*, archived experiment code and cluster evaluation, commit `8809f0e`. [Online version](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/8809f0e753c03579b738243e9eb73cac72d3e41e/cs5489_sanitized/project)
4. P. Young, A. Lai, M. Hodosh, and J. Hockenmaier, “From image descriptions to visual denotations: New similarity metrics for semantic inference over event descriptions,” *Transactions of the Association for Computational Linguistics*, vol. 2, pp. 67–78, 2014. [Online version](https://aclanthology.org/Q14-1006/)
5. B. A. Plummer, L. Wang, C. M. Cervantes, J. C. Caicedo, J. Hockenmaier, and S. Lazebnik, “Flickr30k Entities: Collecting region-to-phrase correspondences for richer image-to-sentence models,” in *Proceedings of the IEEE International Conference on Computer Vision*, 2015, pp. 2641–2649. [Online version](https://openaccess.thecvf.com/content_iccv_2015/html/Plummer_Flickr30k_Entities_Collecting_ICCV_2015_paper.html)
6. AnyModal, *Flickr30K*, Parquet mirror. [Online version](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)
7. CS5489 project team, *CS5489-G21*, implementation, experiment records, and course report, commit `e1a89fd`. [Online version](https://github.com/jerryluo0517-cyber/CS5489-G21/tree/e1a89fd9c6fc69eea402eb3ba6d498bee376fa2c)
8. T. Thrush *et al.*, “Winoground: Probing vision and language models for visio-linguistic compositionality,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2022, pp. 5238–5248. [Online version](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf)

## Appendix. Data and Reproduction Commands

The held-out Flickr30K manifest SHA-256 is `b0b1c667fce3c1c1c01bb67bb524ebcd8389f7500b318d20d353d257a85f17a2`.

The pinned mirror revision is `4e67dafc9f603fe99c42776c9c3e199d993c7872`.

In the current repository layout,
`docs/experiments/` contains the manifest and checkpoint digests in
[`flickr30k_results.json`](flickr30k_results.json) and the PCA fold and test records in
[`flickr30k_pca_cv_results.json`](flickr30k_pca_cv_results.json).

Use the archived project environment with the pinned manifests `data/flickr30k/train.json`, `data/flickr30k/validation.json`, and `data/flickr30k/test.json` and their referenced images. The local report records PyTorch 2.14.1, OpenCLIP 4.2.2, and Pillow 12.3.0. From `cs5489_sanitized/project/`, the following commands run the local protocol on Apple MPS and rebuild evaluation embeddings.

```bash
export CS5489_RUN_DIR="$PWD/runs/flickr30k"
checkpoint="$CS5489_RUN_DIR/checkpoints/\
plain_text_tower_best.pt"
python baseline.py flickr --device mps \
  --batch-size 32 --rebuild
python train_plain.py --device mps \
  --train-limit 0 --val-limit 0 --epochs 3 \
  --batch-size 64 --lr 1e-5 --seed 5489
python baseline.py flickr --device mps \
  --batch-size 32 --rebuild \
  --checkpoint "$checkpoint"
```

The main repository setup installs the evaluation and feature comparison utilities. From its repository root, point the PCA script at the experiment directory containing the prepared Flickr30K assets.

```bash
python scripts/setup_project.py
.venv/bin/python scripts/flickr30k_pca_cv.py \
  --project /path/to/experiment/project \
  --device mps --sample-size 3000 \
  --seed 5489 \
  --output output/flickr30k-pca.json
```
