# CS5489 project topic and requirements

The course topic and rubric were supplied on 15 November 2026. The course text below is quoted as provided. [Course Project Rubric](COURSE_RUBRIC.md)

## 1. Course topic

**[Multi-Modal] Image Retrieval with Natural Language**

> Build a system that searches for images based on natural language descriptions. You main task is to utilize a pre-trained vision-language common representation (feature) space for cross-modal retrieval, i.e., using language to retrieve image or use image to retrieve language. Note, you are not asked to train a foundation model from scratch by yourself. Instead, you should analyze the concept of contrastive pre-training and explain how it works. Then, you can choose to finetune your model on some specific or challenging datasets such as winoground to improve the performance.

[CLIP](https://arxiv.org/pdf/2103.00020) · [Winoground](https://arxiv.org/pdf/2204.03162)

## 2. Core tasks

- Build a system that retrieves images from natural-language descriptions using the shared representation of a pretrained vision-language model.
- Support cross-modal retrieval. The project implements both search directions.
- Explain contrastive pretraining through CLIP's two encoders, positive pairs, normalized similarities, temperature, and symmetric contrastive loss.
- Start from pretrained weights.

## 3. Optional fine-tuning

The topic permits fine-tuning on a specific or challenging dataset and names Winoground as one example. The project fine-tunes on Flickr30K and uses Winoground for external evaluation.

## 4. Project implementation and rubric

- Compare zero-shot CLIP (E0), text-tower fine-tuning (E1), and spatial-relation hard negatives (E2) using held-out Flickr30K data. The supplementary study adds a local CLIC-inspired E3.
- Select the E1 learning rate with three-fold cross-validation grouped by image, then evaluate the selected setting on an independent test split.
- Explore caption length and retrieval gains by image cluster. Compare different feature adaptations with LoRA and text feature fusion.
- Evaluate compositional matching on Winoground with Text, Image, and Group scores.

[Rubric](COURSE_RUBRIC.md) · [Report Version 2](../experiments/CS5489-G21_Flickr30K_Report_v2.md) · [Project status](../project/PROJECT_STATUS.md)
