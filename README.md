<div align="center">
  <h1>[ICML'26] ProbSOR: Probabilistic Salient Object Ranking</h1>

  <h4>
    <a href="#"><img src="https://img.shields.io/static/v1?label=Paper&message=ProbSOR&color=red&logo=arxiv" alt="Paper"></a>
    <a href="https://huggingface.co/datasets/Rongjin03/ProbSOR-Bench"><img src="https://img.shields.io/static/v1?label=Dataset&message=ProbSOR-Bench&color=blue" alt="ProbSOR-Bench dataset"></a>
    <a href="#"><img src="https://img.shields.io/static/v1?label=License&message=Coming%20Soon&color=green" alt="License"></a>
    <a href="#"><img src="https://visitor-badge.laobi.icu/badge?page_id=ProbSOR" alt="Visitors"></a>
  </h4>

</div>

This repository will host **Probabilistic Salient Object Ranking (ProbSOR)**, a framework for modeling human attention shifts as a probabilistic distribution over multiple plausible salient-object orders.

> Paper: *Probabilistic Salient Object Ranking*  
> Authors: Rongjin Guo, Huankang Guan, Rynson W.H. Lau  
> Venue: ICML 2026

## Paper Overview

Salient Object Ranking (SOR) studies not only **which objects** attract human attention, but also **in what order** they are attended. Existing SOR methods usually predict one deterministic ranking sequence, treating a single object order as the only correct answer. This is often too restrictive: human fixation trajectories are naturally diverse, and several different attention paths may all be plausible for the same image.

ProbSOR reformulates SOR as a probabilistic problem. Instead of learning a single ground-truth order, it represents attention shifts with an **Attention-Shift Probability Tree (ASPT)**, where each root-to-leaf path is a possible attention trajectory and each edge stores a conditional transition probability. The model learns to generate salient-object sequences that match this distribution, and evaluation is performed with probability-aware metrics that reward plausible paths rather than only exact deterministic matches.

## Method

![ProbSOR method overview](assets/readme/method_overview.png)

The framework has three main parts:

1. **Input data**: a VLM receives an image and a structured SOR prompt, then predicts ranked salient objects with bounding boxes.
2. **ASPT construction**: human fixation trajectories are converted into an Attention-Shift Probability Tree. Low-visitation nodes are pruned, and each valid path receives a probability and reward.
3. **Two-stage training**: Stage 1 performs supervised fine-tuning on the highest-reward path. Stage 2 samples groups of paths from ASPT and applies GRPO so that high-reward, human-plausible attention paths receive higher likelihood.

## Data

ProbSOR-Bench is derived from [SALICON](https://www.salicon.net/) and contains 15,000 annotated images (10,000 for training and 5,000 for testing). The release includes object bounding boxes, masks, and per-viewer rank annotations that capture multiple plausible attention orders for an image. [Download ProbSOR-Bench on Hugging Face](https://huggingface.co/datasets/Rongjin03/ProbSOR-Bench)

## Setup

Extract `data.zip` to obtain `dataset/`, which contains `images/`, `psor.json`, and `categories.json`.

Use Python 3.10 or newer. Install the data, tree, and evaluation dependencies.

```sh
python -m pip install ijson numpy Pillow pycocotools matplotlib
```

For inference, also install PyTorch for your hardware and the Qwen-VL dependencies.

```sh
python -m pip install torch torchvision "transformers>=4.57" peft accelerate qwen-vl-utils
```

## Data utilities and PSOR tree

```sh
python -m process_data.processdata dataset/psor.json psor_images.txt
python -m process_data.filter psor_images.txt subset_images.txt subset_indices.txt
python -m process_data.mask2json rank_maps/ predictions_with_masks.json
python analyze_psor_paths.py --image_name 000000087038 \
  --dataset_path dataset/psor.json --categories_path dataset/categories.json
python visualize_psor_tree.py --image_name 000000087038 \
  --dataset_path dataset/psor.json --categories_path dataset/categories.json \
  --output psor_tree.png
```

`psorgraph.py` restores the probability tree from the published `psor_samples` entries. The tree and path utilities operate on these published annotations.

## Inference

Set `BASE_MODEL_ID` to a model identifier or directory that you can access. Set `ADAPTER_PATH` to a compatible adapter and use the input resolution it expects. Omit `--pretrained_path` to run the base model. Predictions contain rank, category, and bounding boxes in original image coordinates.

```sh
bash scripts/infer.sh --data-dir dataset \
  --base_model_id "$BASE_MODEL_ID" \
  --pretrained_path "$ADAPTER_PATH" \
  --input_width 448 --input_height 448 \
  --test_split 0,10 --output predictions.json
```

## Evaluation

```sh
python anno2metrics.py predictions.json --data-dir dataset --output metrics.json
```

The evaluator reports PA-SOR, normalized PA-SOR, and bbox IoU. It also accepts COCO-style predictions with a per-image `annotations` list. Pass `--evaluate-masks` when every predicted object has a COCO RLE mask to include mask IoU and MAE.

## TODO List

- [x] Release ProbSOR-Bench.
- [ ] Release preprocessing scripts.
- [ ] Release results of our models.
- [ ] Release code and training/inference instructions.
- [ ] Release pretrained checkpoints.
- [ ] Add evaluation scripts and benchmark commands.

## Citation

```bibtex
@inproceedings{guo2026probsor,
  title     = {Probabilistic Salient Object Ranking},
  author    = {Guo, Rongjin and Guan, Huankang and Lau, Rynson W.H.},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026}
}
```
