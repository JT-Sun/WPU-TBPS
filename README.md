# WPU-TBPS

**Harnessing Weak Pair Uncertainty for Text-based Person Search**

Jintao Sun, Zhedong Zheng, Gangyi Ding · *Pattern Recognition*, 2026

[Journal article](https://doi.org/10.1016/j.patcog.2026.113783) · [arXiv](https://arxiv.org/abs/2604.08877) · [APTM](https://github.com/Shuyu-XJTU/APTM) · [Filtering-WoRA](https://github.com/JT-Sun/Filtering-WoRA)

A description written for one camera view can omit details visible in another. WPU uses weak pairs from the same person during training. It estimates their reliability from image–image and text–text agreement, then uses it to weight the contrastive loss. Group-wise image–text matching (GITM) trains the shared matching head on both views. Retrieval uses the standard two-stage pipeline.

This release reconstructs the training and evaluation code from the paper, surviving ijnew code and APTM. The default follows the ijnew negative sampler. The paper's Top-K construction is available separately. The original training checkpoints and filtered MALS split are unavailable here. The following scores are the published results from Tables 2–4. They have not been remeasured with this release.

| Dataset | R@1 | R@5 | R@10 | mAP |
| --- | ---: | ---: | ---: | ---: |
| CUHK-PEDES | 77.88 | 91.05 | 94.57 | 72.44 |
| RSTPReid | 69.45 | 85.50 | 91.65 | 56.11 |
| ICFG-PEDES | 69.22 | 83.56 | 88.13 | 48.23 |

## Installation

Run the commands from the repository root. Use Python 3.9–3.11 and a CUDA installation compatible with PyTorch 2.2.2 for training.

```bash
git clone https://github.com/JT-Sun/WPU-TBPS.git
cd WPU-TBPS
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet
python -m unittest discover -s tests -v
```

The tests run offline on CPU with synthetic examples and reduced encoders. WordNet is used by the EDA text augmentation during fine-tuning.

## Data

Obtain [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description), [ICFG-PEDES](https://github.com/zifyloo/SSAN) and [RSTPReid](https://github.com/NjtechCVLab/RSTPReid-Dataset) from their providers. Use the [APTM annotation format](https://github.com/Shuyu-XJTU/APTM#datasets-prepare). Paths in each JSON file are relative to the corresponding `image_root` in `configs/Retrieval_*.yaml`.

```text
data/
  filtered_mals.json
  finetune/
    cuhk_train.json    cuhk_test.json
    icfg_train.json    icfg_test.json
    rstp_train.json    rstp_test.json
images/
  MALS/
  CUHK-PEDES/
  ICFG-PEDES/
  RSTPReid/
```

Each JSON file is an array. The `image_id` field identifies the person across views. The `image` field identifies the photograph. A string or a list of captions is accepted. For example, two views of one person can be represented as follows.

```json
[
  {"image": "imgs/a.jpg", "image_id": 17, "caption": "A person in a blue shirt."},
  {"image": "imgs/b.jpg", "image_id": 17, "caption": ["The person carries a black bag."]}
]
```

## Training

### Pretraining

The paper uses filtered [MALS](https://github.com/Shuyu-XJTU/APTM#mals) data. Follow the [Filtering-WoRA pretraining procedure](https://github.com/JT-Sun/Filtering-WoRA) to prepare the retained pairs. Point `train_file` in `configs/Retrieval_gene.yaml` to one or more filtered JSON files. Observe the dataset provider's research-use conditions.

```bash
python run.py --task itr_gene --dist f8 --output_dir output/mals
```

With `attr: true`, each MALS row must also contain a `label` array of 27 integers in [APTM prompt order](dataset/attributes.py). Each attribute uses two prompts for values 0 and 1. Unknown values (-1) are ignored. The three attribute losses are averaged and added to ITC, ITM and MLM with `t: 0.8`. Attribute ITC and ITM use `LabelSmooth: 0.4`. Setting `attr: false` skips this supervision when labels are unavailable.

Pretraining initializes SwinV2-B and BERT-base from timm and Hugging Face and runs for 32 epochs. It requires access to the initial weights and tokenizer on the first run. The stock Swin-B checkpoint from APTM has a different vision architecture. Use a compatible SwinV2-B checkpoint from this code for the next stage.

### Fine-tuning

```bash
python run.py --task itr_cuhk --dist f8 --output_dir output/cuhk \
  --checkpoint output/mals/checkpoint_last.pth
```

Use `itr_icfg` or `itr_rstp` with a separate output directory for each dataset. The paper uses eight GPUs, 35 pairs per GPU, 384 × 384 inputs, AdamW, three warm-up epochs and 30 fine-tuning epochs. Each run records the loss components in `train.jsonl` and saves the latest model in `checkpoint_last.pth`. Checkpoints initialize model weights only. Omitting `--checkpoint` starts from the generic vision and language weights and skips MALS pretraining.

Use `--dist gpu0` for one GPU or `--dist fN` for N local processes. Set `--bs` for a global training batch size divisible by N. Each local batch must include at least two identities. Top-K requires at least K other-identity samples per anchor. Smaller batches change the mining pool. Use `--config` to supply a custom YAML file.

### Evaluation

```bash
python run.py --task itr_cuhk --dist gpu0 --evaluate \
  --checkpoint output/cuhk/checkpoint_last.pth --output_dir output/cuhk/test
```

The evaluator re-ranks the top 128 images per query with the matching head, combines normalized scores using the APTM convention, and writes full-gallery recall and mAP in percent to `metrics.json`. Identity labels enter the metric computation only.

## Implementation guide

| File | Role |
| --- | --- |
| [Retrieval.py](Retrieval.py) | Runs `train_attr` on MALS and `train_uncertainty_ijnew` on each retrieval dataset. |
| [dataset/re_dataset.py](dataset/re_dataset.py) | Groups annotations by identity and loads the image and caption of the same sampled record. |
| [models/attributes.py](models/attributes.py) | Computes attribute ITC, ITM and MLM for 54 prompts. |
| [models/aptm.py](models/aptm.py) | Implements ITC, uncertainty weighting and negative mining. |
| [models/model_retrieval.py](models/model_retrieval.py) | Defines `APTM_Retrieval_uncertainty_ijnew` and its shared APTM forward pass. |
| [trains.py](trains.py) | Tokenizes the six-field batch, combines losses and updates parameters. |
| [reTools.py](reTools.py) | Performs two-stage retrieval and full-gallery evaluation. |

### Weak pairs and uncertainty

The fine-tuning configs use `weak_sampling: annotation`. The loader uniformly samples another record of the same person. A different caption can describe the same photograph. Use `--weak_sampling view` to prefer another photograph when available. A singleton reuses its own image and caption. The historical argument names `weak_neg_image` and `text_weak_neg_ids` refer to weak positives.

For Eqs. (3)–(4), `u = exp(-0.5 * (cos(I, Iw) + cos(T, Tw)))` is detached. We apply `ITC(I, Tw) / (gamma * u) + gamma * u` per pair before averaging, with `gamma = exp(log_gamma)` initialized to 1. Same-identity examples share the target probability. The optional `--u_reduction batch` uses the global mean of u and mean weak ITC. Both modes stop gradients through u.

### GITM and loss weights

| Mining mode | Negative construction |
| --- | --- |
| `--mining ijnew` (default) | Compute separate similarity matrices for (I, T), (I, Tw) and (Iw, T). Mask same-person entries after softmax plus 1e-5. With K=2 each branch samples a negative image and a negative text using multinomial draws. With K=1 the two weak branches keep only the negative image for Tw and the negative text for Iw. |
| `--mining topk` | Follow Eqs. (6)–(7) using the K highest-scoring other-person texts for I and images for T. The strongest negatives also enter standard ITM. |

The three matches have positive labels. `--gitm_k 2` supplies six negative terms (neg3v6), and `--gitm_k 1` supplies four (neg3v4). These counts allow repeated samples. The two mining modes can give different gradients. The original run logs are unavailable to identify the mode used for each reported score.

The default objective follows Eq. (10). The training loop weights each auxiliary term once.

```text
MLM + ITC + ITM + alpha * UITC + beta * (GITM_txt + GITM_img)
```

The fine-tuning defaults are `alpha: 0.5` and `beta: 0.1`. Table 11 describes a separate sweep with alpha fixed at 0.1. For example, run the beta = 0.1 setting as follows.

```bash
python run.py --task itr_cuhk --dist f8 --checkpoint output/mals/checkpoint_last.pth \
  --alpha 0.1 --beta 0.1 --output_dir output/cuhk_a01_b01
```

Each epoch records the selected settings and losses in `train.jsonl`. Use separate output directories when changing settings.

## Citation

```bibtex
@article{sun2026harnessing,
  title   = {Harnessing Weak Pair Uncertainty for Text-based Person Search},
  author  = {Sun, Jintao and Zheng, Zhedong and Ding, Gangyi},
  journal = {Pattern Recognition},
  volume  = {179},
  pages   = {113783},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.113783}
}
```

## Acknowledgments

The retrieval pipeline, BERT implementation and augmentation code build on [APTM](https://github.com/Shuyu-XJTU/APTM/tree/b20025445471eb4b743164a6faec29a9eccfb293) and the workflow follows [Filtering-WoRA](https://github.com/JT-Sun/Filtering-WoRA). We thank the authors of [EDA](https://github.com/jasonwei20/eda_nlp), [timm](https://github.com/huggingface/pytorch-image-models) and [Transformers](https://github.com/huggingface/transformers). See the [APTM license](licenses/APTM.txt) and [Apache 2.0 license](licenses/Apache-2.0.txt) for the respective upstream code.
