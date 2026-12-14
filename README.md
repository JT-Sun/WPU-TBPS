# WPU-TBPS

**Harnessing Weak Pair Uncertainty for Text-based Person Search**

Jintao Sun, Zhedong Zheng, Gangyi Ding · *Pattern Recognition*, 2026

[Journal article](https://doi.org/10.1016/j.patcog.2026.113783) · [arXiv](https://arxiv.org/abs/2604.08877) · [APTM](https://github.com/Shuyu-XJTU/APTM) · [Filtering-WoRA](https://github.com/JT-Sun/Filtering-WoRA)

This repository provides a reconstructed implementation of WPU for text-based person search. The results below are from Tables 2–4 of the paper and have not been remeasured with this release.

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

## Data

Prepare [CUHK-PEDES](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description), [ICFG-PEDES](https://github.com/zifyloo/SSAN) and [RSTPReid](https://github.com/NjtechCVLab/RSTPReid-Dataset) in the [APTM format](https://github.com/Shuyu-XJTU/APTM#datasets-prepare). Adjust the paths in [configs](https://github.com/JT-Sun/WPU-TBPS/tree/main/configs) to match your local datasets.

For pretraining, use [MALS](https://github.com/Shuyu-XJTU/APTM#mals) filtered with [WoRA Top50](https://github.com/JT-Sun/Filtering-WoRA/blob/d848a5e64680ddcf52b72ee84305c1cc442238bd/README.md#L118-L141). The [pretraining config](configs/Retrieval_gene_wora_top50.yaml) reads the filtered attribute annotations from `data/finetune/gene_attrs/` and images from `images/CUHK-PEDES/gene_crop/`. Data and checkpoints are not bundled.

## Training and evaluation

```bash
# Pretrain on filtered MALS
python run.py --task itr_gene --dist f8 --config configs/Retrieval_gene_wora_top50.yaml \
  --output_dir output/mals

# Fine-tune on CUHK-PEDES
python run.py --task itr_cuhk --dist f8 --checkpoint output/mals/checkpoint_last.pth \
  --output_dir output/cuhk

# Evaluate
python run.py --task itr_cuhk --dist gpu0 --evaluate \
  --checkpoint output/cuhk/checkpoint_last.pth --output_dir output/cuhk/test
```

For ICFG-PEDES or RSTPReid, use `itr_icfg` or `itr_rstp` and update the output and checkpoint paths.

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
