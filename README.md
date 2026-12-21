---
noteId: "9ab90fe0fd7011f19eaddd14f5cb2481"
tags: []

---

# Image Captioning (Flickr8k)

Image captioning with a Vision Transformer encoder and an autoregressive Transformer decoder with cross-attention, both implemented from scratch in PyTorch. Deep Learning course project.

## Setup

```bash
git clone https://github.com/soffrux/image-captioning.git
cd image-captioning
pip install -r requirements.txt
python download_data.py
```
In Google Colab, prefix each command with `!` (and use `%cd image-captioning` instead of `cd`).

`download_data.py` downloads Flickr8k, extracts it into `data/` and resizes the images to 224x224 (`data/Images_224`). The standard splits (6000 / 1000 / 1000) are in the `Flickr_8k.*Images.txt` files.

## Structure

- `download_data.py`: dataset download and preprocessing
- `src/dataset.py`: vocabulary, `Dataset`, `DataLoader`
- `src/transformer.py`: attention and Transformer blocks
- `src/models.py`: encoders (ViT, EfficientNetV2-S, CLIP), decoder, captioner
- `src/train.py`: training loop
- `src/evaluate.py`: BLEU-1..4, CIDEr, BERT-Score
- `notebook.ipynb`: experiments and baselines

## Usage

Run every command from the repository folder. A GPU is recommended.

```bash
# Main model: ViT from scratch, 16x16 patches, 5 captions per image
python -m src.train --encoder vit16

# Baselines
python -m src.train --encoder vit16 --n_caps 1
python -m src.train --encoder vit32
python -m src.train --encoder effnet
python -m src.train --encoder clip

# Metrics on the test split (BLEU-1..4, CIDEr, BERT-Score)
python -m src.evaluate --checkpoint runs/vit16_caps5/best.pt
```

Each run saves in `runs/<encoder>_caps<n_caps>/`: `best.pt` (lowest validation loss), `last.pt` (model, optimizer and epoch, to continue training), `history.json` (losses per epoch) and, after the evaluation, `results_test.json` (metrics) and `predictions_test.json` (each generated caption next to its reference captions).

The ViT uses the 224x224 copies in `data/Images_224`. The frozen EfficientNetV2-S and CLIP encoders read the original images and apply their own preprocessing (resize, centre crop, their normalization), see `get_encoder_transforms` in `src/dataset.py`.

If training is interrupted, run the same command with `--resume runs/<encoder>_caps<n_caps>/last.pt` and it continues from the last finished epoch. In Colab, `notebook.ipynb` saves the runs on Google Drive, so another group member can continue a run from a copy of its folder.

## Results

TODO: table with metrics for the main model and the four baselines.

## Authors

TODO
