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
- `tests/`: automated tests

## Usage

Run every command from the repository folder. A GPU is recommended.

```bash
# Main model: ViT from scratch, 16x16 patches, 5 captions per image
python -m src.train --run_name vit16

# Baselines
python -m src.train --run_name vit16_1cap   --n_caps 1
python -m src.train --run_name vit32        --patch_size 32
python -m src.train --run_name efficientnet --encoder efficientnet
python -m src.train --run_name clip         --encoder clip

# Metrics on the test split (BLEU-1..4, CIDEr, BERT-Score)
python -m src.evaluate --checkpoint checkpoints/vit16/best.pt

# Tests
python -m pytest tests
```

Each run saves in `checkpoints/<run_name>/`: `best.pt` (lowest validation loss), `last.pt`, `history.json` (losses per epoch) and, after the evaluation, `test_results.json` (metrics and all generated captions). All the options are in `Config` in `src/train.py`.

If training is interrupted, run the same command again and it continues from the last finished epoch. In Colab, `notebook.ipynb` saves the checkpoints on Google Drive, so another group member can continue a run from a copy of its folder.

## Results

TODO: table with metrics for the main model and the four baselines.

## Authors

TODO
