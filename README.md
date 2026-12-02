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

TODO: training and evaluation commands.

## Results

TODO: table with metrics for the main model and the four baselines.

## Authors

TODO
