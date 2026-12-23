# Image captioning on Flickr8k

Deep Learning project (VUB, 2026-2027). We built an image captioning model in PyTorch: a Vision Transformer encoder and a Transformer decoder with cross-attention, both written from scratch. We compare it with four baselines. The results and figures are in the notebook and in the report.

## Requirements

Python 3 and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

A GPU is recommended for training. The notebook is made to run in Google Colab.

## Data

```bash
python download_data.py
```

This downloads Flickr8k into `data/` and makes 224x224 copies of the images. We use the split files that come with the dataset (6000 train / 1000 validation / 1000 test images), which is Karpathy's split.

## Running in Colab

Open `notebook.ipynb` in Colab, choose a GPU runtime and run all cells. The notebook clones this repository, installs the packages, downloads the data, and then trains and evaluates the five models one after the other. Everything is saved on Google Drive in `MyDrive/image-captioning/runs`. If a model is already finished there, its cell prints the saved results and does not train it again.

## Running locally

Training, one command per model:

```bash
python -m src.train --encoder vit16
python -m src.train --encoder vit16 --n_caps 1
python -m src.train --encoder vit32
python -m src.train --encoder effnet
python -m src.train --encoder clip
```

The first one is our main model: a ViT with 16x16 patches, trained on all 5 captions of each image. The other four are the baselines: only 1 caption per image, 32x32 patches, a frozen pretrained EfficientNetV2-S, and a frozen pretrained CLIP image encoder. Other options (number of epochs, batch size, learning rate) are listed with `python -m src.train --help`.

Each run is saved in `runs/<encoder>_caps<n>/`. `best.pt` is the epoch with the lowest validation loss and `last.pt` is the last epoch. If training stops, you can continue it by adding `--resume runs/<encoder>_caps<n>/last.pt` to the same command.

Evaluation on the test set (BLEU-1 to 4, CIDEr and BERTScore):

```bash
python -m src.evaluate --checkpoint runs/vit16_caps5/best.pt
```

This writes `results_test.json` (the scores) and `predictions_test.json` (the generated captions) in the same folder. The figures are made at the end of the notebook, with the functions in `src/plots.py`.

## Our results

The `results/` folder has the output of our five runs, one folder per model: `history.json` (train and validation loss per epoch), `results_test.json` (test scores) and `predictions_test.json` (the caption the model wrote for each test image, next to the 5 human captions). The trained models themselves are not in the repository because they are too big.

The `figures/` folder has the figures made by the notebook (loss curves, test scores, subject confusion matrix, caption diversity, best and worst captions, attention maps and position embeddings). They are the same as in the notebook and the report.

## Files

The code is in the src folder. dataset.py cleans the captions, builds the vocabulary and loads the data. transformer.py has the attention and the Transformer blocks. models.py has the encoders, the decoder and the caption generation. train.py trains a model, evaluate.py computes the test scores and plots.py makes the figures.

download_data.py downloads the dataset, notebook.ipynb runs everything in Colab, and the results folder has our scores, loss histories and generated captions.

## Who did what

**Fausto Genga:** wrote the models: our ViT encoder, the caption decoder, the frozen EfficientNetV2-S and CLIP encoders and the caption generation. Also wrote the training and evaluation scripts, the preprocessing for each encoder, the figures and the Colab notebook, and trained and evaluated the five models.

<br>

**Luca [surname]:** wrote the attention from scratch (multi-head attention, the causal mask and the encoder and decoder blocks), the caption encoding and data loading, and the script that downloads the data. Also set up the project and the Colab environment.

<br>

**Sofia [surname]:** wrote the first version of the model, training and evaluation scripts. [TODO: complete]

<br>

All three of us worked on the report and the presentation.
