---
noteId: "c6a9c890fe3a11f19eaddd14f5cb2481"
tags: []

---

# Image captioning on Flickr8k

This project teaches a computer to look at a photo and write one sentence about it, like *"a dog runs through the snow"*.

The model has two parts, and we wrote both of them from scratch in PyTorch:

- a **Vision Transformer (ViT)** that reads the image,
- a **Transformer decoder** that writes the caption one word at a time.

It is our group project for the Deep Learning course at VUB (2026–2027).

## How the model works

1. **Reading the image.** The image (224×224) is cut into small squares of 16×16 pixels, which gives 196 patches. The ViT turns each patch into a vector and lets the patches share information through self-attention.
2. **Writing the caption.** The decoder starts from a `<sos>` (start) token and predicts the next word, then the next, until it writes `<eos>` (end). At every step it looks at two things:
   - the words written so far (masked self-attention, so it can never peek at future words),
   - the image patches (cross-attention, so it can pick the part of the image that matters for the next word).
3. **Training.** We show the model the correct caption, shifted by one word, and ask it to predict each next word (teacher forcing, cross-entropy loss). We train for 30 epochs with AdamW and keep the epoch with the lowest validation loss.
4. **Testing.** The model writes captions on its own, always choosing the most likely next word (greedy decoding).

## How to run it

### In Google Colab (easiest)

1. Open `notebook.ipynb` in Colab and choose a GPU runtime (*Runtime → Change runtime type → GPU*).
2. Click *Run all*.

The notebook connects your Google Drive and saves everything in `MyDrive/image-captioning/runs/`. If a run is already finished there, the notebook does not train or evaluate it again. It prints the saved training log and scores instead, so it is safe to run it again.

If a session stops halfway through a training run, add `--resume {OUT}/<run>/last.pt` to that run's cell and it continues from the last finished epoch.

### On your own computer

```bash
git clone https://github.com/soffrux/image-captioning.git
cd image-captioning
pip install -r requirements.txt
python download_data.py            # downloads Flickr8k and resizes the images (a few minutes)

python -m src.train --encoder vit16                      # main model
python -m src.evaluate --checkpoint runs/vit16_caps5/best.pt
```

The other experiments use the same commands with a different option:

```bash
python -m src.train --encoder vit16 --n_caps 1   # 1 caption per image instead of 5
python -m src.train --encoder vit32              # bigger patches (32x32)
python -m src.train --encoder effnet             # pretrained EfficientNetV2-S, frozen
python -m src.train --encoder clip               # pretrained CLIP image encoder, frozen
```

A GPU is strongly recommended. Each run saves its own folder `runs/<encoder>_caps<n>/` with:

| file | what it is |
|---|---|
| `best.pt` | the model at its best epoch (lowest validation loss) |
| `last.pt` | the latest epoch, with the optimizer, to continue training |
| `history.json` | train and validation loss for every epoch |
| `results_test.json` | the test scores |
| `predictions_test.json` | every generated caption next to the 5 human ones |

## What is in the repository

| file | what it does |
|---|---|
| `download_data.py` | downloads Flickr8k and makes 224×224 copies of the images |
| `src/dataset.py` | cleans the captions, builds the vocabulary, loads images and captions |
| `src/transformer.py` | attention and Transformer blocks, written from scratch |
| `src/models.py` | the encoders (ViT, EfficientNet, CLIP), the decoder and caption generation |
| `src/train.py` | the training loop |
| `src/evaluate.py` | BLEU-1 to 4, CIDEr and BERTScore on the test images |
| `src/plots.py` | the figures |
| `notebook.ipynb` | runs all experiments and shows the results and figures |

## Data

We use **Flickr8k**: 8000 photos, each with 5 captions written by people. The split is 6000 training, 1000 validation and 1000 test images. This is Karpathy's split, as the assignment asks. We checked it against Karpathy's `dataset_flickr8k.json`: every image is in the same split and all 40 000 captions match ours.

Captions are lowercased and stripped of punctuation. The vocabulary keeps the words that appear at least 5 times in the training captions: 2539 tokens, including `<pad>`, `<sos>`, `<eos>` and `<unk>`.

## Experiments

We trained a main model and four variations. Each variation changes one thing, so we can see what that thing does:

| run | encoder | captions per image | what it tests |
|---|---|---|---|
| `vit16_caps5` (main) | our ViT, 16×16 patches, trained from scratch | 5 | — |
| `vit16_caps1` | same | 1 | how much the extra captions help |
| `vit32_caps5` | our ViT, 32×32 patches | 5 | the effect of patch size |
| `effnet_caps5` | EfficientNetV2-S, pretrained on ImageNet, frozen | 5 | a pretrained CNN encoder |
| `clip_caps5` | CLIP ViT-B/32 image encoder, pretrained, frozen | 5 | an encoder pretrained on images *and* text |

The decoder is the same in every run.

## Results

Scores on the 1000 test images (×100, higher is better):

| run | BLEU-1 | BLEU-4 | CIDEr | BERTScore | best epoch |
|---|---|---|---|---|---|
| `vit16_caps5` (main) | 48.3 | 11.3 | 23.5 | 91.6 | 11 |
| `vit16_caps1` | 43.7 | 7.8 | 15.0 | 90.5 | 12 |
| `vit32_caps5` | 44.1 | 9.4 | 19.1 | 91.1 | 8 |
| `effnet_caps5` | 59.8 | 19.4 | 53.4 | 92.7 | 6 |
| `clip_caps5` | **65.6** | **24.9** | **65.8** | **93.2** | 6 |

What we learned:

- **Pretraining matters most.** With only 6000 training images, our ViT trained from scratch learns the general idea ("a man", "a dog", "grass") but often gets the details wrong. The pretrained encoders already know what things look like, and CLIP almost triples the CIDEr score.
- **5 captions are better than 1.** With a single caption per image, the model sees fewer ways to describe a scene and repeats the same few sentences much more often.
- **Smaller patches are better.** 16×16 patches give the decoder 196 image regions to look at instead of 49, and the captions get more accurate.
- **Every model overfits after a few epochs.** The validation loss is lowest around epoch 6 to 12 and then goes up again, which is why we keep `best.pt` and not the last epoch.

The notebook also draws the figures we use in the report and saves them in `runs/figures/`:

- loss curves,
- the scores side by side,
- a "subject" confusion matrix (does the caption name the right subject: dog, man, woman, child…?),
- caption diversity,
- the best and worst captions,
- where the decoder looks in the image for each word,
- what the ViT's position embeddings learned.

## Who did what

| member | contribution |
|---|---|
| Fausto Genga | TODO |
| Luca | TODO |
| Sofia | TODO |
