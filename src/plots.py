# Figures for the report. They only read what train.py and evaluate.py already save:
# history.json, results_test.json, predictions_test.json and best.pt.
# Every function returns a matplotlib figure. Example, in the notebook:
#     from src import plots
#     plots.plot_loss_curves([f'{OUT}/{run}' for run in RUNS])
import json
import math
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from PIL import Image
from pycocoevalcap.cider.cider import Cider
from torchvision import transforms

from src.dataset import get_encoder_transforms, image_dir
from src.models import SOS
from src.train import model_from_config

device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- colours and style ----------

# One fixed colour per run, so a run has the same colour in every figure.
RUN_COLORS = {"vit16_caps5": "#257de0", "vit16_caps1": "#f47230", "vit32_caps5": "#00b894",
              "effnet_caps5": "#f2a600", "clip_caps5": "#ee7fac"}
EXTRA_COLORS = ["#6a4ce2", "#008a17", "#ec4647"]
REFERENCE_COLOR = "#b0b0b0"          # the human captions, in neutral grey
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"

# Sequential (one hue, light to dark) for counts, diverging (blue, grey, red) for similarities.
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
BLUE_RED = LinearSegmentedColormap.from_list("blue_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#9e1b1c"])


def run_color(name, i=0):
    return RUN_COLORS.get(name, EXTRA_COLORS[i % len(EXTRA_COLORS)])


def style(ax, grid_axis="y"):
    # Quiet axes: no box, light grid behind the data, grey ticks
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=TEXT_2, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax.title.set_color(TEXT)


def read_json(run_dir, name):
    return json.loads((Path(run_dir) / name).read_text())


# ---------- 1. loss curves ----------

def plot_loss_curves(run_dirs):
    # One panel per run: train and validation loss, with a dot on the epoch kept as best.pt
    run_dirs = [Path(r) for r in run_dirs]
    fig, axes = plt.subplots(1, len(run_dirs), figsize=(4 * len(run_dirs), 3.2), sharey=True, squeeze=False)
    for ax, run in zip(axes[0], run_dirs):
        history = read_json(run, "history.json")
        epochs = [h["epoch"] for h in history]
        val = [h["val_loss"] for h in history]
        ax.plot(epochs, [h["train_loss"] for h in history], color=TRAIN_COLOR, linewidth=2, label="train")
        ax.plot(epochs, val, color=VAL_COLOR, linewidth=2, label="validation")

        best = int(np.argmin(val))
        ax.plot(epochs[best], val[best], "o", color=VAL_COLOR, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.annotate("best.pt", (epochs[best], val[best]), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color=TEXT_2)

        # perplexity = exp(loss): "the model hesitates between this many words on average"
        ax.set_title(f"{run.name}\nbest epoch {epochs[best]}, val perplexity {math.exp(val[best]):.1f}", fontsize=10)
        ax.set_xlabel("epoch", color=TEXT_2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style(ax)
    axes[0][0].set_ylabel("loss per word", color=TEXT_2)
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


# ---------- 2. metrics of every run ----------

def plot_metrics(run_dirs):
    # One small panel per metric, since BLEU-4, CIDEr and BERTScore live on very different scales
    run_dirs = [Path(r) for r in run_dirs]
    results = {run.name: read_json(run, "results_test.json") for run in run_dirs}
    metrics = [m for m in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr", "BERTScore"]
               if all(m in r for r in results.values())]
    names = list(results)
    colors = [run_color(n, i) for i, n in enumerate(names)]

    fig, axes = plt.subplots(1, len(metrics), figsize=(2.4 * len(metrics), 3.4), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        values = [results[n][metric] for n in names]
        ax.bar(range(len(names)), values, color=colors, width=0.7, edgecolor="white", linewidth=2)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_title(metric, fontsize=10)
        if metric == "BERTScore":        # all runs sit close together near the top, so zoom in
            ax.set_ylim(min(values) - 2, max(values) + 1)
        style(ax)
    fig.suptitle("Test metrics (x100, higher is better)", color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig


# ---------- 3. subject confusion matrix ----------

# Captions are sentences, not classes, so a plain confusion matrix does not apply.
# Instead each caption gets one "subject": the group of its first subject word.
SUBJECT_WORDS = {
    "dog": ["dog", "dogs", "puppy", "puppies"],
    "man": ["man", "men", "guy", "guys"],
    "woman": ["woman", "women", "lady", "ladies"],
    "boy": ["boy", "boys"],
    "girl": ["girl", "girls"],
    "child": ["child", "children", "kid", "kids", "baby", "toddler"],
    "person": ["person", "people", "player", "players", "biker", "bikers", "skier", "skiers",
               "surfer", "surfers", "climber", "swimmer", "rider", "riders", "snowboarder",
               "skateboarder", "cyclist", "runner", "runners"],
}
SUBJECTS = list(SUBJECT_WORDS) + ["other"]
WORD_TO_SUBJECT = {w: s for s, words in SUBJECT_WORDS.items() for w in words}


def caption_subject(caption):
    for word in caption.split():
        if word in WORD_TO_SUBJECT:
            return WORD_TO_SUBJECT[word]
    return "other"


def reference_subject(references):
    # The most common subject over the 5 human captions ("other" only if none has a subject)
    counts = Counter(caption_subject(r) for r in references)
    named = [(s, n) for s, n in counts.most_common() if s != "other"]
    return named[0][0] if named else "other"


def subject_confusion(predictions):
    # rows: subject of the human captions, columns: subject of the generated caption
    counts = np.zeros((len(SUBJECTS), len(SUBJECTS)), dtype=int)
    for p in predictions.values():
        counts[SUBJECTS.index(reference_subject(p["references"])), SUBJECTS.index(caption_subject(p["prediction"]))] += 1
    return SUBJECTS, counts


def draw_confusion(ax, counts, labels, title):
    totals = counts.sum(axis=1, keepdims=True)
    share = np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)   # each row sums to 1
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for r in range(len(labels)):
        for c in range(len(labels)):
            if counts[r, c]:
                ax.text(c, r, f"{100 * share[r, c]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if share[r, c] > 0.5 else TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), [f"{l} ({t})" for l, t in zip(labels, totals[:, 0])], fontsize=8)
    ax.set_xlabel("subject in the generated caption", color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_2, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    accuracy = 100 * np.trace(counts) / max(counts.sum(), 1)
    ax.set_title(f"{title}\nsubject right in {accuracy:.0f}% of images", fontsize=10, color=TEXT)


def plot_subject_confusion(run_dirs, columns=3):
    # Cells are % of each row; the number after each row label is how many test images have that subject
    run_dirs = [Path(r) for r in run_dirs]
    columns = min(columns, len(run_dirs))
    rows = math.ceil(len(run_dirs) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 4.8 * rows), squeeze=False)
    for ax in axes.flat[len(run_dirs):]:
        ax.axis("off")
    for ax, run in zip(axes.flat, run_dirs):
        labels, counts = subject_confusion(read_json(run, "predictions_test.json"))
        draw_confusion(ax, counts, labels, run.name)
    for row in axes:
        row[0].set_ylabel("subject in the human captions", color=TEXT_2, fontsize=9)
    fig.tight_layout()
    return fig


# ---------- 4. caption diversity ----------

def diversity(captions):
    counts = Counter(captions)
    return {
        "distinct words": len({w for c in captions for w in c.split()}),
        "mean length": float(np.mean([len(c.split()) for c in captions])),
        "unique captions (%)": 100 * sum(1 for c in captions if counts[c] == 1) / len(captions),
    }


def plot_diversity(run_dirs):
    # Models that say "a dog runs through the grass" for everything use few words and repeat captions.
    # The grey bar is the same statistic for one human caption per image.
    run_dirs = [Path(r) for r in run_dirs]
    predictions = {run.name: read_json(run, "predictions_test.json") for run in run_dirs}
    first = next(iter(predictions.values()))
    stats = {"human": diversity([p["references"][0] for p in first.values()])}
    stats.update({n: diversity([p["prediction"] for p in preds.values()]) for n, preds in predictions.items()})
    names = list(stats)
    colors = [REFERENCE_COLOR] + [run_color(n, i) for i, n in enumerate(names[1:])]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, key in zip(axes, stats["human"]):
        ax.bar(range(len(names)), [stats[n][key] for n in names], color=colors, width=0.7, edgecolor="white", linewidth=2)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_title(key, fontsize=10)
        style(ax)
    fig.suptitle("Caption diversity on the test images", color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig


# ---------- 5. best and worst captions ----------

def per_image_cider(predictions):
    # CIDEr of each image alone (x100). It uses word statistics of the whole set, so compute it on all images at once.
    names = list(predictions)
    gts = {n: predictions[n]["references"] for n in names}
    res = {n: [predictions[n]["prediction"]] for n in names}
    _, scores = Cider().compute_score(gts, res)
    return {n: 100 * float(s) for n, s in zip(names, scores)}


def plot_best_and_worst(run_dir, data_dir="data", k=3):
    # Top row: the k images with the highest CIDEr, bottom row: the k lowest
    run_dir = Path(run_dir)
    predictions = read_json(run_dir, "predictions_test.json")
    scores = per_image_cider(predictions)
    ranked = sorted(scores, key=scores.get, reverse=True)
    rows = [("best", ranked[:k]), ("worst", ranked[::-1][:k])]
    folder = Path(data_dir) / "raw" / "Flicker8k_Dataset"
    if not folder.exists():                      # the tests only have the 224x224 copies
        folder = Path(data_dir) / "Images_224"

    fig, axes = plt.subplots(2, k, figsize=(4.2 * k, 8.4), squeeze=False, layout="constrained")
    for r, (label, names) in enumerate(rows):
        for ax, name in zip(axes[r], names):
            ax.imshow(Image.open(folder / name).convert("RGB"))
            ax.axis("off")
            p = predictions[name]
            text = [f"{label}, CIDEr {scores[name]:.0f}"] + textwrap.wrap(f"model: {p['prediction']}", 50) \
                + textwrap.wrap(f"human: {p['references'][0]}", 50)
            ax.set_title("\n".join(text), fontsize=8, color=TEXT, loc="left")
    fig.suptitle(f"{run_dir.name}: best and worst test captions", color=TEXT, fontsize=11)
    return fig


# ---------- 6. where the decoder looks (cross-attention) ----------

def load_model(run_dir):
    # Same steps as evaluate.py: rebuild the model from the config saved in best.pt
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    model = model_from_config(ckpt["config"], len(ckpt["word_to_index"]))
    model.load_state_dict(ckpt["model"])
    index_to_word = {i: w for w, i in ckpt["word_to_index"].items()}
    return model.to(device).eval(), ckpt["config"], index_to_word


@torch.no_grad()
def cross_attention(model, image, max_words=25):
    # Generate a caption, then run the decoder once more on it and read the attention weights
    # of the last decoder block's cross-attention: for each word, how much it looked at each image region.
    # A forward hook reads them from outside, so models.py does not change.
    images = image.unsqueeze(0).to(device)
    words = model.generate(images, max_words)[0]
    attention = model.decoder.blocks[-1].cross_attn
    captured = {}

    def hook(module, inputs, output):
        q, kv = inputs[0], inputs[1]
        Q, K = module.split_heads(module.W_q(q)), module.split_heads(module.W_k(kv))
        weights = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(module.d_head), dim=-1)  # [1, H, L, regions]
        captured["weights"] = weights.mean(dim=1)[0]  # average of the heads -> [L, regions]

    handle = attention.register_forward_hook(hook)
    try:
        model(images, torch.tensor([[SOS] + words], device=device))
    finally:
        handle.remove()
    # position t reads <sos> + words[:t] and predicts words[t]; the last position (predicting <eos>) is dropped
    return words, captured["weights"][:len(words)].cpu().numpy()


def display_transform(encoder):
    # The model's own resize and crop, without the normalization, so the photo lines up with the regions
    _, eval_tf = get_encoder_transforms(encoder)
    return transforms.Compose([t for t in eval_tf.transforms
                               if not isinstance(t, (transforms.ToTensor, transforms.Normalize))])


def plot_cross_attention(run_dir, names, data_dir="data", max_panels=12):
    # One row per image: the photo, then one panel per generated word. Bright = where the word looked.
    model, config, index_to_word = load_model(run_dir)
    encoder = config["encoder"]
    _, eval_tf = get_encoder_transforms(encoder)
    show_tf = display_transform(encoder)
    folder = image_dir(data_dir, encoder)

    fig, axes = plt.subplots(len(names), max_panels + 1, figsize=(1.6 * (max_panels + 1), 2 * len(names)), squeeze=False)
    for row, name in zip(axes, names):
        photo = Image.open(Path(folder) / name).convert("RGB")
        words, weights = cross_attention(model, eval_tf(photo), config["max_len"] - 2)
        shown = np.asarray(show_tf(photo))
        h, w = shown.shape[:2]
        side = math.isqrt(weights.shape[1])  # regions form a square grid: 14x14, 7x7 or 12x12

        row[0].imshow(shown)
        row[0].set_title(name, fontsize=7, color=TEXT_2)
        for ax, word, weight in zip(row[1:], words, weights):
            grid = (weight / weight.max()).reshape(side, side)
            shade = np.zeros((side, side, 4))
            shade[..., 3] = 0.8 * (1 - grid)          # darken the regions the word did not look at
            ax.imshow(shown)
            ax.imshow(shade, extent=(0, w, h, 0), interpolation="bilinear")
            ax.set_title(index_to_word[word], fontsize=9, color=TEXT)
        for ax in row:
            ax.axis("off")
    fig.suptitle(f"{Path(run_dir).name}: where each generated word looks (last decoder block, mean of heads)",
                 color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig


# ---------- 7. what the ViT learned about positions ----------

def plot_position_similarity(run_dir):
    # Cosine similarity between the learned position embeddings of our ViT, as in the ViT paper.
    # Small square (r, c) shows how similar patch (r, c) is to every other patch.
    # If the model learned the 2D layout, each square is bright around its own position.
    model, config, _ = load_model(run_dir)
    if not config["encoder"].startswith("vit"):
        raise ValueError("only our ViT learns its position embeddings from scratch")
    pos = model.encoder.position_embedding[0].detach().cpu()
    pos = pos / pos.norm(dim=-1, keepdim=True)
    similarity = (pos @ pos.T).numpy()
    side = math.isqrt(len(pos))

    cell = side + 1                                    # one empty pixel between squares
    mosaic = np.full((side * cell, side * cell), np.nan)
    for i in range(len(pos)):
        r, c = divmod(i, side)
        mosaic[r * cell:r * cell + side, c * cell:c * cell + side] = similarity[i].reshape(side, side)

    fig, ax = plt.subplots(figsize=(6.4, 6))
    shown = ax.imshow(mosaic, cmap=BLUE_RED, vmin=-1, vmax=1)
    ax.axis("off")
    colorbar = fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("cosine similarity", color=TEXT_2)
    colorbar.outline.set_visible(False)
    ax.set_title(f"{Path(run_dir).name}: similarity of the {side}x{side} learned patch positions", fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig
