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


# COLORS AND STYLE

# One fixed color per run, so a run looks the same in every figure.
# The first 5 are the runs we show in the paper; extra runs get a color from EXTRA_COLORS.
RUN_COLORS = {
    "vit16_caps5": "#257de0",
    "vit16_caps1": "#f47230",
    "vit32_caps5": "#00b894",
    "effnet_caps5": "#f2a600",
    "clip_caps5": "#ee7fac",
}
EXTRA_COLORS = ["#6a4ce2", "#008a17", "#ec4647"]

# Neutral grey for the human captions, used in the diversity plot
REFERENCE_COLOR = "#b0b0b0"

# Main text, secondary text and grid lines
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"

# The two lines of the loss plot
TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"

# Color maps: one hue (light to dark) for counts, blue-grey-red for similarities
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
BLUE_RED = LinearSegmentedColormap.from_list(
    "blue_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#9e1b1c"]
)


# HELPERS

# Color of a run: its own color if it has one, otherwise one of the extra colors
def run_color(name, i=0):
    return RUN_COLORS.get(name, EXTRA_COLORS[i % len(EXTRA_COLORS)])


# Same look for every plot: no top and right border, grey ticks, light grid behind the data
def style(ax, grid_axis="y"):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#c2c2c2")

    ax.tick_params(colors=TEXT_2, labelsize=9)

    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    ax.title.set_color(TEXT)


# Read one of the JSON files that train.py and evaluate.py save in a run folder
def read_json(run_dir, name):
    return json.loads((Path(run_dir) / name).read_text())


# FIRST PLOT: TRAIN AND VALIDATION LOSS CURVES

# One panel per run, with a dot on the epoch that was saved as best.pt
def plot_loss_curves(run_dirs):
    run_dirs = [Path(r) for r in run_dirs]
    width = 4 * len(run_dirs)
    fig, axes = plt.subplots(1, len(run_dirs), figsize=(width, 3.2), sharey=True, squeeze=False)

    for ax, run in zip(axes[0], run_dirs):
        history = read_json(run, "history.json")
        epochs = [h["epoch"] for h in history]
        train = [h["train_loss"] for h in history]
        val = [h["val_loss"] for h in history]

        # the two loss curves
        ax.plot(epochs, train, color=TRAIN_COLOR, linewidth=2, label="train")
        ax.plot(epochs, val, color=VAL_COLOR, linewidth=2, label="validation")

        # mark the epoch with the lowest validation loss, the one kept as best.pt
        best = int(np.argmin(val))
        ax.plot(
            epochs[best], val[best], "o",
            color=VAL_COLOR, markersize=8, markeredgecolor="white", markeredgewidth=2,
        )
        ax.annotate(
            "best.pt", (epochs[best], val[best]),
            textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=TEXT_2,
        )

        # perplexity = exp(loss): roughly how many words the model hesitates between
        perplexity = math.exp(val[best])
        ax.set_title(f"{run.name}\nbest epoch {epochs[best]}, val perplexity {perplexity:.1f}", fontsize=10)
        ax.set_xlabel("epoch", color=TEXT_2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style(ax)

    # the y label and the legend only go on the first panel
    axes[0][0].set_ylabel("loss per word", color=TEXT_2)
    axes[0][0].legend(frameon=False, fontsize=9)

    fig.tight_layout()
    return fig


# SECOND PLOT: TEST METRICS OF EVERY RUN

# One small panel per metric, since BLEU, CIDEr and BERTScore live on very different scales
def plot_metrics(run_dirs):
    run_dirs = [Path(r) for r in run_dirs]
    results = {run.name: read_json(run, "results_test.json") for run in run_dirs}

    # keep only the metrics that every run has
    all_metrics = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr", "BERTScore"]
    metrics = [m for m in all_metrics if all(m in r for r in results.values())]

    names = list(results)
    colors = [run_color(n, i) for i, n in enumerate(names)]
    width = 2.4 * len(metrics)
    fig, axes = plt.subplots(1, len(metrics), figsize=(width, 3.4), squeeze=False)

    for ax, metric in zip(axes[0], metrics):
        values = [results[n][metric] for n in names]

        # one bar per run
        ax.bar(range(len(names)), values, color=colors, width=0.7, edgecolor="white", linewidth=2)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_title(metric, fontsize=10)

        # all runs sit close together near the top for BERTScore, so zoom in
        if metric == "BERTScore":
            ax.set_ylim(min(values) - 2, max(values) + 1)

        style(ax)

    fig.suptitle("Test metrics (x100, higher is better)", color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig


# THIRD PLOT: SUBJECT CONFUSION MATRIX

# Captions are sentences, not classes, so a plain confusion matrix does not apply.
# Instead each caption gets one "subject": the group of its first subject word.
SUBJECT_WORDS = {
    "dog": ["dog", "dogs", "puppy", "puppies"],
    "man": ["man", "men", "guy", "guys"],
    "woman": ["woman", "women", "lady", "ladies"],
    "boy": ["boy", "boys"],
    "girl": ["girl", "girls"],
    "child": ["child", "children", "kid", "kids", "baby", "toddler"],
    "person": [
        "person", "people", "player", "players", "biker", "bikers", "skier", "skiers",
        "surfer", "surfers", "climber", "swimmer", "rider", "riders", "snowboarder",
        "skateboarder", "cyclist", "runner", "runners",
    ],
}
SUBJECTS = list(SUBJECT_WORDS) + ["other"]
WORD_TO_SUBJECT = {w: s for s, words in SUBJECT_WORDS.items() for w in words}


# Subject of one caption: the group of the first subject word it contains
def caption_subject(caption):
    for word in caption.split():
        if word in WORD_TO_SUBJECT:
            return WORD_TO_SUBJECT[word]
    return "other"


# Subject of the 5 human captions: the most common one ("other" only if none has a subject)
def reference_subject(references):
    counts = Counter(caption_subject(r) for r in references)
    named = [(s, n) for s, n in counts.most_common() if s != "other"]
    return named[0][0] if named else "other"


# Count the images for every pair (subject of the human captions, subject of the generated caption)
def subject_confusion(predictions):
    counts = np.zeros((len(SUBJECTS), len(SUBJECTS)), dtype=int)

    for p in predictions.values():
        row = SUBJECTS.index(reference_subject(p["references"]))
        col = SUBJECTS.index(caption_subject(p["prediction"]))
        counts[row, col] += 1

    return SUBJECTS, counts


# Draw one confusion matrix, with each cell as a % of its row
def draw_confusion(ax, counts, labels, title):
    totals = counts.sum(axis=1, keepdims=True)

    # turn counts into shares, so that each row sums to 1
    share = np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)

    # write the % in every non-empty cell, in white on the dark cells
    for r in range(len(labels)):
        for c in range(len(labels)):
            if counts[r, c]:
                color = "white" if share[r, c] > 0.5 else TEXT
                ax.text(c, r, f"{100 * share[r, c]:.0f}", ha="center", va="center", fontsize=8, color=color)

    # each row label also shows how many test images have that subject
    row_labels = [f"{l} ({t})" for l, t in zip(labels, totals[:, 0])]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), row_labels, fontsize=8)
    ax.set_xlabel("subject in the generated caption", color=TEXT_2, fontsize=9)

    # no ticks and no border around the matrix
    ax.tick_params(colors=TEXT_2, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # the diagonal is where the model got the subject right
    accuracy = 100 * np.trace(counts) / max(counts.sum(), 1)
    ax.set_title(f"{title}\nsubject right in {accuracy:.0f}% of images", fontsize=10, color=TEXT)


# One confusion matrix per run, in a grid with up to `columns` matrices per row
def plot_subject_confusion(run_dirs, columns=3):
    run_dirs = [Path(r) for r in run_dirs]
    columns = min(columns, len(run_dirs))
    rows = math.ceil(len(run_dirs) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 4.8 * rows), squeeze=False)

    # hide the empty panels at the end of the grid
    for ax in axes.flat[len(run_dirs):]:
        ax.axis("off")

    for ax, run in zip(axes.flat, run_dirs):
        labels, counts = subject_confusion(read_json(run, "predictions_test.json"))
        draw_confusion(ax, counts, labels, run.name)

    # the y label only goes on the first panel of each row
    for row in axes:
        row[0].set_ylabel("subject in the human captions", color=TEXT_2, fontsize=9)

    fig.tight_layout()
    return fig


# FOURTH PLOT: CAPTION DIVERSITY

# Three simple statistics of a list of captions
def diversity(captions):
    counts = Counter(captions)
    return {
        "distinct words": len({w for c in captions for w in c.split()}),
        "mean length": float(np.mean([len(c.split()) for c in captions])),
        "unique captions (%)": 100 * sum(1 for c in captions if counts[c] == 1) / len(captions),
    }


# Models that say "a dog runs through the grass" for everything use few words and repeat captions.
# The grey bar is the same statistic for one human caption per image.
def plot_diversity(run_dirs):
    run_dirs = [Path(r) for r in run_dirs]
    predictions = {run.name: read_json(run, "predictions_test.json") for run in run_dirs}

    # the human captions come first, then one entry per run
    first = next(iter(predictions.values()))
    stats = {"human": diversity([p["references"][0] for p in first.values()])}
    for name, preds in predictions.items():
        stats[name] = diversity([p["prediction"] for p in preds.values()])

    names = list(stats)
    colors = [REFERENCE_COLOR] + [run_color(n, i) for i, n in enumerate(names[1:])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

    # one panel per statistic, one bar per run
    for ax, key in zip(axes, stats["human"]):
        values = [stats[n][key] for n in names]
        ax.bar(range(len(names)), values, color=colors, width=0.7, edgecolor="white", linewidth=2)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_title(key, fontsize=10)
        style(ax)

    fig.suptitle("Caption diversity on the test images", color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig


# FIFTH PLOT: BEST AND WORST CAPTIONS

# CIDEr of each image alone (x100).
# It uses word statistics of the whole set, so it is computed on all images at once.
def per_image_cider(predictions):
    names = list(predictions)
    gts = {n: predictions[n]["references"] for n in names}
    res = {n: [predictions[n]["prediction"]] for n in names}
    _, scores = Cider().compute_score(gts, res)
    return {n: 100 * float(s) for n, s in zip(names, scores)}


# Top row: the k images with the highest CIDEr, bottom row: the k lowest
def plot_best_and_worst(run_dir, data_dir="data", k=3):
    run_dir = Path(run_dir)
    predictions = read_json(run_dir, "predictions_test.json")

    # rank the images by their CIDEr
    scores = per_image_cider(predictions)
    ranked = sorted(scores, key=scores.get, reverse=True)
    rows = [("best", ranked[:k]), ("worst", ranked[::-1][:k])]

    # full size photos if we have them, otherwise the 224x224 copies (the tests only have those)
    folder = Path(data_dir) / "raw" / "Flicker8k_Dataset"
    if not folder.exists():
        folder = Path(data_dir) / "Images_224"

    fig, axes = plt.subplots(2, k, figsize=(4.2 * k, 8.4), squeeze=False, layout="constrained")

    for r, (label, names) in enumerate(rows):
        for ax, name in zip(axes[r], names):
            ax.imshow(Image.open(folder / name).convert("RGB"))
            ax.axis("off")

            # title: the score, then the model caption and one human caption
            p = predictions[name]
            lines = [f"{label}, CIDEr {scores[name]:.0f}"]
            lines += textwrap.wrap(f"model: {p['prediction']}", 50)
            lines += textwrap.wrap(f"human: {p['references'][0]}", 50)
            ax.set_title("\n".join(lines), fontsize=8, color=TEXT, loc="left")

    fig.suptitle(f"{run_dir.name}: best and worst test captions", color=TEXT, fontsize=11)
    return fig


# SIXTH PLOT: WHERE THE DECODER LOOKS (CROSS-ATTENTION)

# Same steps as evaluate.py: rebuild the model from the config saved in best.pt
def load_model(run_dir):
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=True)
    model = model_from_config(ckpt["config"], len(ckpt["word_to_index"]))
    model.load_state_dict(ckpt["model"])
    index_to_word = {i: w for w, i in ckpt["word_to_index"].items()}
    return model.to(device).eval(), ckpt["config"], index_to_word


# Generate a caption, then run the decoder once more on it and read the attention weights
# of the last decoder block's cross-attention: for each word, how much it looked at each image region.
# A forward hook reads them from outside, so models.py does not change.
@torch.no_grad()
def cross_attention(model, image, max_words=25):
    images = image.unsqueeze(0).to(device)
    words = model.generate(images, max_words)[0]
    attention = model.decoder.blocks[-1].cross_attn
    captured = {}

    # recompute the attention weights from the inputs of the cross-attention layer
    def hook(module, inputs, output):
        q, kv = inputs[0], inputs[1]
        Q = module.split_heads(module.W_q(q))
        K = module.split_heads(module.W_k(kv))

        # shape [1, heads, words, regions]
        weights = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(module.d_head), dim=-1)

        # average over the heads, shape [words, regions]
        captured["weights"] = weights.mean(dim=1)[0]

    handle = attention.register_forward_hook(hook)
    try:
        model(images, torch.tensor([[SOS] + words], device=device))
    finally:
        handle.remove()

    # position t reads <sos> + words[:t] and predicts words[t]; the last one (predicting <eos>) is dropped
    return words, captured["weights"][:len(words)].cpu().numpy()


# The model's own resize and crop, without the normalization, so the photo lines up with the regions
def display_transform(encoder):
    _, eval_tf = get_encoder_transforms(encoder)
    skip = (transforms.ToTensor, transforms.Normalize)
    return transforms.Compose([t for t in eval_tf.transforms if not isinstance(t, skip)])


# One row per image: the photo, then one panel per generated word. Bright = where the word looked.
def plot_cross_attention(run_dir, names, data_dir="data", max_panels=12):
    model, config, index_to_word = load_model(run_dir)
    encoder = config["encoder"]
    _, eval_tf = get_encoder_transforms(encoder)
    show_tf = display_transform(encoder)
    folder = image_dir(data_dir, encoder)

    size = (1.6 * (max_panels + 1), 2 * len(names))
    fig, axes = plt.subplots(len(names), max_panels + 1, figsize=size, squeeze=False)

    for row, name in zip(axes, names):
        photo = Image.open(Path(folder) / name).convert("RGB")
        words, weights = cross_attention(model, eval_tf(photo), config["max_len"] - 2)
        shown = np.asarray(show_tf(photo))
        h, w = shown.shape[:2]

        # the regions form a square grid: 14x14, 7x7 or 12x12
        side = math.isqrt(weights.shape[1])

        # first panel: the photo itself
        row[0].imshow(shown)
        row[0].set_title(name, fontsize=7, color=TEXT_2)

        # then one panel per word, darkening the regions the word did not look at
        for ax, word, weight in zip(row[1:], words, weights):
            grid = (weight / weight.max()).reshape(side, side)
            shade = np.zeros((side, side, 4))
            shade[..., 3] = 0.8 * (1 - grid)

            ax.imshow(shown)
            ax.imshow(shade, extent=(0, w, h, 0), interpolation="bilinear")
            ax.set_title(index_to_word[word], fontsize=9, color=TEXT)

        for ax in row:
            ax.axis("off")

    title = f"{Path(run_dir).name}: where each generated word looks (last decoder block, mean of heads)"
    fig.suptitle(title, color=TEXT, fontsize=11)
    fig.tight_layout()
    return fig


# SEVENTH PLOT: WHAT THE VIT LEARNED ABOUT POSITIONS

# Cosine similarity between the learned position embeddings of our ViT, as in the ViT paper.
# Small square (r, c) shows how similar patch (r, c) is to every other patch.
# If the model learned the 2D layout, each square is bright around its own position.
def plot_position_similarity(run_dir):
    model, config, _ = load_model(run_dir)
    if not config["encoder"].startswith("vit"):
        raise ValueError("only our ViT learns its position embeddings from scratch")

    # cosine similarity between every pair of position embeddings
    pos = model.encoder.position_embedding[0].detach().cpu()
    pos = pos / pos.norm(dim=-1, keepdim=True)
    similarity = (pos @ pos.T).numpy()
    side = math.isqrt(len(pos))

    # lay out one small square per patch, with one empty pixel between squares
    cell = side + 1
    mosaic = np.full((side * cell, side * cell), np.nan)
    for i in range(len(pos)):
        r, c = divmod(i, side)
        mosaic[r * cell:r * cell + side, c * cell:c * cell + side] = similarity[i].reshape(side, side)

    fig, ax = plt.subplots(figsize=(6.4, 6))
    shown = ax.imshow(mosaic, cmap=BLUE_RED, vmin=-1, vmax=1)
    ax.axis("off")

    # color bar on the right
    colorbar = fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("cosine similarity", color=TEXT_2)
    colorbar.outline.set_visible(False)

    title = f"{Path(run_dir).name}: similarity of the {side}x{side} learned patch positions"
    ax.set_title(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig
