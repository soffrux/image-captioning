# Train one captioning model. Example: python -m src.train --run_name vit16
import argparse
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (CaptionDataset, build_vocab, collate_fn, count_words,
                         get_encoder_transforms, get_split)
from src.models import PAD, build_captioner


@dataclass
class Config:
    run_name: str = "vit16"
    data_dir: str = "data"
    out_dir: str = "checkpoints"
    # what changes between the main model and the baselines
    encoder: str = "vit"        # "vit", "efficientnet" or "clip"
    patch_size: int = 16        # only used by "vit"
    n_caps: int = 5             # training captions per image
    # model
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    max_len: int = 25           # words per caption, without <sos> and <eos>
    min_count: int = 5          # rarer words become <unk>
    # optimization
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.05
    epochs: int = 30
    patience: int = 5           # stop after this many epochs without a better validation loss
    seed: int = 0
    num_workers: int = 2
    device: str = "auto"


# Settings that may change when a run is resumed. Changing any other one is an error.
CAN_CHANGE_ON_RESUME = {"data_dir", "out_dir", "epochs", "patience", "num_workers", "device"}


def run_dir(config):
    return Path(config.out_dir) / config.run_name


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def image_dir(data_dir, encoder_name):
    # The ViT uses the small 224x224 copies, the pretrained encoders need the original images
    if encoder_name == "vit":
        return Path(data_dir) / "Images_224"
    return Path(data_dir) / "raw" / "Flicker8k_Dataset"  # the typo is in the official zip


# ---------- loss and learning rate ----------

def caption_loss(model, images, captions):
    # Teacher forcing: from <sos> w1 w2 predict w1 w2 <eos>, i.e. the caption shifted by one
    scores = model(images, captions[:, :-1])
    targets = captions[:, 1:]
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten(), ignore_index=PAD)


def lr_factor(step, warmup_steps, total_steps):
    # Linear warmup (Transformers are unstable with a large lr at the start), then cosine decay
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return 0.5 * (1 + math.cos(math.pi * progress))


# ---------- checkpoints ----------

def trainable_state(model):
    # The frozen backbone never changes and is downloaded again when needed, so don't save it
    return {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.backbone.")}


def load_trainable_state(model, state):
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("encoder.backbone.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch, missing: {missing}, unexpected: {result.unexpected_keys}")


def save_checkpoint(path, checkpoint):
    # Write to a temporary file first: if Colab stops while saving, the old file is still intact
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def check_same_config(config, saved):
    for key, value in asdict(config).items():
        if key not in CAN_CHANGE_ON_RESUME and saved[key] != value:
            raise ValueError(f"cannot resume '{config.run_name}': {key} was {saved[key]}, now {value}. "
                             "Use another run_name.")


def model_from_config(config, vocab_size):
    return build_captioner(config["encoder"], vocab_size, config["patch_size"], config["d_model"],
                           config["n_heads"], config["n_layers"], config["d_ff"], config["dropout"],
                           max_len=config["max_len"] + 2)  # + <sos> and <eos>


# ---------- training ----------

def make_loaders(config, splits, word_to_index):
    train_tf, eval_tf = get_encoder_transforms(config.encoder)
    folder = image_dir(config.data_dir, config.encoder)
    train_data = CaptionDataset(splits["train"], word_to_index, folder, train_tf, config.n_caps, config.max_len)
    # Validation always uses all the captions, so the losses of different runs are comparable
    val_data = CaptionDataset(splits["val"], word_to_index, folder, eval_tf, 5, config.max_len)
    args = dict(batch_size=config.batch_size, collate_fn=collate_fn, num_workers=config.num_workers)
    return DataLoader(train_data, shuffle=True, **args), DataLoader(val_data, **args)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device):
    model.train()
    total = 0.0
    for images, captions, _ in tqdm(loader, desc="train", leave=False):
        images, captions = images.to(device), captions.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            loss = caption_loss(model, images, captions)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total = 0.0
    for images, captions, _ in tqdm(loader, desc="val", leave=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            total += caption_loss(model, images.to(device), captions.to(device)).item()
    return total / len(loader)


def train(config):
    # Train (or resume) a run and return its history, one dictionary per epoch
    device = pick_device(config.device)
    folder = run_dir(config)
    folder.mkdir(parents=True, exist_ok=True)

    splits = get_split(Path(config.data_dir) / "raw")
    # The vocabulary uses all the training captions, also when n_caps = 1, so that
    # every run predicts over the same words
    vocabulary, word_to_index, _ = build_vocab(count_words(splits["train"]), config.min_count)
    train_loader, val_loader = make_loaders(config, splits, word_to_index)

    torch.manual_seed(config.seed)
    model = model_from_config(asdict(config), len(vocabulary)).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)
    total_steps = config.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, max(1, total_steps // 20), total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    history = []

    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        check_same_config(config, saved["config"])
        load_trainable_state(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        torch.manual_seed(config.seed + len(history))  # do not repeat the same shuffling
        print(f"resuming '{config.run_name}' after epoch {len(history)}")

    print(f"{config.run_name}: {sum(p.numel() for p in trainable) / 1e6:.1f}M trainable parameters, "
          f"{len(train_loader.dataset)} training samples, device {device}")

    while len(history) < config.epochs:
        losses = [h["val_loss"] for h in history]
        if losses and len(losses) - 1 - losses.index(min(losses)) >= config.patience:
            print("early stopping")
            break

        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device)
        val_loss = validate(model, val_loader, device)
        history = history + [{"epoch": len(history) + 1, "train_loss": train_loss, "val_loss": val_loss}]
        print(f"epoch {len(history)}: train loss {train_loss:.3f}, val loss {val_loss:.3f}")

        checkpoint = {"config": asdict(config), "vocabulary": vocabulary, "model": trainable_state(model),
                      "history": history}
        if val_loss < min(losses, default=float("inf")):
            save_checkpoint(folder / "best.pt", checkpoint)
        save_checkpoint(folder / "last.pt", {**checkpoint, "optimizer": optimizer.state_dict(),
                                             "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()})
        (folder / "history.json").write_text(json.dumps(history, indent=2))

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in fields(Config):
        parser.add_argument(f"--{field.name}", type=type(field.default), default=field.default)
    train(Config(**vars(parser.parse_args())))
