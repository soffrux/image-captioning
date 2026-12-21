# Train one captioning model. Example: python -m src.train --encoder vit16
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import (get_split, count_words, build_vocab, CaptionDataset,
                         collate_fn, get_encoder_transforms, image_dir)
from src.models import build_captioner

device = "cuda" if torch.cuda.is_available() else "cpu"


def model_from_config(config, vocab_size):
    # "vit16" / "vit32": our ViT with 16x16 / 32x32 patches. "effnet" / "clip": frozen pretrained encoders.
    name = {"vit16": "vit", "vit32": "vit", "effnet": "efficientnet", "clip": "clip"}[config["encoder"]]
    patch_size = 32 if config["encoder"] == "vit32" else 16
    return build_captioner(name, vocab_size, patch_size, config["d_model"], config["n_heads"],
                           config["n_layers"], config["d_ff"], config["dropout"], config["max_len"])


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def run_epoch(model, loader, criterion, optimizer=None):
    # One pass over the data. With an optimizer we train, without it we only evaluate.
    # Returns the average loss per (non-pad) token.
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0

    for images, captions, _ in loader:
        images, captions = images.to(device), captions.to(device)

        # teacher forcing: the model sees the caption up to word t and must predict word t+1
        inp, tgt = captions[:, :-1], captions[:, 1:]

        with torch.set_grad_enabled(training):
            logits = model(images, inp)                                    # [B, L, vocab]
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))

        if training:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # avoids exploding gradients
            optimizer.step()

        n = (tgt != 0).sum().item()          # number of real (non-pad) target tokens
        total_loss += loss.item() * n
        total_tokens += n

    return total_loss / total_tokens


def train(encoder, n_caps=5, epochs=30, batch_size=64, lr=3e-4,
          d_model=256, n_heads=4, d_ff=1024, n_layers=4, dropout=0.1,
          max_words=25, min_count=5, data_dir="data", out_root="runs",
          resume=None, num_workers=2):
    # encoder: "vit16" | "vit32" | "effnet" | "clip"
    torch.manual_seed(0)    # same initialization and shuffling every time -> comparable runs

    out_dir = Path(out_root) / f"{encoder}_caps{n_caps}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ----
    data = get_split(Path(data_dir) / "raw")
    ckpt = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if ckpt:
        word_to_index = ckpt["word_to_index"]               # keep the vocabulary of the first run
    else:
        _, word_to_index, _ = build_vocab(count_words(data["train"]), min_count)

    # each encoder gets the preprocessing it expects (the pretrained ones: original images, centre crop)
    train_tf, eval_tf = get_encoder_transforms(encoder)
    images = image_dir(data_dir, encoder)

    # train: n_caps captions per image. val: always all 5, so the val loss is
    # comparable between runs that use a different n_caps
    train_ds = CaptionDataset(data["train"], word_to_index, images, train_tf, n_caps, max_words)
    val_ds = CaptionDataset(data["val"], word_to_index, images, eval_tf, 5, max_words)
    train_loader = DataLoader(train_ds, batch_size, shuffle=True, drop_last=True,
                              collate_fn=collate_fn, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=num_workers)

    # ---- model ----
    # config is saved in the checkpoint: evaluate.py rebuilds the same model with it
    config = dict(encoder=encoder, d_model=d_model, n_heads=n_heads, d_ff=d_ff,
                  n_layers=n_layers, dropout=dropout,
                  max_len=max_words + 2)             # <sos> + words + <eos>
    model = model_from_config(config, len(word_to_index)).to(device)
    total, n_trainable = count_params(model)
    print(f"{encoder}: {total / 1e6:.1f}M parameters, {n_trainable / 1e6:.1f}M trainable, device {device}")

    criterion = nn.CrossEntropyLoss(ignore_index=0)     # pad tokens do not count
    trainable = [p for p in model.parameters() if p.requires_grad]   # frozen encoders are skipped
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    start_epoch, best_val, history = 0, float("inf"), []
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, best_val, history = ckpt["epoch"], ckpt["best_val"], ckpt["history"]
        print(f"resumed from epoch {start_epoch}")

    # ---- training loop ----
    for epoch in range(start_epoch, epochs):
        train_loss = run_epoch(model, train_loader, criterion, optimizer)
        val_loss = run_epoch(model, val_loader, criterion)
        history.append(dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss))
        print(f"epoch {epoch+1}/{epochs} | train {train_loss:.4f} | "
              f"val {val_loss:.4f} (ppl {math.exp(val_loss):.2f})")

        if val_loss < best_val:     # best model according to the val loss -> used by evaluate.py
            best_val = val_loss
            torch.save(dict(model=model.state_dict(), config=config,
                            word_to_index=word_to_index), out_dir / "best.pt")

        # everything needed to continue later (e.g. after Colab stops, or on a teammate's account)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        epoch=epoch + 1, best_val=best_val, history=history,
                        word_to_index=word_to_index), out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))


    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="vit16", choices=["vit16", "vit32", "effnet", "clip"])
    parser.add_argument("--n_caps", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_root", default="runs")
    parser.add_argument("--resume", default=None, help="path of a last.pt to continue from")
    parser.add_argument("--num_workers", type=int, default=2)
    train(**vars(parser.parse_args()))