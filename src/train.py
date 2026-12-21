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


# Builds the caption model according to the config. 
# The config is saved in the checkpoint so that evaluate.py can rebuild the same model.
def model_from_config(config, vocab_size):
    # "vit16" / "vit32": our ViT with 16x16 / 32x32 patches. "effnet" / "clip": frozen pretrained encoders.
    name = {"vit16": "vit", "vit32": "vit", "effnet": "efficientnet", "clip": "clip"}[config["encoder"]]
    patch_size = 32 if config["encoder"] == "vit32" else 16
    return build_captioner(name, vocab_size, patch_size, config["d_model"], config["n_heads"], config["n_layers"], config["d_ff"], config["dropout"], config["max_len"])


# Count the total and trainable parameters of a model. 
# Returns (total, trainable).
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# One pass over the data. 
# With an optimizer we train, without it we only evaluate.
# Returns the average loss per token.
def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_tokens = 0.0, 0

    for images, captions, _ in loader:
        images, captions = images.to(device), captions.to(device)

        # teacher forcing: the model sees the caption up to word t and must predict word t+1
        # this alows the model to learn to predict the next word given the previous correct ones
        inp, tgt = captions[:, :-1], captions[:, 1:]

        # compute the loss and update the model if training
        with torch.set_grad_enabled(training):
            logits = model(images, inp)    
            # logits: (batch, seq_len, vocab_size) -> CrossEntropyLoss expects (batch * seq_len, vocab_size)                          
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))

        # backpropagation and gradient clipping to avoid exploding gradients
        if training:
            optimizer.zero_grad()
            loss.backward()
            # Here we clip the gradients to avoid exploding gradients, which can destabilize training.
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Here we calculate the number of real (non-pad) target tokens in the batch. 
        # This is important for computing the average loss per token.
        # We want to ignore the padding tokens when calculating the loss.
        n = (tgt != 0).sum().item()      
        total_loss += loss.item() * n
        total_tokens += n

    return total_loss / total_tokens



# Here we train a captioning model. 
# We save the best model according to the validation loss, and also save the last model so we can resume training later if needed.
def train(encoder, n_caps=5, epochs=30, batch_size=64, lr=3e-4,
          d_model=256, n_heads=4, d_ff=1024, n_layers=4, dropout=0.1,
          max_words=25, min_count=5, data_dir="data", out_root="runs",
          resume=None, num_workers=2):


    # encoder can be any of "vit16", "vit32", "effnet", "clip".
    # n_caps is the number of captions per image to use for training.
    # epochs is the number of training epochs.
    # batch_size is the number of images per batch.
    # lr is the learning rate.
    # d_model is the dimension of the model.
    # n_heads is the number of attention heads.
    # d_ff is the dimension of the feedforward network.
    # n_layers is the number of transformer layers.
    # dropout is the dropout rate.
    # max_words is the maximum number of words per caption.
    # min_count is the minimum number of occurrences of a word to be included in the vocabulary



    # Set the random seed for reproducibility.
    torch.manual_seed(0)

    out_dir = Path(out_root) / f"{encoder}_caps{n_caps}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Get the training and validation data splits. 
    # If resuming from a checkpoint, load the vocabulary from the checkpoint; 
    # otherwise, build a new vocabulary from the training data.
    data = get_split(Path(data_dir) / "raw")
    ckpt = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    if ckpt:
        word_to_index = ckpt["word_to_index"]               
    else:
        _, word_to_index, _ = build_vocab(count_words(data["train"]), min_count)


    # Here we prepare the datasets and data loaders for training and validation.
    # each encoder gets the preprocessing it expects (the pretrained ones: original images, centre crop)
    train_tf, eval_tf = get_encoder_transforms(encoder)
    images = image_dir(data_dir, encoder)


    #Here we create the training and validation datasets and data loaders.
    # train: n_caps captions per image
    train_ds = CaptionDataset(data["train"], word_to_index, images, train_tf, n_caps, max_words)

    # val_ds always uses 5 captions per image, 
    # so that the validation loss is comparable between runs that use a different n_caps.
    val_ds = CaptionDataset(data["val"], word_to_index, images, eval_tf, 5, max_words)

    # Train Loader shuffles the data and drops the last incomplete batch, 
    train_loader = DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, collate_fn=collate_fn, num_workers=num_workers)

    # Validation Loader does not shuffle the data and does not drop the last incomplete batch,
    val_loader = DataLoader(val_ds, batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)

    # MODEL!!



    # config is saved in the checkpoint: evaluate.py rebuilds the same model with it
    # <sos> + words + <eos>
    config = dict(encoder=encoder, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers, dropout=dropout, max_len=max_words + 2)
    
    # Model is built according to the config and moved to the appropriate device (CPU or GPU).
    model = model_from_config(config, len(word_to_index)).to(device)

    # total is the total number of parameters in the model, 
    # and n_trainable is the number of trainable parameters (those that require gradients).
    total, n_trainable = count_params(model)
    print(f"{encoder}: {total / 1e6:.1f}M parameters, {n_trainable / 1e6:.1f}M trainable, device {device}")


    #Here we define the loss function and the optimizer for training.
    # CrossEntropyLoss is used for multi-class classification problems,
    # and we ignore the padding tokens (index 0) when calculating the loss.
    criterion = nn.CrossEntropyLoss(ignore_index=0)     # pad tokens do not count

    # We create an AdamW optimizer that only updates the trainable parameters of the model.
    trainable = [p for p in model.parameters() if p.requires_grad]   # frozen encoders are skipped
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)


     #If resuming from a checkpoint, 
     # we load the model and optimizer states, as well as the starting epoch, best validation loss, and training history.
    start_epoch, best_val, history = 0, float("inf"), []
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, best_val, history = ckpt["epoch"], ckpt["best_val"], ckpt["history"]
        print(f"resumed from epoch {start_epoch}")

    #TRAINING LOOP!!!
    # Here we train the model for the specified number of epochs.
    for epoch in range(start_epoch, epochs):

        #train the model for one epoch and evaluate it on the validation set.

        #train loss is computed by running the model on the training data and calculating the average loss per token.
        train_loss = run_epoch(model, train_loader, criterion, optimizer)

        #val loss is computed by running the model on the validation data and calculating the average loss per token.
        val_loss = run_epoch(model, val_loader, criterion)

        #Here we save the training history, which includes the epoch number, training loss, and validation loss for each epoch.
        history.append(dict(epoch=epoch + 1, train_loss=train_loss, val_loss=val_loss))
        print(f"epoch {epoch+1}/{epochs} | train {train_loss:.4f} | " f"val {val_loss:.4f} (ppl {math.exp(val_loss):.2f})")


        #Here we save the best model according to the validation loss.
        if val_loss < best_val:
            best_val = val_loss
            # Here we save the model state, config, and vocabulary mapping to a file called best.pt in the output directory.
            torch.save(dict(model=model.state_dict(), config=config, word_to_index=word_to_index), out_dir / "best.pt")

        # everything needed to continue later
        # here we save a file called last.pt that contains the model state, optimizer state, current epoch, best validation loss, training history, and vocabulary mapping.
        # just in case we want to resume training later.
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), 
            epoch=epoch + 1, best_val=best_val, history=history,
            word_to_index=word_to_index), out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))


    return history


# Here we define the command-line interface for training the captioning model.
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