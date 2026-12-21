# Caption a split with a trained model and compute the metrics.
# Example: python -m src.evaluate --checkpoint runs/vit16_caps5/best.pt
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import ImageDataset, get_encoder_transforms, get_split, image_dir
from src.models import build_model

device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def greedy_decode(model, images, word_to_index, max_words):
    # Generates captions word by word: at each step the most probable next word is
    # appended to the sequence and the decoder is run again on the longer sequence.
    sos, eos = word_to_index["<sos>"], word_to_index["<eos>"]
    never = [word_to_index[w] for w in ("<pad>", "<sos>", "<unk>")]   # never useful in a caption
    enc_out = model.encode(images)                       # the image is encoded only once

    seq = torch.full((images.size(0), 1), sos, device=images.device)
    finished = torch.zeros(images.size(0), dtype=torch.bool, device=images.device)

    for _ in range(max_words + 1):                       # up to max_words words + <eos>
        logits = model.decoder(seq, enc_out)[:, -1]      # scores for the next word only
        logits[:, never] = float("-inf")
        next_word = logits.argmax(dim=-1)
        next_word[finished] = 0                          # captions already ended get <pad>
        seq = torch.cat([seq, next_word.unsqueeze(1)], dim=1)
        finished |= next_word == eos
        if finished.all():
            break

    return seq[:, 1:]                                    # drop <sos>


def to_text(indices, index_to_word):
    # token ids -> string, stopping at <eos>
    words = []
    for i in indices.tolist():
        w = index_to_word[i]
        if w == "<eos>":
            break
        if w not in ("<pad>", "<sos>"):
            words.append(w)
    return " ".join(words)


def compute_metrics(predictions, references, bert=True):
    # predictions: {filename: "caption"}, references: {filename: ["ref 1", ..., "ref 5"]}
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider

    res = {k: [v] for k, v in predictions.items()}   # one hypothesis per image
    gts = {k: references[k] for k in predictions}    # all the references of that image

    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)

    results = {f"BLEU-{n}": bleu[n - 1] for n in range(1, 5)}
    results["CIDEr"] = cider

    if bert:
        from bert_score import score
        names = list(predictions)
        _, _, f1 = score([predictions[k] for k in names], [references[k] for k in names],
                         lang="en", device=device)   # with several references: best one is used
        results["BERTScore"] = f1.mean().item()

    return {k: 100 * v for k, v in results.items()}  # reported as x100, as in the papers


def evaluate(checkpoint, split="test", batch_size=64, bert=True, data_dir="data", num_workers=2):
    # ---- rebuild the model saved by train.py ----
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config, word_to_index = ckpt["config"], ckpt["word_to_index"]
    index_to_word = {i: w for w, i in word_to_index.items()}

    model = build_model(vocab_size=len(word_to_index), pretrained=False, **config)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()                  # eval(): dropout off

    # ---- data: same preprocessing as in training, no augmentation ----
    encoder = config["encoder"]
    _, eval_tf = get_encoder_transforms(encoder)
    split_data = get_split(Path(data_dir) / "raw")[split]
    # one sample = one image: we generate a single caption per image
    images = ImageDataset(split_data, image_dir(data_dir, encoder), eval_tf)
    loader = DataLoader(images, batch_size, shuffle=False, num_workers=num_workers)

    # ---- generate one caption per image ----
    max_words = config["max_len"] - 2
    predictions = {}
    for images, names in loader:
        out = greedy_decode(model, images.to(device), word_to_index, max_words)
        for name, ids in zip(names, out):
            predictions[name] = to_text(ids, index_to_word)

    # references: all the captions of each image, as strings
    references = {name: [" ".join(c) for c in caps] for name, caps in split_data.items()}

    results = compute_metrics(predictions, references, bert)
    for k, v in results.items():
        print(f"{k:10s} {v:6.2f}")

    # saved next to the checkpoint: the predictions are useful for qualitative examples
    out_dir = Path(checkpoint).parent
    (out_dir / f"results_{split}.json").write_text(json.dumps(results, indent=2))
    (out_dir / f"predictions_{split}.json").write_text(json.dumps(
        {k: dict(prediction=predictions[k], references=references[k]) for k in predictions},
        indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--no_bert", dest="bert", action="store_false", help="skip BERT-Score")
    evaluate(**vars(parser.parse_args()))
