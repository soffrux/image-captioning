# Caption a split with a trained model and compute the metrics.
# Example: python -m src.evaluate --checkpoint runs/vit16_caps5/best.pt
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import ImageDataset, get_encoder_transforms, get_split, image_dir
from src.train import model_from_config

device = "cuda" if torch.cuda.is_available() else "cpu"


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

    model = model_from_config(config, len(word_to_index))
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
        # greedy decoding, see Captioner.generate in models.py (returns the words without special tokens)
        for name, ids in zip(names, model.generate(images.to(device), max_words)):
            predictions[name] = " ".join(index_to_word[i] for i in ids)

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
