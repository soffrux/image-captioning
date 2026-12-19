# Caption a split with a trained model and compute the metrics.
# Example: python -m src.evaluate --checkpoint checkpoints/vit16/best.pt
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import ImageDataset, get_encoder_transforms, get_split
from src.train import image_dir, load_trainable_state, model_from_config, pick_device


def check_same_images(predictions, references):
    if predictions.keys() != references.keys():
        raise ValueError("predictions and references must have the same images")


def bleu_and_cider(predictions, references):
    # predictions: {filename: tokens}, references: {filename: list of tokens}
    # Both sides use the same cleaning (lowercase, no punctuation), so the words are comparable
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    check_same_images(predictions, references)
    refs = {name: [" ".join(c) for c in caps] for name, caps in references.items()}
    preds = {name: [" ".join(predictions[name])] for name in refs}

    bleu, _ = Bleu(4).compute_score(refs, preds, verbose=0)
    cider, _ = Cider().compute_score(refs, preds)
    scores = {f"BLEU-{n}": float(score) for n, score in enumerate(bleu, start=1)}
    return {**scores, "CIDEr": float(cider)}


def bert_f1(predictions, references, device=None, model_type=None):
    # Mean BERT-Score F1. For each image, bert_score keeps the best matching reference.
    from bert_score import score
    check_same_images(predictions, references)
    names = list(references)
    _, _, f1 = score([" ".join(predictions[n]) for n in names],
                     [[" ".join(c) for c in references[n]] for n in names],
                     lang="en", model_type=model_type, device=device)
    return f1.mean().item()


def generate_captions(model, loader, vocabulary, device, max_words=25):
    # Return {filename: list of words}
    model.eval()
    captions = {}
    for images, names in tqdm(loader, desc="captioning", leave=False):
        for name, indices in zip(names, model.generate(images.to(device), max_words)):
            captions[name] = [vocabulary[i] for i in indices]
    return captions


def evaluate(checkpoint_path, split="test", data_dir=None, device="auto", batch_size=64, bert_score=True):
    device = pick_device(device)
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config, vocabulary = checkpoint["config"], checkpoint["vocabulary"]
    data_dir = data_dir or config["data_dir"]

    model = model_from_config(config, len(vocabulary))
    load_trainable_state(model, checkpoint["model"])
    model.to(device)

    references = get_split(Path(data_dir) / "raw")[split]
    images = ImageDataset(references, image_dir(data_dir, config["encoder"]),
                          get_encoder_transforms(config["encoder"])[1])
    captions = generate_captions(model, DataLoader(images, batch_size=batch_size), vocabulary, device,
                                 config["max_len"])

    metrics = bleu_and_cider(captions, references)
    if bert_score:
        metrics = {**metrics, "BERT-Score": bert_f1(captions, references, device)}

    result = {"split": split, "config": config, "metrics": metrics,
              "captions": {name: " ".join(words) for name, words in captions.items()}}
    (checkpoint_path.parent / f"{split}_results.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data_dir", default=None, help="default: the folder used for training")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    for name, value in evaluate(args.checkpoint, args.split, args.data_dir, args.device)["metrics"].items():
        print(f"{name}: {value:.4f}")
