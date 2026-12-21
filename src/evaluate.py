import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset import ImageDataset, get_encoder_transforms, get_split, image_dir
from src.train import model_from_config
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider

device = "cuda" if torch.cuda.is_available() else "cpu"


#Here we compute the metrics for the predictions and references. 
# We use BLEU, CIDEr, and optionally BERT-Score.

# BLEU and CIDEr are computed using the pycocoevalcap library,
# while BERT-Score is computed using the bert_score library. 


def compute_metrics(predictions, references, bert=True):

    # Here we prepare the predictions and references for metric computation.
    # The predictions are structured as a dictionary where each key is an image identifier and the value

    # res is a dictionary where each key is an image identifier and the value is a list containing the predicted caption for that image.
    res = {k: [v] for k, v in predictions.items()}   

    # gts is a dictionary where each key is an image identifier and the value is a list of reference captions for that image.
    gts = {k: references[k] for k in predictions}  

    # The BLEU score is computed for n-grams from 1 to 4, and the CIDEr score is computed as well.
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, _ = Cider().compute_score(gts, res)

    # Results are stored in a dictionary where the keys are the metric names and the values are the corresponding scores.
    results = {f"BLEU-{n}": bleu[n - 1] for n in range(1, 5)}
    results["CIDEr"] = cider

    # The BERT-Score is computed by comparing the predicted captions with the reference captions for each image.
    if bert:
        from bert_score import score
        names = list(predictions)
        _, _, f1 = score([predictions[k] for k in names], [references[k] for k in names], lang="en", device=device)   # with several references: best one is used
        results["BERTScore"] = f1.mean().item()

    return {k: 100 * v for k, v in results.items()}  # reported as x100, as in the papers




# Here we evaluate the model on a specified data split (train, val, or test) using the provided checkpoint.
def evaluate(checkpoint, split="test", batch_size=64, bert=True, data_dir="data", num_workers=2):

    # checkpoint is loaded from the specified path, and the model configuration and word-to-index mapping are extracted from it.
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config, word_to_index = ckpt["config"], ckpt["word_to_index"]

    # index_to_word is created as the inverse mapping of word_to_index, allowing us to convert indices back to words.
    index_to_word = {i: w for w, i in word_to_index.items()}

    #model is instantiated from the configuration and loaded with the state dictionary from the checkpoint. T
    # he model is then moved to the appropriate device (CPU or GPU) and set to evaluation mode (dropout is turned off).
    model = model_from_config(config, len(word_to_index))
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()  

    # DataLoader is created for the specified data split, using the appropriate image transformations based on the encoder type.
    encoder = config["encoder"]
    _, eval_tf = get_encoder_transforms(encoder)

    # The data for the specified split is loaded using the get_split function, which retrieves the raw data from the specified data directory.
    split_data = get_split(Path(data_dir) / "raw")[split]


    # Here we create an ImageDataset instance for the specified split, applying the appropriate image transformations.
    images = ImageDataset(split_data, image_dir(data_dir, encoder), eval_tf)
    loader = DataLoader(images, batch_size, shuffle=False, num_workers=num_workers)

    # GENERATION TIME
    # Here we generate captions for the images in the specified split using the trained model.
    # The maximum number of words in the generated captions is determined by the configuration, 
    # and predictions are stored in a dictionary where each key is an image identifier and the value is the generated caption.
    max_words = config["max_len"] - 2
    predictions = {}


    for images, names in loader:
        # Here we generate captions for the images in the current batch using the model's generate method.
        for name, ids in zip(names, model.generate(images.to(device), max_words)): predictions[name] = " ".join(index_to_word[i] for i in ids)

    # Here the reference captions are collected from the split data.
    # We do this because the evaluation metrics require both the predicted captions and the reference captions for each image.
    references = {name: [" ".join(c) for c in caps] for name, caps in split_data.items()}


    #results are computed using the compute_metrics function,
    #  which calculates BLEU, CIDEr, and optionally BERT-Score for the generated predictions against the reference captions.
    results = compute_metrics(predictions, references, bert)
    for k, v in results.items():
        print(f"{k:10s} {v:6.2f}")

    # New checkpoint directory is created to store the evaluation results and predictions in JSON format.
    out_dir = Path(checkpoint).parent
    (out_dir / f"results_{split}.json").write_text(json.dumps(results, indent=2))
    (out_dir / f"predictions_{split}.json").write_text(json.dumps(
        {k: dict(prediction=predictions[k], references=references[k]) for k in predictions},
        indent=2))
    return results



# Script entry point for evaluating the model using command-line arguments.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--no_bert", dest="bert", action="store_false", help="skip BERT-Score")
    evaluate(**vars(parser.parse_args()))
