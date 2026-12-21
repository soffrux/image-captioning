import json

import pytest
import torch
from PIL import Image

from src import evaluate, train

COLORS = {"red.jpg": (255, 0, 0), "blue.jpg": (0, 0, 255)}
CAPTIONS = {"red.jpg": "a dog runs on grass", "blue.jpg": "two men play football outside"}
TINY = dict(encoder="vit32", d_model=32, n_heads=4, d_ff=64, enc_layers=1, dec_layers=1, dropout=0.0,
            batch_size=5, lr=3e-3, min_count=1, num_workers=0)


@pytest.fixture
def data_dir(tmp_path):
    # A tiny Flickr8k: the same two images in every split
    raw = tmp_path / "raw"
    raw.mkdir()
    (tmp_path / "Images_224").mkdir()
    for name, color in COLORS.items():
        Image.new("RGB", (224, 224), color).save(tmp_path / "Images_224" / name)
    lines = [f"{name}#{i}\t{text} ." for name, text in CAPTIONS.items() for i in range(5)]
    (raw / "Flickr8k.token.txt").write_text("\n".join(lines))
    for split in ["train", "dev", "test"]:
        (raw / f"Flickr_8k.{split}Images.txt").write_text("\n".join(COLORS) + "\n")
    return tmp_path


def test_trained_model_captions_each_image_correctly(data_dir):
    out_root = data_dir / "runs"
    train.train(epochs=40, data_dir=data_dir, out_root=out_root, **TINY)
    results = evaluate.evaluate(out_root / "vit32_caps5" / "best.pt", bert=False, data_dir=data_dir, num_workers=0)
    assert results["BLEU-4"] == pytest.approx(100, abs=0.1)
    saved = json.loads((out_root / "vit32_caps5" / "predictions_test.json").read_text())
    assert {k: v["prediction"] for k, v in saved.items()} == CAPTIONS


def test_training_resumes_from_the_last_epoch(data_dir):
    out_root = data_dir / "runs"
    first = train.train(epochs=2, data_dir=data_dir, out_root=out_root, **TINY)
    resumed = train.train(epochs=4, data_dir=data_dir, out_root=out_root,
                          resume=out_root / "vit32_caps5" / "last.pt", **TINY)
    assert [h["epoch"] for h in resumed] == [1, 2, 3, 4]
    assert resumed[:2] == first
