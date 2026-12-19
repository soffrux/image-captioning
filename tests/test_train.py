import json

import pytest
import torch
from PIL import Image

from src import evaluate, models, train

COLORS = {"red.jpg": (255, 0, 0), "blue.jpg": (0, 0, 255)}
CAPTIONS = {"red.jpg": "a dog runs on grass", "blue.jpg": "two men play football outside"}


class NextIndexModel(torch.nn.Module):
    # Always predicts (current word index + 1)
    def forward(self, images, words):
        return torch.nn.functional.one_hot(words + 1, num_classes=12).float() * 100


def test_loss_compares_each_position_with_the_next_word():
    captions = torch.tensor([[4, 5, 6, 7]])
    assert train.caption_loss(NextIndexModel(), None, captions).item() == pytest.approx(0, abs=1e-4)


def test_loss_ignores_padding():
    captions = torch.tensor([[4, 5, 6, 7, models.PAD, models.PAD]])
    assert train.caption_loss(NextIndexModel(), None, captions).item() == pytest.approx(0, abs=1e-4)


def test_learning_rate_warms_up_then_decays_to_zero():
    factor = [train.lr_factor(step, warmup_steps=10, total_steps=110) for step in range(111)]
    assert factor[0] == pytest.approx(0.1)
    assert factor[9] == pytest.approx(1)
    assert factor[60] == pytest.approx(0.5)
    assert factor[110] == pytest.approx(0)


@pytest.fixture
def config(tmp_path):
    # A tiny Flickr8k: the same two images in every split
    raw = tmp_path / "raw"
    (raw / "Flicker8k_Dataset").mkdir(parents=True)
    (tmp_path / "Images_224").mkdir()
    for name, color in COLORS.items():
        Image.new("RGB", (224, 224), color).save(tmp_path / "Images_224" / name)
    lines = [f"{name}#{i}\t{text} ." for name, text in CAPTIONS.items() for i in range(5)]
    (raw / "Flickr8k.token.txt").write_text("\n".join(lines))
    for split in ["train", "dev", "test"]:
        (raw / f"Flickr_8k.{split}Images.txt").write_text("\n".join(COLORS) + "\n")
    return train.Config(run_name="tiny", data_dir=str(tmp_path), out_dir=str(tmp_path / "checkpoints"),
                        patch_size=32, d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0,
                        batch_size=5, lr=3e-3, epochs=2, num_workers=0, device="cpu")


def test_trained_model_captions_each_image_correctly(config):
    torch.manual_seed(0)
    config.epochs = 40
    train.train(config)
    result = evaluate.evaluate(train.run_dir(config) / "best.pt", split="test", device="cpu", bert_score=False)
    assert result["captions"] == CAPTIONS
    assert result["metrics"]["BLEU-4"] == pytest.approx(1, abs=1e-3)
    saved = json.loads((train.run_dir(config) / "test_results.json").read_text())
    assert saved["metrics"] == result["metrics"]


def test_training_resumes_from_the_last_epoch(config):
    first = train.train(config)
    config.epochs = 4
    resumed = train.train(config)
    assert [h["epoch"] for h in resumed] == [1, 2, 3, 4]
    assert resumed[:2] == first


def test_resuming_with_a_different_model_is_refused(config):
    train.train(config)
    config.patch_size = 16
    with pytest.raises(ValueError, match="patch_size"):
        train.train(config)


def test_training_stops_early_when_validation_stops_improving(config):
    config.lr, config.weight_decay, config.epochs, config.patience = 0.0, 0.0, 10, 2
    assert len(train.train(config)) == 3  # epoch 1 is the best, then 2 epochs without improvement


def test_checkpoint_leaves_out_the_frozen_backbone_and_still_restores():
    backbone = torch.nn.Linear(4, 4)
    backbone.feature_dim = 4
    model = torch.nn.Module()
    model.encoder = models.FrozenEncoder(backbone, 8)
    state = train.trainable_state(model)
    assert state and not any("backbone" in key for key in state)

    saved = {k: v.clone() for k, v in state.items()}
    torch.nn.init.zeros_(model.encoder.projection.weight)
    train.load_trainable_state(model, saved)
    assert torch.equal(model.encoder.projection.weight, saved["encoder.projection.weight"])
    with pytest.raises(RuntimeError, match="projection"):
        train.load_trainable_state(model, {k: v for k, v in saved.items() if "projection" not in k})
