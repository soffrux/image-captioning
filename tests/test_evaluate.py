import pytest
import torch

from src import evaluate, models


def test_bleu_matches_hand_computed_values():
    # 3 of 4 words match, 2 of 3 pairs, 1 of 2 triples, 0 of 1 quadruples (x100)
    scores = evaluate.compute_metrics({"a.jpg": "a dog runs fast"}, {"a.jpg": ["a dog runs slow"]}, bert=False)
    assert scores["BLEU-1"] == pytest.approx(100 * 3 / 4, abs=0.1)
    assert scores["BLEU-2"] == pytest.approx(100 * (3 / 4 * 2 / 3) ** (1 / 2), abs=0.1)
    assert scores["BLEU-4"] == pytest.approx(0, abs=0.1)


def test_caption_equal_to_any_reference_is_a_full_bleu_match():
    refs = {"a.jpg": ["two men play football outside", "a dog runs on the grass"]}
    scores = evaluate.compute_metrics({"a.jpg": "a dog runs on the grass"}, refs, bert=False)
    assert scores["BLEU-4"] == pytest.approx(100, abs=0.1)


def test_greedy_decode_never_outputs_special_tokens():
    word_to_index = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3, "dog": 4}
    model = models.build_model("vit32", 5, d_model=32, n_heads=4, d_ff=64, enc_layers=1, dec_layers=1).eval()
    # make the decoder always prefer the special tokens, then "dog"
    torch.nn.init.zeros_(model.decoder.output.weight)
    model.decoder.output.bias.data = torch.tensor([9.0, 9.0, -9.0, 9.0, 5.0])
    out = evaluate.greedy_decode(model, torch.randn(1, 3, 224, 224), word_to_index, max_words=4)
    assert out.tolist() == [[4] * 5]
