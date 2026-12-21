import pytest

from src import evaluate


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



def test_bert_score_is_called_in_english_with_every_reference(monkeypatch):
    # bert_score is replaced by a fake, so no model is downloaded
    import bert_score
    import torch
    calls = {}

    def fake_score(cands, refs, **kwargs):
        calls.update(cands=cands, refs=refs, **kwargs)
        return None, None, torch.tensor([0.5] * len(cands))

    monkeypatch.setattr(bert_score, "score", fake_score)
    refs = {"a.jpg": ["a dog runs", "a dog is running"]}
    scores = evaluate.compute_metrics({"a.jpg": "a dog runs"}, refs, bert=True)
    assert calls["lang"] == "en"
    assert calls["cands"] == ["a dog runs"] and calls["refs"] == [refs["a.jpg"]]
    assert scores["BERTScore"] == pytest.approx(50)
