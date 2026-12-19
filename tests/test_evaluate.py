import pytest

from src import evaluate


def test_bleu_matches_hand_computed_values():
    # 3 of 4 words match, 2 of 3 pairs, 1 of 2 triples, 0 of 1 quadruples
    scores = evaluate.bleu_and_cider({"a.jpg": "a dog runs fast".split()},
                                     {"a.jpg": ["a dog runs slow".split()]})
    assert scores["BLEU-1"] == pytest.approx(3 / 4, abs=1e-3)
    assert scores["BLEU-2"] == pytest.approx((3 / 4 * 2 / 3) ** (1 / 2), abs=1e-3)
    assert scores["BLEU-3"] == pytest.approx((3 / 4 * 2 / 3 * 1 / 2) ** (1 / 3), abs=1e-3)
    assert scores["BLEU-4"] == pytest.approx(0, abs=1e-3)


def test_caption_equal_to_any_reference_is_a_full_bleu_match():
    refs = {"a.jpg": ["two men play football outside".split(), "a dog runs on the grass".split()]}
    scores = evaluate.bleu_and_cider({"a.jpg": "a dog runs on the grass".split()}, refs)
    assert scores["BLEU-4"] == pytest.approx(1, abs=1e-3)


def test_cider_is_maximal_for_perfect_captions_and_zero_for_swapped_ones():
    refs = {"a.jpg": ["a dog runs on grass".split()], "b.jpg": ["two men play football outside".split()]}
    perfect = {name: caps[0] for name, caps in refs.items()}
    swapped = {"a.jpg": perfect["b.jpg"], "b.jpg": perfect["a.jpg"]}
    assert evaluate.bleu_and_cider(perfect, refs)["CIDEr"] == pytest.approx(10, abs=1e-3)
    assert evaluate.bleu_and_cider(swapped, refs)["CIDEr"] == pytest.approx(0, abs=1e-3)


def test_metrics_refuse_missing_captions():
    with pytest.raises(ValueError, match="same images"):
        evaluate.bleu_and_cider({"a.jpg": ["dog"]}, {"a.jpg": [["dog"]], "b.jpg": [["cat"]]})
