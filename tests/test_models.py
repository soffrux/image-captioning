from pathlib import Path

import pytest
import torch

from src import models

D_MODEL, VOCAB = 32, 20


def make_vit(patch_size=16):
    return models.ViTEncoder(patch_size=patch_size, d_model=D_MODEL, n_heads=4, n_layers=2, d_ff=64)


def make_decoder(max_len=12):
    return models.CaptionDecoder(VOCAB, d_model=D_MODEL, n_heads=4, n_layers=2, d_ff=64, max_len=max_len)


@pytest.mark.parametrize("patch_size, n_patches", [(16, 196), (32, 49)])
def test_vit_returns_one_feature_vector_per_patch(patch_size, n_patches):
    out = make_vit(patch_size)(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, n_patches, D_MODEL)


def test_vit_output_depends_on_where_the_patches_are():
    # Without position embeddings, swapping two patches would only swap the two outputs
    vit = make_vit().eval()
    image = torch.randn(1, 3, 224, 224)
    swapped = image.clone()
    swapped[..., :16, :16], swapped[..., :16, 16:32] = image[..., :16, 16:32], image[..., :16, :16]
    a, b = vit(image), vit(swapped)
    assert not torch.allclose(a[:, 0], b[:, 1], atol=1e-4)


def test_vit_rejects_image_size_not_divisible_by_patch_size():
    with pytest.raises(ValueError, match="patch_size"):
        models.ViTEncoder(image_size=224, patch_size=15, d_model=D_MODEL, n_heads=4, n_layers=1, d_ff=64)


def test_decoder_returns_vocabulary_scores_for_every_word():
    out = make_decoder()(torch.randint(4, VOCAB, (2, 7)), torch.randn(2, 5, D_MODEL))
    assert out.shape == (2, 7, VOCAB)


def test_decoder_cannot_see_future_words():
    dec = make_decoder().eval()
    enc_out = torch.randn(1, 5, D_MODEL)
    words = torch.tensor([[1, 5, 6, 7, 8]])
    changed = torch.tensor([[1, 5, 6, 9, 10]])
    a, b = dec(words, enc_out), dec(changed, enc_out)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-5)
    assert not torch.allclose(a[:, 3:], b[:, 3:], atol=1e-5)


def test_decoder_uses_the_image_features():
    dec = make_decoder().eval()
    words = torch.tensor([[1, 5, 6]])
    a, b = dec(words, torch.randn(1, 5, D_MODEL)), dec(words, torch.randn(1, 5, D_MODEL))
    assert not torch.allclose(a, b, atol=1e-4)


def test_decoder_rejects_captions_longer_than_max_len():
    with pytest.raises(ValueError, match="max_len"):
        make_decoder(max_len=4)(torch.ones(1, 5, dtype=torch.long), torch.randn(1, 5, D_MODEL))


# ---------- frozen pretrained encoders (random weights here, so nothing is downloaded) ----------

def make_efficientnet():
    from torchvision.models import efficientnet_v2_s
    return models.FrozenEncoder(models.EfficientNetBackbone(efficientnet_v2_s(weights=None)), D_MODEL)


def make_clip():
    clip_model = pytest.importorskip("clip.model")
    visual = clip_model.VisionTransformer(input_resolution=224, patch_size=32, width=64, layers=1,
                                          heads=2, output_dim=16)
    return models.FrozenEncoder(models.CLIPBackbone(visual), D_MODEL)


@pytest.mark.parametrize("make, image_size, n_features", [(make_efficientnet, 384, 144), (make_clip, 224, 49)])
def test_pretrained_encoder_returns_one_vector_per_region(make, image_size, n_features):
    out = make()(torch.randn(2, 3, image_size, image_size))
    assert out.shape == (2, n_features, D_MODEL)


@pytest.mark.parametrize("make, image_size", [(make_efficientnet, 384), (make_clip, 224)])
def test_training_step_never_changes_the_pretrained_backbone(make, image_size):
    encoder = make().train()
    before = {k: v.clone() for k, v in encoder.backbone.state_dict().items()}
    projection_before = encoder.projection.weight.clone()
    optimizer = torch.optim.SGD(encoder.parameters(), lr=1.0)
    encoder(torch.randn(2, 3, image_size, image_size)).pow(2).sum().backward()
    optimizer.step()
    # state_dict also holds the BatchNorm running statistics, which change in train mode
    assert all(torch.equal(v, before[k]) for k, v in encoder.backbone.state_dict().items())
    assert not torch.equal(encoder.projection.weight, projection_before)


@pytest.mark.skipif(not Path("~/.cache/clip/ViT-B-32.pt").expanduser().exists(),
                    reason="the CLIP weights (350 MB) are not downloaded")
def test_real_clip_weights_load_with_the_installed_pytorch():
    model = models.build_captioner("clip", VOCAB, d_model=D_MODEL, n_heads=4, n_layers=1, d_ff=64)
    assert model.encoder(torch.randn(1, 3, 224, 224)).shape == (1, 49, D_MODEL)


# ---------- captioner ----------

def make_captioner():
    return models.Captioner(make_vit(patch_size=32), make_decoder()).eval()


def rig_scores(model, scores):
    # Make the decoder ignore its input and always give these scores
    torch.nn.init.zeros_(model.decoder.output.weight)
    torch.nn.init.zeros_(model.decoder.output.bias)
    for index, score in scores.items():
        model.decoder.output.bias.data[index] = score


def test_generate_stops_at_eos():
    model = make_captioner()
    rig_scores(model, {models.EOS: 5.0})
    assert model.generate(torch.randn(2, 3, 224, 224), max_words=6) == [[], []]


def test_generate_stops_at_max_words_and_never_outputs_special_tokens():
    model = make_captioner()
    rig_scores(model, {models.PAD: 9.0, models.SOS: 9.0, models.UNK: 9.0, 7: 5.0})
    assert model.generate(torch.randn(1, 3, 224, 224), max_words=6) == [[7] * 6]


def test_generate_picks_the_best_next_word_given_the_previous_ones():
    torch.manual_seed(0)
    model = make_captioner()
    model.decoder.output.bias.data[models.EOS] = -100.0  # never stop early
    torch.nn.init.normal_(model.decoder.output.weight, std=1.0)
    images = torch.randn(1, 3, 224, 224)
    words = model.generate(images, max_words=6)[0]
    scores = model(images, torch.tensor([[models.SOS] + words[:-1]]))[0]
    scores[:, [models.PAD, models.SOS, models.UNK]] = float("-inf")
    assert len(words) == 6 and len(set(words)) > 1
    assert scores.argmax(-1).tolist() == words


def test_build_captioner_rejects_unknown_encoder():
    with pytest.raises(ValueError, match="resnet"):
        models.build_captioner("resnet", VOCAB)


def test_build_captioner_uses_the_requested_patch_size():
    model = models.build_captioner("vit", VOCAB, patch_size=32, d_model=D_MODEL, n_heads=4, n_layers=1, d_ff=64)
    assert model.encoder(torch.randn(1, 3, 224, 224)).shape == (1, 49, D_MODEL)
