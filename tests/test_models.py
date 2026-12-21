import pytest
import torch

from src import models

D_MODEL, VOCAB = 32, 20
SMALL = dict(d_model=D_MODEL, n_heads=4, d_ff=64, enc_layers=1, dec_layers=1, max_len=12)


@pytest.mark.parametrize("encoder, image_size, n_tokens", [
    ("vit16", 224, 196), ("vit32", 224, 49), ("effnet", 384, 144), ("clip", 224, 50)])
def test_every_encoder_gives_a_sequence_of_image_tokens(encoder, image_size, n_tokens):
    # pretrained=False: random weights, nothing is downloaded
    model = models.build_model(encoder, VOCAB, pretrained=False, **SMALL).eval()
    enc_out = model.encode(torch.randn(1, 3, image_size, image_size))
    assert enc_out.shape == (1, n_tokens, D_MODEL)
    assert model.decoder(torch.tensor([[1, 5, 6]]), enc_out).shape == (1, 3, VOCAB)


def test_decoder_cannot_see_future_words():
    model = models.build_model("vit32", VOCAB, **SMALL).eval()
    enc_out = torch.randn(1, 5, D_MODEL)
    a = model.decoder(torch.tensor([[1, 5, 6, 7, 8]]), enc_out)
    b = model.decoder(torch.tensor([[1, 5, 6, 9, 10]]), enc_out)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-5)
    assert not torch.allclose(a[:, 3:], b[:, 3:], atol=1e-5)


@pytest.mark.parametrize("encoder, image_size", [("effnet", 384), ("clip", 224)])
def test_training_never_changes_the_pretrained_backbone(encoder, image_size):
    model = models.build_model(encoder, VOCAB, pretrained=False, **SMALL).train()
    before = {k: v.clone() for k, v in model.encoder.backbone.state_dict().items()}
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0)
    model(torch.randn(2, 3, image_size, image_size), torch.tensor([[1, 5, 6]] * 2)).sum().backward()
    optimizer.step()
    # state_dict also holds the BatchNorm running statistics, which would change in train mode
    assert all(torch.equal(v, before[k]) for k, v in model.encoder.backbone.state_dict().items())
