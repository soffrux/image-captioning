import torch
import torch.nn as nn

from src.transformer import DecoderBlock, EncoderBlock, causal_mask

# Indices of the special tokens, in the order used by build_vocab in dataset.py
PAD, SOS, EOS, UNK = 0, 1, 2, 3


def init_weights(module):
    # Small normal initialization, standard for Transformers (the PyTorch default for embeddings is too large)
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


class ViTEncoder(nn.Module):
    # Vision Transformer: cut the image into patches, then let the patches attend to each other.
    # [B, 3, 224, 224] -> [B, n_patches, d_model]   (196 patches of 16x16, or 49 patches of 32x32)

    def __init__(self, image_size=224, patch_size=16, d_model=256, n_heads=4, n_layers=4,
                 d_ff=1024, dropout=0.1):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size {image_size} is not divisible by patch_size {patch_size}")
        n_patches = (image_size // patch_size) ** 2

        # A convolution with stride = kernel size applies the same linear layer to each patch
        self.patch_embedding = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)
        # Attention has no notion of order, so each patch position gets a learned vector
        self.position_embedding = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)  # the blocks are pre-norm, so the last output needs a norm
        self.apply(init_weights)

    def forward(self, images):
        x = self.patch_embedding(images)        # [B, d_model, 14, 14]
        x = x.flatten(2).transpose(1, 2)        # [B, 196, d_model]
        x = self.dropout(x + self.position_embedding)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class CaptionDecoder(nn.Module):
    # Autoregressive decoder: at each position, predict the next word from the previous
    # words (masked self-attention) and the image (cross-attention).
    # [B, L] word indices + [B, N, d_model] image features -> [B, L, vocab_size] scores

    def __init__(self, vocab_size, d_model=256, n_heads=4, n_layers=4, d_ff=1024,
                 max_len=27, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.word_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)
        self.apply(init_weights)

    def forward(self, words, enc_out):
        L = words.shape[1]
        if L > self.max_len:
            raise ValueError(f"caption length {L} is larger than max_len {self.max_len}")

        positions = torch.arange(L, device=words.device)
        x = self.dropout(self.word_embedding(words) + self.position_embedding(positions))
        # No padding mask needed: <pad> comes only after <eos>, so the causal mask already
        # hides it from real words, and the loss ignores the <pad> positions.
        mask = causal_mask(L, words.device)
        for block in self.blocks:
            x = block(x, enc_out, mask)
        return self.output(self.norm(x))


# ---------- frozen pretrained encoders (baselines) ----------

class EfficientNetBackbone(nn.Module):
    # EfficientNetV2-S without its classifier: [B, 3, 384, 384] -> [B, 144, 1280] (12x12 regions)
    feature_dim = 1280

    def __init__(self, efficientnet):
        super().__init__()
        self.features = efficientnet.features

    def forward(self, images):
        return self.features(images).flatten(2).transpose(1, 2)


class CLIPBackbone(nn.Module):
    # CLIP image encoder (no text encoder): [B, 3, 224, 224] -> [B, 49, 768] for ViT-B/32.
    # CLIP's own forward returns only the [CLS] token. Cross-attention needs one vector per
    # patch, so we repeat its steps here and keep the patch tokens instead.

    def __init__(self, visual):
        super().__init__()
        self.visual = visual
        self.feature_dim = visual.class_embedding.shape[0]

    def forward(self, images):
        v = self.visual
        x = v.conv1(images).flatten(2).transpose(1, 2)              # [B, 49, 768]
        cls = v.class_embedding.expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding     # [B, 50, 768]
        x = v.ln_pre(x)
        x = v.transformer(x.transpose(0, 1)).transpose(0, 1)        # CLIP uses [L, B, D] inside
        return v.ln_post(x[:, 1:])                                  # drop [CLS]


class FrozenEncoder(nn.Module):
    # Pretrained backbone that is never updated + a trainable projection to d_model

    def __init__(self, backbone, d_model):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.projection = nn.Linear(backbone.feature_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.train(self.training)

    def train(self, mode=True):
        # Keep the backbone in eval mode: BatchNorm would otherwise update its running
        # statistics during training, even with frozen weights
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(images)
        return self.norm(self.projection(features))


# ---------- full model ----------

class Captioner(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, images, words):
        # Training (teacher forcing): the decoder receives the true previous words
        return self.decoder(words, self.encoder(images))

    @torch.no_grad()
    def generate(self, images, max_words=25):
        # Greedy decoding: start from <sos>, add the most likely next word until <eos>.
        # Returns one list of word indices per image, without special tokens.
        enc_out = self.encoder(images)  # computed once, reused at every step
        words = torch.full((images.shape[0], 1), SOS, device=images.device)
        finished = torch.zeros(images.shape[0], dtype=torch.bool, device=images.device)

        for _ in range(max_words):
            scores = self.decoder(words, enc_out)[:, -1]            # scores for the next word
            scores[:, [PAD, SOS, UNK]] = float("-inf")              # never useful in a caption
            next_word = scores.argmax(dim=-1)
            next_word = next_word.masked_fill(finished, PAD)        # finished captions are padded
            finished = finished | (next_word == EOS)
            words = torch.cat([words, next_word.unsqueeze(1)], dim=1)
            if finished.all():
                break

        return [[w for w in row if w not in (PAD, EOS)] for row in words[:, 1:].tolist()]


def build_captioner(encoder_name, vocab_size, patch_size=16, d_model=256, n_heads=4, n_layers=4,
                    d_ff=1024, dropout=0.1, max_len=27):
    # encoder_name: "vit" (ours, from scratch), "efficientnet" or "clip" (frozen baselines)
    if encoder_name == "vit":
        encoder = ViTEncoder(224, patch_size, d_model, n_heads, n_layers, d_ff, dropout)
    elif encoder_name == "efficientnet":
        from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s
        backbone = EfficientNetBackbone(efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT))
        encoder = FrozenEncoder(backbone, d_model)
    elif encoder_name == "clip":
        import clip
        if not hasattr(torch.jit, "load"):
            # Removed in PyTorch 2.16, but the CLIP package still needs it to read its weights
            torch.jit.load = torch.jit._serialization.load
        model, _ = clip.load("ViT-B/32", device="cpu")  # on CPU the weights are float32
        encoder = FrozenEncoder(CLIPBackbone(model.visual), d_model)  # the text encoder is dropped
    else:
        raise ValueError(f"unknown encoder: {encoder_name}")

    decoder = CaptionDecoder(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout)
    return Captioner(encoder, decoder)
