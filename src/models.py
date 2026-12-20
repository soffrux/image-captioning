import torch
import torch.nn as nn

from transformer import EncoderBlock, DecoderBlock, causal_mask
from dataset import IMAGENET_MEAN, IMAGENET_STD, CLIP_MEAN, CLIP_STD


NORM_STATS = {
    "vit": ((0.5,) * 3, (0.5,) * 3),      # ViT trained from scratch (any choice works)
    "effnet": (IMAGENET_MEAN, IMAGENET_STD),
    "clip": (CLIP_MEAN, CLIP_STD),
}


# ----------------------------------------------------------------------------
# Image encoders. All of them return a sequence of patch features [B, N, d_model]
# that the decoder reads through cross-attention.
# ----------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    # Cuts the image into non-overlapping patches and projects each one to d_model.
    # A conv with kernel = stride = patch_size does exactly this.

    def __init__(self, img_size=224, patch_size=16, in_channels=3, d_model=256):
        super().__init__()
        assert img_size % patch_size == 0
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                    # [B, D, H/p, W/p]
        return x.flatten(2).transpose(1, 2)  # [B, N, D]


class ViTEncoder(nn.Module):
    # Vision Transformer trained from scratch. No CLS token: the decoder attends
    # to all the patch tokens, so a CLS token would not be used.

    def __init__(self, img_size=224, patch_size=16, d_model=256, n_heads=4,
                 d_ff=1024, n_layers=4, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, d_model)
        n = self.patch_embed.n_patches

        self.pos_embeddings = nn.Parameter(torch.zeros(1, n, d_model))
        nn.init.trunc_normal_(self.pos_embeddings, std=0.02)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            EncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)   # final norm (needed with pre-LN blocks)

    def forward(self, images):
        x = self.patch_embed(images)
        x = self.dropout(x + self.pos_embeddings)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class EfficientNetEncoder(nn.Module):
    # Frozen pretrained EfficientNetV2-S (torchvision). Its feature map [B, 1280, h, w]
    # is flattened into h*w tokens. Only proj / pos_embeddings / norm are trained.
    # 224x224 input -> 7x7 = 49 tokens (384x384 -> 12x12 = 144 tokens).

    def __init__(self, d_model=256, num_tokens=49, dropout=0.1, pretrained=True):
        super().__init__()
        from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_v2_s(weights=weights).features
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.proj = nn.Linear(1280, d_model)   # 1280 = EfficientNetV2-S output channels
        self.pos_embeddings = nn.Parameter(torch.zeros(1, num_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embeddings, std=0.02)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def train(self, mode=True):
        # model.train() must NOT put the frozen backbone in train mode: its BatchNorm
        # layers would keep updating their running statistics.
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            f = self.backbone(images)                 # [B, 1280, h, w]
        x = f.flatten(2).transpose(1, 2)              # [B, h*w, 1280]
        x = self.proj(x) + self.pos_embeddings
        return self.dropout(self.norm(x))


class CLIPEncoder(nn.Module):
    # Frozen CLIP ViT-B/32 vision encoder (HuggingFace). CLIPVisionModel only contains
    # the visual tower, so the text encoder is never loaded.
    # Output: 49 patch tokens + 1 CLS token = 50 tokens of dim 768 (not the pooled 512-d vector).

    def __init__(self, d_model=256, dropout=0.1, name="openai/clip-vit-base-patch32",
                 pretrained=True):
        super().__init__()
        from transformers import CLIPVisionModel, CLIPVisionConfig
        if pretrained:
            self.backbone = CLIPVisionModel.from_pretrained(name)
        else:
            self.backbone = CLIPVisionModel(CLIPVisionConfig())   # default config = ViT-B/32
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.proj = nn.Linear(self.backbone.config.hidden_size, d_model)   # 768 -> d_model
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            f = self.backbone(pixel_values=images).last_hidden_state   # [B, 50, 768]
        # CLIP already adds its own positional embeddings inside the backbone
        return self.dropout(self.norm(self.proj(f)))


# ----------------------------------------------------------------------------
# Text decoder + full model
# ----------------------------------------------------------------------------

class TextDecoder(nn.Module):
    # max_len = maximum number of positions. Captions are encoded as
    # <sos> + up to 25 words + <eos> = 27 tokens, so use max_len >= 27.

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_len, dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_embeddings = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            DecoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, captions, enc_out):
        # captions: [B, L] token ids, enc_out: [B, N, d_model]
        B, L = captions.shape
        device = captions.device

        positions = torch.arange(L, device=device).unsqueeze(0)           # [1, L]
        x = self.embedding(captions) + self.pos_embeddings(positions)
        x = self.dropout(x)

        # self-attention mask: causal [1,1,L,L] AND "key is not a pad" [B,1,1,L] -> [B,1,L,L]
        mask = causal_mask(L, device).bool()
        padding_mask = (captions != 0).unsqueeze(1).unsqueeze(2)
        mask = mask & padding_mask

        for layer in self.layers:
            x = layer(x, enc_out, self_mask=mask)

        x = self.norm(x)
        return self.output(x)                                              # [B, L, vocab]


class ImageCaptioningModel(nn.Module):

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(self, images):
        # separate method so that at inference the image is encoded only once
        return self.encoder(images)

    def forward(self, images, captions):
        enc_out = self.encode(images)
        return self.decoder(captions, enc_out)


def build_model(encoder, vocab_size, d_model=256, n_heads=4, d_ff=1024,
                enc_layers=4, dec_layers=4, max_len=27, dropout=0.1,
                img_size=224, pretrained=True):
    # encoder: "vit16" (main model), "vit32" (patch-size baseline), "effnet", "clip"
    if encoder == "vit16":
        enc = ViTEncoder(img_size, 16, d_model, n_heads, d_ff, enc_layers, dropout)
    elif encoder == "vit32":
        enc = ViTEncoder(img_size, 32, d_model, n_heads, d_ff, enc_layers, dropout)
    elif encoder == "effnet":
        enc = EfficientNetEncoder(d_model, (img_size // 32) ** 2, dropout, pretrained)
    elif encoder == "clip":
        enc = CLIPEncoder(d_model, dropout, pretrained=pretrained)
    else:
        raise ValueError(f"unknown encoder: {encoder}")

    dec = TextDecoder(vocab_size, d_model, n_heads, d_ff, dec_layers, max_len, dropout)
    return ImageCaptioningModel(enc, dec)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable