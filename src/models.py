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



# Vision Transformer (ViT) encoder
# cut the image into patches, then let the patches attend to each other.
class ViTEncoder(nn.Module):
    # [Batch, 3, 224, 224] -> [Batch, n_patches, d_model], example: 196 patches of 16x16, or 49 patches of 32x32

    def __init__(self, image_size=224, patch_size=16, d_model=256, n_heads=4, n_layers=4, d_ff=1024, dropout=0.1):
        super().__init__()

        #Stop if patches dotn fit exactly into the image, since we don't want to pad or crop the image.
        if image_size % patch_size != 0:
            raise ValueError(f"image_size {image_size} is not divisible by patch_size {patch_size}")

        #number of patches is the number of non-overlapping patches that can be extracted from the image.
        n_patches = (image_size // patch_size) ** 2

        # A convolution with stride = kernel size applies the same linear layer to each patch
        # Stride means that the convolution moves m pixels at a time, so the patches do not overlap.

        #turn patches into vectors
        # patch_size * patch_size * 3 = 768 numbers into one vector of size d_model=256, for each patch.
        self.patch_embedding = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)

        # Attention has no notion of order, so each patch position gets a learned vector
        #one learned vector per patch position,
        self.position_embedding = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)


        self.dropout = nn.Dropout(dropout)

        # The encoder is a stack of identical blocks, each with self-attention and feed-forward sub-layers.
        # so we repeat the same block n_layers times. Each block has its own parameters.
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])

        self.norm = nn.LayerNorm(d_model)

        #start linear weights with small random values, standard for Transformers
        self.apply(init_weights)

    def forward(self, images):
        # images: [B, 3, 224, 224] -> [B, n_patches, d_model]


        x = self.patch_embedding(images)
        # Flatten the spatial dimensions (height and width) into one dimension (patches),
        x = x.flatten(2).transpose(1, 2)

        # now we add the positional embeddings to the patch embeddings,
        # so that the model knows the order of the patches.
        x = self.dropout(x + self.position_embedding)

        for block in self.blocks:
            x = block(x)
        return self.norm(x)



# CAPITION DECODER
# Autoregressive decoder: at each position, predict the next word from the previous
class CaptionDecoder(nn.Module):

    def __init__(self, vocab_size, d_model=256, n_heads=4, n_layers=4, d_ff=1024, max_len=27, dropout=0.1):
        super().__init__()
        # mac_len: maximum caption length, including <sos> and <eos>. The positional embeddings are learned up to this length.
        self.max_len = max_len

        # Word embeddings: each word index is mapped to a learned vector of size d_model
        self.word_embedding = nn.Embedding(vocab_size, d_model)


        # Positional embeddings: each position in the sequence gets a learned vector of size d_model
        self.position_embedding = nn.Embedding(max_len, d_model)


        self.dropout = nn.Dropout(dropout)

        #Here again we repeat the same block n_layers times. Each block has its own parameters.
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)
        self.apply(init_weights)

    def forward(self, words, enc_out):

        # words: [B, L] -> [B, L, vocab_size], where L is the caption length (including <sos> and <eos>)
        L = words.shape[1]

        #error check
        if L > self.max_len:
            raise ValueError(f"caption length {L} is larger than max_len {self.max_len}")

        #position indices for each word in the caption, from 0 to L-1
        positions = torch.arange(L, device=words.device)
        x = self.dropout(self.word_embedding(words) + self.position_embedding(positions))


        # No padding mask needed: <pad> comes only after <eos>,
        # Causal mask already hides it from real words, and the loss ignores the <pad> positions.
        mask = causal_mask(L, words.device)

        # again repeat the same block n_layers times. Each block has its own parameters.
        for block in self.blocks:
            x = block(x, enc_out, mask)

        return self.output(self.norm(x))



# EffiecientNet and CLIP backbones, frozen and projected to d_model, for comparison with our ViT encoder.
# [B, 3, 384, 384] -> [B, 144, 1280] (12x12 regions)

# Here we try to use the EfficientNet, a CONv that has been pretrained on ImageNet. 
# It is not a Transformer, but we can still use it as a feature extractor for our captioning model.
class EfficientNetBackbone(nn.Module):
    feature_dim = 1280

    def __init__(self, efficientnet):
        super().__init__()
        self.features = efficientnet.features

    def forward(self, images):
        return self.features(images).flatten(2).transpose(1, 2)



#CLIP is a model that has been trained on a large dataset of images and text, and can be used for image captioning.
# [B, 3, 224, 224] -> [B, 49, 768] for ViT-B/32.
# We load only CLIP's vision tower from Hugging Face (CLIPVisionModel), so the text encoder is never kept.
# Cross-attention needs one vector per patch, so we keep the patch tokens instead of the [CLS] token.
class CLIPBackbone(nn.Module):

    def __init__(self, clip_vision):
        super().__init__()
        self.clip_vision = clip_vision
        # The feature dimension is the size of the vectors produced by the visual encoder (768 for ViT-B/32).
        self.feature_dim = clip_vision.config.hidden_size

    def forward(self, images):
        # [B, 50, 768]: the [CLS] token + 49 patch tokens. CLIP adds its own positional embeddings inside.
        x = self.clip_vision(pixel_values=images).last_hidden_state

        # Drop the [CLS] token and apply CLIP's final layer norm to the patch tokens
        # (older versions of transformers keep the layers inside .vision_model)
        layers = getattr(self.clip_vision, "vision_model", self.clip_vision)
        return layers.post_layernorm(x[:, 1:])



# FROZEN ENCODER
# Pretrained backbone that is never updated + a trainable projection to d_model
class FrozenEncoder(nn.Module):

    def __init__(self, backbone, d_model, n_positions=0):
        super().__init__()

        # Here, we freeze the backbone so that its weights are not updated during training.
        self.backbone = backbone.requires_grad_(False)
        self.projection = nn.Linear(backbone.feature_dim, d_model)

        # EfficientNet gives a grid of features with no explicit position, so we add one learned
        # vector per position, like in our ViT. CLIP already adds its own, so it uses n_positions=0.
        self.position_embedding = nn.Parameter(torch.randn(1, n_positions, d_model) * 0.02) if n_positions else None

        self.norm = nn.LayerNorm(d_model)
        self.train(self.training)

    def train(self, mode=True):
        # Keep the backbone in eval mode
        # BatchNorm would otherwise update its running
        # statistics during training, even with frozen weights
        super().train(mode)

        # Freeze the backbone and set it to eval mode, so that its weights are not updated during training.
        self.backbone.eval()
        return self

    def forward(self, images):
        # No gradients for the backbone, since it is frozen. We only want to compute gradients for the projection and norm layers.
        with torch.no_grad():
            features = self.backbone(images)
        x = self.projection(features)
        if self.position_embedding is not None:
            x = x + self.position_embedding
        return self.norm(x)




# THE FULL CAPTIONER: encoder + decoder
# The encoder takes an image and produces a sequence of vectors, one per patch.
# The decoder takes the previous words and the image features, and produces the next word.
class Captioner(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, images, words):
        # Training (teacher forcing): the decoder receives the true previous words always,
        # and predicts the next word. The loss is computed on the predicted words.
        return self.decoder(words, self.encoder(images))

    # no_grad: we don't need gradients for generation, since we are not training the model.
    @torch.no_grad()
    def generate(self, images, max_words=25):

        # Greedy decoding
        # start from <sos>, add the most likely next word until <eos>.
        # Returns one list of word indices per image, without special tokens.

        # The encoder output is computed once and reused at every step, since it does not depend on the previous words.
        enc_out = self.encoder(images)

        # Start the caption with the <sos> token, and keep track of which captions are finished (have generated <eos>).
        words = torch.full((images.shape[0], 1), SOS, device=images.device)
        finished = torch.zeros(images.shape[0], dtype=torch.bool, device=images.device)

        for _ in range(max_words):

            # Here we only need the scores for the last position, since we are generating one word at a time.
            # The decoder receives the whole sequence of previous words,
            # But we only care about the last word's scores for the next word prediction.
            scores = self.decoder(words, enc_out)[:, -1]

            # Here we mask out the special tokens <pad>, <sos> and <unk> from being predicted, since they are not useful in a caption.
            scores[:, [PAD, SOS, UNK]] = float("-inf")

            # The next word is the one with the highest score (greedy decoding).
            next_word = scores.argmax(dim=-1)
            next_word = next_word.masked_fill(finished, PAD)     

            # Update the finished mask: if a caption has generated <eos>, it is finished and we don't want to add more words to it.
            finished = finished | (next_word == EOS)

            # Add the next word to the sequence of words for each image. 
            # The new word is added as a new column in the words tensor.
            words = torch.cat([words, next_word.unsqueeze(1)], dim=1)
            if finished.all():
                break

        # Remove the <sos> token and any <pad> or <eos> tokens from the generated captions.
        return [[w for w in row if w not in (PAD, EOS)] for row in words[:, 1:].tolist()]




# BUILD A CAPTIONER: encoder + decoder
def build_captioner(encoder_name, vocab_size, patch_size=16, d_model=256, n_heads=4, n_layers=4, d_ff=1024, dropout=0.1, max_len=27):

    # For each encoder type, we create the corresponding encoder module. The decoder is always the same.

    # VIT: Vision Transformer, 
    if encoder_name == "vit":
        encoder = ViTEncoder(224, patch_size, d_model, n_heads, n_layers, d_ff, dropout)

    # EfficientNet: pretrained on ImageNet, frozen and projected to d_model.
    elif encoder_name == "efficientnet":
        from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s
        backbone = EfficientNetBackbone(efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT))
        encoder = FrozenEncoder(backbone, d_model, n_positions=12 * 12)  # 384x384 input -> 12x12 regions

    # CLIP: pretrained on a large dataset of images and text, frozen and projected to d_model.
    elif encoder_name == "clip":
        from transformers import CLIPVisionModel
        clip_vision = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")  # the text encoder is dropped
        encoder = FrozenEncoder(CLIPBackbone(clip_vision), d_model)
    else:
        raise ValueError(f"unknown encoder: {encoder_name}")


    # Decoder: the decoder is always the same, regardless of the encoder type.
    # It takes the previous words and the image features, and produces the next word.
    decoder = CaptionDecoder(vocab_size, d_model, n_heads, n_layers, d_ff, max_len, dropout)
    return Captioner(encoder, decoder)
