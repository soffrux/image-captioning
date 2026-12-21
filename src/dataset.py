import re
from collections import defaultdict, Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms


# Lowercase a caption, remove punctuation and split it into tokens
def cleaning(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


# Read the token file and return filename, in a dictionary.
def load_captions(token_file):
    caps = defaultdict(list)
    lines = Path(token_file).read_text().splitlines()

    for l in lines:
         # "img.jpg#0" and "A dog runs"
        key, text = l.split("\t", 1)
        filename = key.split("#")[0]
        tokens = cleaning(text)
        caps[filename].append(tokens)

    return dict(caps)


# Read a split file and return the list of image filenames
def load_split(split_file):
    names = []
    for l in Path(split_file).read_text().splitlines():
        if l.strip():
            names.append(l.strip())
    return names




# Return split: filename: captions for train, val and test
def get_split(raw_dir="data/raw"):
    raw = Path(raw_dir)
    caps = load_captions(raw / "Flickr8k.token.txt")
    out = {}
    for name, f in [("train", "Flickr_8k.trainImages.txt"),
                    ("val", "Flickr_8k.devImages.txt"),
                    ("test", "Flickr_8k.testImages.txt")]:
        out[name] = {fn: caps[fn] for fn in load_split(raw / f)}
    return out


# Count word frequencies over the training captions
def count_words(train_data):
    counts = Counter()
    for caps in train_data.values():
        for tokens in caps:
            counts.update(tokens)
    return counts

 # Build the vocabulary from word counts, keeping words with count >= min_count
def build_vocab(counts, min_count=5):
    vocabulary = ["<pad>", "<sos>", "<eos>", "<unk>"]

    for word, count in counts.most_common():
        if count >= min_count:
            vocabulary.append(word)

    word_to_index = {}
    for index, word in enumerate(vocabulary):
        word_to_index[word] = index

    index_to_word = {}
    for word, index in word_to_index.items():
        index_to_word[index] = word

    return vocabulary, word_to_index, index_to_word


# Convert a list of tokens into a list of indices with <sos> and <eos>
def encode(tokens, word_to_index, max_len=25):
    unk = word_to_index["<unk>"]
    indices = [word_to_index["<sos>"]]
    for w in tokens[:max_len]:
        indices.append(word_to_index.get(w, unk))
    indices.append(word_to_index["<eos>"])
    return indices


# One sample = one (image, caption) pair
class CaptionDataset(Dataset):

    def __init__(self, split_data, word_to_index, image_dir="data/Images_224", transform=None, n_caps=5, max_len=25):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.samples = []

        for f_name, caps in split_data.items():
            # Here we encode each caption into indices and store them along with the corresponding image filename.
            # For the 1 caption per image setting, we only use the first caption of each image.
            for tokens in caps[:n_caps]:
                indices = encode(tokens, word_to_index, max_len)
                self.samples.append((f_name, indices))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        f_name, indices = self.samples[i]
        image = Image.open(self.image_dir / f_name).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(indices)


def collate_fn(batch):
    # Stack images and pad captions to the longest one in the batch
    images, captions = zip(*batch)
    images = torch.stack(images)
    lengths = torch.tensor([len(c) for c in captions])
    captions = pad_sequence(captions, batch_first=True, padding_value=0)  # 0 = <pad>
    return images, captions, lengths


# Normalization statistics: they must match what each encoder was trained with.
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # EfficientNetV2-S
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)  # CLIP


# Return the train transform (with augmentation) and the eval transform.
# Default mean/std (0.5) is for the ViT trained from scratch.

def get_transforms(mean=(0.5,)*3, std=(0.5,)*3, size=224):
    norm = transforms.Normalize(mean, std)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        # No horizontal flip: it mirrors the photo but not the caption, so "left" and "right" would become wrong.
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)),  # no-op when the stored image is already size x size
        transforms.ToTensor(),
        norm,
    ])

    return train_tf, eval_tf


# Return (train transform, eval transform) for the given encoder ("vit16", "vit32", "effnet", "clip").
# The frozen encoders need the exact preprocessing they were trained with: resize the
# shorter side, crop the centre, normalize. Use them on the original images, not on the
# 224x224 ones, which are already squashed. No augmentation, so train = eval.
def get_encoder_transforms(encoder_name):
    if encoder_name.startswith("vit"):
        return get_transforms()
    if encoder_name == "effnet":
        size, mode, mean, std = 384, transforms.InterpolationMode.BILINEAR, IMAGENET_MEAN, IMAGENET_STD
    elif encoder_name == "clip":
        size, mode, mean, std = 224, transforms.InterpolationMode.BICUBIC, CLIP_MEAN, CLIP_STD
    else:
        raise ValueError(f"unknown encoder: {encoder_name}")

    tf = transforms.Compose([
        transforms.Resize(size, interpolation=mode),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return tf, tf


# The ViT uses the small 224x224 copies, the pretrained encoders need the original images
def image_dir(data_dir, encoder_name):
    if encoder_name.startswith("vit"):
        return Path(data_dir) / "Images_224"
    return Path(data_dir) / "raw" / "Flicker8k_Dataset"   # the typo is in the official zip


# One sample = one image and its filename. Used to generate captions: each test image
# must be captioned once, while CaptionDataset repeats it for each of its captions.
class ImageDataset(Dataset):
    def __init__(self, names, image_dir, transform):
        self.names = list(names)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        image = Image.open(self.image_dir / self.names[i]).convert("RGB")
        return self.transform(image), self.names[i]
