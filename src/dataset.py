
import re
from pathlib import Path
from collections import defaultdict
from collections import Counter

def cleaning(text):
    # Lowercase a caption, remove punctuation and split it into tokens
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def load_captions(token_file):
    # Read the token file and return {filename: list of tokenized captions}
    caps = defaultdict(list)
    lines = Path(token_file).read_text().splitlines()

    for l in lines:
        key, text = l.split("\t", 1)  # "img.jpg#0" and "A dog runs ."
        filename = key.split("#")[0]
        tokens = cleaning(text)
        caps[filename].append(tokens)

    return dict(caps)


def load_split(split_file):
    # Read a split file and return the list of image filenames
    names = []
    for l in Path(split_file).read_text().splitlines():
        if l.strip():
            names.append(l.strip())
    return names


def get_split(raw_dir="data/raw"):
    # Return {split: {filename: captions}} for train, val and test
    raw = Path(raw_dir)
    caps = load_captions(raw / "Flickr8k.token.txt")
    out = {}
    for name, f in [("train", "Flickr_8k.trainImages.txt"),
                    ("val", "Flickr_8k.devImages.txt"),
                    ("test", "Flickr_8k.testImages.txt")]:
        out[name] = {fn: caps[fn] for fn in load_split(raw / f)}
    return out

def count_words(train_data):
    # Count word frequencies over the training captions
    counts = Counter()
    for caps in train_data.values():
        for tokens in caps:
            counts.update(tokens)
    return counts

def build_vocab(counts, min_count=5):
    # Build the vocabulary from word counts, keeping words with count >= min_count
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
