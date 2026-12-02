import urllib.request, zipfile
from pathlib import Path
from PIL import Image
from tqdm import tqdm

BASE = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/"
OUT = Path("data"); OUT.mkdir(exist_ok=True)

for name in ["Flickr8k_Dataset.zip", "Flickr8k_text.zip"]:
    z = OUT / name
    if not z.exists():
        urllib.request.urlretrieve(BASE + name, z)
    zipfile.ZipFile(z).extractall(OUT / "raw")

files = [p for p in (OUT / "raw").rglob("*.jpg") if "__MACOSX" not in p.parts and not p.name.startswith("._")]
dst = OUT / "Images_224"; dst.mkdir(exist_ok=True)
for p in tqdm(files):
    out = dst / p.name
    if not out.exists():
        Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC).save(out, quality=95)
