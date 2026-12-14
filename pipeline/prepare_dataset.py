# src/prepare_dataset.py
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps

ROOT = Path(r"D:\construction-safety-monitor")
SRC = ROOT / "data"
OUT = ROOT / "dataset"
MAX_SIDE = 960

# original SH17 id -> new id  (from the official sh17.yaml)
KEEP = {0: 0,    # person
        12: 1,   # head
        10: 2,   # helmet
        16: 3}   # safety-vest
NAMES = ["person", "head", "helmet", "safety-vest"]

for split in ("train", "val"):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

# map image stem -> image path
images = {p.stem: p for p in (SRC / "images").iterdir()
          if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}

def read_split(name):
    lines = (SRC / name).read_text().splitlines()
    return [Path(l.strip()).stem for l in lines if l.strip()]

splits = {"train": read_split("train_files.txt"),
          "val": read_split("val_files.txt")}

def process(args):
    split, stem = args
    img_path = images.get(stem)
    lbl_path = SRC / "labels" / f"{stem}.txt"
    if img_path is None or not lbl_path.exists():
        return split, None, "missing"

    kept = []
    for line in lbl_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        if cid in KEEP:
            kept.append(f"{KEEP[cid]} {' '.join(parts[1:])}")
    if not kept:
        return split, None, "no_target_classes"

    out_img = OUT / "images" / split / f"{stem}.jpg"
    if not out_img.exists():
        with Image.open(img_path) as im:
            im.draft("RGB", (MAX_SIDE * 2, MAX_SIDE * 2))   # fast JPEG decode
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            im.save(out_img, quality=90)
    (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(kept))
    return split, [int(k.split()[0]) for k in kept], "ok"

jobs = [(s, stem) for s, stems in splits.items() for stem in stems]
counts = {"train": Counter(), "val": Counter()}
status = Counter()

with ThreadPoolExecutor(4) as ex:
    for i, (split, classes, st) in enumerate(ex.map(process, jobs), 1):
        status[st] += 1
        if classes:
            counts[split].update(classes)
        if i % 500 == 0:
            print(f"{i}/{len(jobs)} done")

(OUT / "data.yaml").write_text(
    f"path: {OUT.as_posix()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
)

print("\nstatus:", dict(status))
for split in ("train", "val"):
    n_img = len(list((OUT / "images" / split).iterdir()))
    print(f"{split}: {n_img} images")
    for cid, n in sorted(counts[split].items()):
        print(f"   {NAMES[cid]}: {n}")
print("\nwrote", OUT / "data.yaml")