import argparse
import hashlib
import json
from io import BytesIO
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from face_core import Detector, Encoder, Gallery
from pipeline import load_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--splits", default="prepared/splits.json")
    parser.add_argument("--database", type=Path, default=Path("demo.sqlite3"))
    parser.add_argument("--originals", type=Path, help="Detect faces in the original training images")
    args = parser.parse_args()
    torch.set_num_threads(4)
    encoder = Encoder(args.checkpoint)
    fingerprint = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    gallery = Gallery(args.database, fingerprint)
    try:
        existing = set(gallery.names())
        originals = json.loads(args.originals.read_text(encoding="utf-8")) if args.originals else None
        detector = Detector() if originals else None
        grouped = defaultdict(list)
        for path, identity in load_splits(args.splits)["train"]:
            grouped[identity].append(path)
        counts = len(grouped)
        for identity, paths in sorted(grouped.items()):
            source, name = identity.split("/", 1)
            label = name.replace("_", " ") if source == "0" else f"{name} ({source})"
            if label in existing:
                continue
            crops = []
            blobs = []
            for path in paths:
                if detector:
                    key = path.relative_to(Path(args.splits).parent).as_posix()
                    with Image.open(originals[key]) as original:
                        faces = list(detector.faces(np.asarray(original.convert("RGB"))))
                    if len(faces) != 1:
                        continue
                    crop = faces[0][1]
                    memory = BytesIO()
                    crop.save(memory, "JPEG", quality=95)
                    blobs.append(memory.getvalue())
                else:
                    with Image.open(path) as source_image:
                        crop = source_image.convert("RGB")
                    blobs.append(path.read_bytes())
                crops.append(crop)
            if crops:
                gallery.add(label, encoder.encode(crops), blobs)
        print(f"Demo gallery ready: {counts} source identities, {len(gallery.names())} stored.")
    finally:
        gallery.db.close()


if __name__ == "__main__":
    main()
