"""Measure the camera pipeline on ORL images presented as 640x480 replay frames."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from face_core import Encoder, Gallery, LIVE_THRESHOLD, LiveDetector, match


def scene(source, variant):
    with Image.open(source) as image:
        face = image.convert("RGB")
    heights, angles, locations = (220, 190, 250), (0, -8, 8), ((230, 124), (268, 127), (175, 103))
    height = heights[variant]
    face = face.resize((round(face.width * height / face.height), height), Image.Resampling.BILINEAR)
    face = face.rotate(angles[variant], Image.Resampling.BILINEAR, fillcolor=(96, 96, 96))
    canvas = Image.new("RGB", (640, 480), (96, 96, 96))
    canvas.paste(face, locations[variant])
    return np.asarray(canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--refresh-gallery", action="store_true", help="Rebuild camera reference features from ORL training images")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model_path = Path("models/orl-metric.pt")
    encoder = Encoder(model_path)
    detector = LiveDetector()
    gallery = Gallery("metric-demo.sqlite3", hashlib.sha256(model_path.read_bytes()).hexdigest())
    splits = json.loads(Path("prepared_orl/splits.json").read_text(encoding="utf-8"))
    originals = json.loads(Path("prepared_orl/originals.json").read_text(encoding="utf-8"))
    samples = splits[args.split]
    try:
        if args.refresh_gallery:
            pending = {}
            existing = set(gallery.names())
            for crop, person in splits["train"]:
                name = person.split("/", 1)[1]
                if name not in existing:
                    continue
                for variant in (0, 1, 2):
                    faces = list(detector.faces(scene(originals[crop], variant)))
                    if len(faces) == 1:
                        pending.setdefault(name, []).append(faces[0][1])
            features = {
                name: np.concatenate([encoder.encode(images[i:i + 12]) for i in range(0, len(images), 12)])
                for name, images in pending.items()
            }
            gallery.set_live_features(features)
            print(f"Camera reference gallery rebuilt: {len(features)} identities, "
                  f"{sum(map(len, features.values()))} features", flush=True)
        gallery_versions = {
            "centroids": gallery.templates(),
            "pose_templates_original": gallery.templates(live=True, use_live_features=False),
            "pose_templates": gallery.templates(live=True),
        }
    finally:
        gallery.db.close()
    for _ in range(3):
        rgb = scene(originals[samples[0][0]], 0)
        faces = list(detector.faces(rgb))
        if faces:
            encoder.encode([faces[0][1]])
    stats = {key: {"correct": 0, "wrong": 0, "rejected": 0, "missing_identity_accepts": 0}
             for key in gallery_versions}
    timings = []
    no_face = 0
    for crop, person in samples:
        expected = person.split("/", 1)[1]
        for variant in range(3):
            rgb = scene(originals[crop], variant)
            start = perf_counter()
            faces = list(detector.faces(rgb))
            feature = encoder.encode([faces[0][1]])[0] if len(faces) == 1 else None
            detection_and_encode = perf_counter() - start
            for key, templates in gallery_versions.items():
                started_match = perf_counter()
                if feature is None:
                    predicted, score = None, None
                else:
                    predicted, score = match(feature, templates, LIVE_THRESHOLD)
                if key == "pose_templates":
                    timings.append((detection_and_encode + perf_counter() - started_match) * 1000)
                current = stats[key]
                current["correct"] += predicted == expected
                current["rejected"] += score is None or score < LIVE_THRESHOLD
                current["wrong"] += score is not None and score >= LIVE_THRESHOLD and predicted != expected
                if feature is not None:
                    names, matrix = templates
                    impostors = np.asarray(names) != expected
                    current["missing_identity_accepts"] += bool(np.any(matrix[impostors] @ feature >= LIVE_THRESHOLD))
            no_face += feature is None
    result = {"split": args.split, "identities": len(gallery_versions["centroids"][0]), "source_photos": len(samples),
              "frames": len(timings), "missed_detection": no_face,
              "threshold": LIVE_THRESHOLD, "detector": "YuNet",
              "mean_ms": float(np.mean(timings)), "p95_ms": float(np.percentile(timings, 95)),
              "max_ms": float(np.max(timings)), "within_500_ms": sum(t <= 500 for t in timings),
              "metrics": stats}
    Path(f"models/live-replay-{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
