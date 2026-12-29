"""Calibrate a closed-set ORL demonstration using validation images only."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from face_core import Detector, Encoder, Gallery


def score(rows, originals, detector, encoder, templates):
    names, matrix = templates
    results = []
    for path, identity in rows:
        with Image.open(originals[path]) as image:
            rgb = np.asarray(image.convert("RGB"))
        start = perf_counter()
        faces = list(detector.faces(rgb))
        expected = identity.split("/", 1)[1]
        if len(faces) == 1:
            scores = matrix @ encoder.encode([faces[0][1]])[0]
            index = int(scores.argmax())
            result = (expected, names[index], float(scores[index]))
        else:
            result = (expected, None, -1.0)
        results.append((*result, (perf_counter() - start) * 1000))
    return results


def metrics(rows, threshold):
    accepted = [(expected, predicted) for expected, predicted, score, _ in rows
                if score >= threshold and predicted is not None]
    correct = sum(expected == predicted for expected, predicted in accepted)
    return {"correct": correct, "wrong": len(accepted) - correct, "rejected": len(rows) - len(accepted),
            "samples": len(rows), "accuracy": correct / len(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, default=Path("prepared_orl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/orl.pt"))
    parser.add_argument("--database", default="demo.sqlite3")
    parser.add_argument("--output", type=Path, default=Path("models/orl-demo-calibration.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    splits = json.loads((args.prepared / "splits.json").read_text(encoding="utf-8"))
    originals = json.loads((args.prepared / "originals.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    gallery = Gallery(args.database, fingerprint)
    try:
        templates = gallery.templates()
    finally:
        gallery.db.close()
    if not templates[0]:
        raise ValueError("The demonstration gallery is empty")
    encoder = Encoder(args.checkpoint)
    detector = Detector()
    val = score(splits["val"], originals, detector, encoder, templates)
    candidates = []
    for hundredths in range(50, 86):
        threshold = hundredths / 100
        result = metrics(val, threshold)
        candidates.append((result["correct"] - result["wrong"], threshold, result))
    _, threshold, validation = max(candidates, key=lambda item: (item[0], item[1]))
    test = score(splits["test"], originals, detector, encoder, templates)
    result = {
        "threshold": threshold, "validation": validation,
        "test": metrics(test, threshold), "baseline_test": metrics(test, .85),
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
