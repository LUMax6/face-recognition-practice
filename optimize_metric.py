"""Fit and evaluate a cosine metric while keeping the 0.85 acceptance threshold."""
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.nn import functional as F

from face_core import Detector, Encoder, Gallery, match

THRESHOLD = .85
BASE = Path("models/orl.pt")
OUTPUT = Path("models/orl-metric.pt")
PREPARED = Path("prepared_orl")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gallery_crops(path):
    gallery = Gallery(path, fingerprint(BASE))
    try:
        by_name = defaultdict(list)
        for name, blob in gallery.db.execute(
            "SELECT name,crop FROM samples WHERE model=? ORDER BY name,rowid",
            (gallery.fingerprint,),
        ):
            by_name[name].append(blob)
        return by_name
    finally:
        gallery.db.close()


def extract(encoder, images):
    batches = [encoder.features(images[i:i + 24], flip=True) for i in range(0, len(images), 24)]
    return F.normalize(torch.cat(batches))


def detect_rows(rows, originals, detector):
    images, labels, misses = [], [], 0
    for path, identity in rows:
        with Image.open(originals[path]) as image:
            faces = list(detector.faces(np.asarray(image.convert("RGB"))))
        if len(faces) != 1:
            misses += 1
            continue
        images.append(faces[0][1])
        labels.append(identity.split("/", 1)[1])
    return images, labels, misses


def validation_scores(metric, enrollment, enroll_labels, queries, labels, classes, misses):
    prototypes = F.normalize(torch.stack([
        Encoder.project(enrollment[enroll_labels == index], metric).mean(0)
        for index in range(len(classes))
    ]))
    similarity = Encoder.project(queries, metric) @ prototypes.T
    scores, indices = similarity.max(1)
    accepted = scores >= THRESHOLD
    wrong = int((accepted & (indices != labels)).sum())
    correct = int((accepted & (indices == labels)).sum())
    separate = similarity.clone()
    separate[torch.arange(len(labels)), labels] = -1
    impostor = int((separate.max(1).values >= THRESHOLD).sum())
    return dict(correct=correct, wrong=wrong, rejected=len(labels) + misses - correct - wrong,
                missing_identity_accepts=impostor, samples=len(labels) + misses)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    encoder = Encoder(BASE)
    raw = load_gallery_crops("demo.sqlite3")
    classes = sorted(raw)
    crops, names = [], []
    for name in classes:
        for blob in raw[name]:
            with Image.open(io.BytesIO(blob)) as image:
                crops.append(image.convert("RGB"))
                names.append(name)
    enroll_labels = torch.tensor([classes.index(name) for name in names])
    enrollment = extract(encoder, crops)
    extra = []
    for image in crops:
        extra.extend([
            ImageEnhance.Brightness(image).enhance(.75),
            ImageEnhance.Contrast(ImageOps.expand(image.crop((7, 6, 219, 218)), (5, 6, 7, 6), fill=96)).enhance(1.25),
        ])
    training = torch.cat([enrollment, extract(encoder, extra)])
    train_labels = torch.cat([enroll_labels, enroll_labels.repeat_interleave(2)])
    center = training.mean(0)
    x = training - center
    target = F.one_hot(train_labels, len(classes)).float()
    detector = Detector()
    splits = json.loads((PREPARED / "splits.json").read_text(encoding="utf-8"))
    originals = json.loads((PREPARED / "originals.json").read_text(encoding="utf-8"))
    val_images, val_names, val_misses = detect_rows(splits["val"], originals, detector)
    validation = extract(encoder, val_images)
    val_labels = torch.tensor([classes.index(name) for name in val_names])
    candidates = []

    def consider(name, weight):
        metric = {"weight": weight.detach().clone(), "center": center, "flip": True}
        result = validation_scores(metric, enrollment, enroll_labels, validation, val_labels, classes, val_misses)
        candidates.append((name, metric, result))
        print(name, result, flush=True)

    head = encoder.model.classifier[1].weight.detach()
    consider("classification_head", head)
    gram = x.T @ x
    eye = torch.eye(x.shape[1])
    for penalty in (.03, .15, .6, 2.0, 8.0):
        weight = torch.linalg.solve(gram + penalty * eye, x.T @ (target - target.mean(0))).T
        consider(f"ridge_{penalty}", weight)
    prototypes = F.normalize(torch.stack([x[train_labels == i].mean(0) for i in range(len(classes))]))
    initial = prototypes.clone()
    weight = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([weight], lr=.003)
    indices = torch.arange(len(train_labels))
    for epoch in range(1, 151):
        unit = F.normalize(F.linear(x, weight))
        reference = F.normalize(F.linear(prototypes, weight))
        cosine = unit @ reference.T
        positive = cosine[indices, train_labels]
        negatives = cosine.masked_fill(target.bool(), -1)
        loss = (F.cross_entropy(cosine * 20, train_labels)
                + 2 * (1 - positive).mean()
                + 4 * (negatives - .70).clamp_min(0).square().mean()
                + .25 * (weight - initial).square().sum(1).mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch in (25, 50, 100, 150):
            consider(f"metric_{epoch}", weight)

    key = lambda item: (item[2]["correct"] - item[2]["wrong"], -item[2]["missing_identity_accepts"])
    selected, metric, val = max(candidates, key=key)
    state = torch.load(BASE, map_location="cpu", weights_only=True)
    state["metric"] = metric
    torch.save(state, OUTPUT)
    print(f"Selected {selected} using validation, starting holdout evaluation", flush=True)

    model = Encoder(OUTPUT)
    database = Gallery("metric-demo.sqlite3", fingerprint(OUTPUT))
    try:
        existing = set(database.names())
        for name, blobs in raw.items():
            if name not in existing:
                images = [Image.open(io.BytesIO(blob)).convert("RGB") for blob in blobs]
                database.add(name, model.encode(images), blobs)
        templates = database.templates()
    finally:
        database.db.close()

    results, times = [], []
    for path, identity in splits["test"]:
        with Image.open(originals[path]) as image:
            rgb = np.asarray(image.convert("RGB"))
        start = perf_counter()
        faces = list(detector.faces(rgb))
        predicted, score = match(model.encode([faces[0][1]])[0], templates, THRESHOLD) if len(faces) == 1 else ("unknown", None)
        times.append((perf_counter() - start) * 1000)
        results.append(dict(image=originals[path], expected=identity.split("/", 1)[1],
                            predicted=predicted, score=score))
    correct = sum(row["predicted"] == row["expected"] for row in results)
    rejected = sum(row["score"] is None or row["score"] < THRESHOLD for row in results)
    report = dict(threshold=THRESHOLD, selected=selected, validation=val,
                  candidates={name: stats for name, _, stats in candidates},
                  test=dict(correct=correct, rejected=rejected, wrong=len(results)-correct-rejected,
                            count=len(results), accuracy=correct/len(results),
                            mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times, 95)),
                            max_ms=float(np.max(times))), predictions=results)
    Path("models/orl-metric-evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
