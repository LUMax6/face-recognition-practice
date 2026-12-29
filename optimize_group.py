"""Train and select a cosine metric for the smaller faces in 4-5 person frames."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from face_core import Encoder, Gallery, LIVE_THRESHOLD, LiveDetector, live_templates
from multiface_test import group_scene

BASE = Path("models/orl-metric.pt")
OUTPUT = Path("models/orl-group-metric.pt")
CACHE = Path("models/group-training-features.pt")
MODES = ("box", "aligned")


def dataset():
    directory = Path("prepared_orl")
    splits = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    originals = json.loads((directory / "originals.json").read_text(encoding="utf-8"))
    result = {}
    for split in ("train", "val"):
        records = defaultdict(list)
        for crop, identity in splits[split]:
            with Image.open(originals[crop]) as image:
                records[identity.split("/", 1)[1]].append(image.convert("RGB"))
        result[split] = records
    return result


def append_frame(group, rng, detector, crops, labels, classes):
    rgb, slots = group_scene(group, rng)
    observations = sorted(detector.observations(rgb), key=lambda row: row[0][0] + row[0][2])
    if len(observations) != len(group):
        return False
    for ((x1, y1, x2, y2), _), (left, top, right, bottom) in zip(observations, slots):
        if not (left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom):
            return False
    for observation, (_, name) in zip(observations, group):
        labels.append(classes.index(name))
        for mode in MODES:
            crops[mode].append(detector.crop(rgb, observation, mode))
    return True


def encode_batches(images, encoder):
    features = []
    for start in range(0, len(images), 20):
        features.append(encoder.features(images[start:start + 20], flip=True).cpu())
    return F.normalize(torch.cat(features))


def gather(encoder):
    records = dataset()
    classes = sorted(records["train"])
    detector = LiveDetector()
    rng = random.Random(126)
    train_crops, train_labels = defaultdict(list), []
    for count in (4, 5):
        for repeat in range(2):
            identities = classes.copy()
            rng.shuffle(identities)
            for offset in range(0, len(identities), count):
                group_names = identities[offset:offset + count]
                for sample_index in range(7):
                    group = [(records["train"][name][sample_index], name) for name in group_names]
                    append_frame(group, rng, detector, train_crops, train_labels, classes)
    print(f"Extracting {len(train_labels)} training faces in each crop mode.", flush=True)
    train = {mode: encode_batches(train_crops[mode], encoder) for mode in MODES}
    val_crops, val_labels, frames = defaultdict(list), [], []
    for count in (4, 5):
        for _ in range(80):
            group = [(rng.choice(records["val"][name]), name) for name in rng.sample(classes, count)]
            start = len(val_labels)
            valid = append_frame(group, rng, detector, val_crops, val_labels, classes)
            frames.append((count, start, valid))
    print(f"Extracting {len(val_labels)} validation faces in each crop mode.", flush=True)
    validation = {mode: encode_batches(val_crops[mode], encoder) for mode in MODES}
    return {"train": train, "train_labels": torch.tensor(train_labels), "classes": classes,
            "validation": validation, "val_labels": torch.tensor(val_labels), "frames": frames}


def evaluate(metric, train, labels, truth, frames, classes, query, alternates):
    probes = Encoder.project(query, metric).detach().numpy()
    references = Encoder.project(train, metric).detach().numpy()
    groups = {name: references[labels.numpy() == index] for index, name in enumerate(classes)}
    names, matrix = live_templates(groups, alternates=alternates)
    indices = np.array([classes.index(name) for name in names])
    cosine = probes @ matrix.T
    best = cosine.argmax(1)
    scores = cosine[np.arange(len(cosine)), best]
    correct = (indices[best] == truth) & (scores >= LIVE_THRESHOLD)
    others = indices[None, :] != truth[:, None]
    alias = ((cosine >= LIVE_THRESHOLD) & others).any(1)
    groups_correct = {
        n: sum(bool(valid and correct[offset:offset + n].all()) for count, offset, valid in frames if count == n)
        for n in (4, 5)
    }
    return groups_correct, int(correct.sum()), int(alias.sum())


def select(data, encoder):
    candidates = []
    labels = data["train_labels"]
    classes = data["classes"]
    target = F.one_hot(labels, len(classes)).float()
    truth = data["val_labels"].numpy()
    for mode in (*MODES, "fusion"):
        if mode == "fusion":
            train = F.normalize(torch.cat([data["train"][view] for view in MODES], dim=1))
            query = F.normalize(torch.cat([data["validation"][view] for view in MODES], dim=1))
        else:
            train = data["train"][mode]
            query = data["validation"][mode]
        center = train.mean(0)
        x = train - center
        columns = x.T
        gram = columns @ x
        eye = torch.eye(x.shape[1])
        initial = F.normalize(torch.stack([x[labels == index].mean(0) for index in range(len(classes))]))

        def consider(label, weight, mean=center):
            metric = {"weight": weight.detach().clone(), "center": mean, "flip": True}
            for alternates in (0, 3, 7, 12, 20):
                group, correct, alias = evaluate(metric, train, labels, truth, data["frames"], classes, query, alternates)
                print(mode, label, alternates, group, "faces", correct, "impostor accepts", alias, flush=True)
                minimum = min(group.values())
                eligible = all(group[n] * 100 >= 85 * sum(count == n for count, _, _ in data["frames"])
                               for n in (4, 5))
                key = ((1, -alias, minimum, sum(group.values())) if eligible
                       else (0, minimum, sum(group.values()), -alias))
                candidates.append((key, mode, label, alternates, metric, group, alias))

        if mode != "fusion":
            consider("current", encoder.metric["weight"], encoder.metric["center"])
        for penalty in (.05, .25, .75, 2, 5):
            consider(f"ridge_{penalty}", torch.linalg.solve(gram + penalty * eye, columns @ (target - target.mean(0))).T)
        weight = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.Adam((weight,), lr=.003)
        for epoch in range(1, 141):
            features = F.normalize(F.linear(x, weight))
            prototypes = F.normalize(torch.stack([features[labels == index].mean(0) for index in range(len(classes))]))
            cosine = features @ prototypes.T
            positive = cosine[torch.arange(len(labels)), labels]
            negative = cosine.masked_fill(target.bool(), -1).max(1).values
            loss = (F.cross_entropy(cosine * 20, labels)
                    + 3 * (1 - positive).mean()
                    + 5 * (negative - .68).clamp_min(0).square().mean()
                    + .25 * (weight - initial).square().sum(1).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch in (25, 60, 100, 140):
                consider(f"metric_{epoch}", weight)
    return max(candidates, key=lambda row: row[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    encoder = Encoder(BASE)
    if args.reuse_features:
        data = torch.load(CACHE, weights_only=True)
    else:
        data = gather(encoder)
        torch.save(data, CACHE)
    _, mode, method, alternates, metric, correct, impostors = select(data, encoder)
    labels, classes = data["train_labels"], data["classes"]
    features = (F.normalize(torch.cat([data["train"][view] for view in MODES], dim=1))
                if mode == "fusion" else data["train"][mode])
    projected = Encoder.project(features, metric)
    grouped = {name: projected[labels == index] for index, name in enumerate(classes)}
    base_fingerprint = hashlib.sha256(BASE.read_bytes()).hexdigest()
    torch.save({"metric": metric, "mode": mode, "alternates": alternates,
                "base_fingerprint": base_fingerprint}, OUTPUT)
    fingerprint = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    gallery = Gallery("metric-demo.sqlite3", base_fingerprint)
    try:
        enrolled = set(gallery.names())
        gallery.set_group_features(fingerprint, {name: rows.numpy() for name, rows in grouped.items() if name in enrolled})
    finally:
        gallery.db.close()
    report = {"threshold": LIVE_THRESHOLD, "crop_mode": mode, "method": method, "alternates": alternates,
              "validation_frames_per_group": 80, "validation_correct": correct,
              "validation_proxy_impostor_accepts": impostors}
    Path("models/orl-group-validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
