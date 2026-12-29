import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from face_core import Detector, Encoder, build_model, centroid_matrix, match, transform


class FaceDataset(Dataset):
    def __init__(self, rows, classes, training=False):
        self.rows = rows
        self.classes = classes
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=.25),
            transform,
            transforms.RandomErasing(p=.2, scale=(.05, .18)),
        ]) if training else transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, name = self.rows[index]
        with Image.open(path) as image:
            return self.augment(image.convert("RGB")), self.classes.index(name)


def prepare(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    detector = None if args.pre_cropped else Detector()
    originals = {}
    rng = random.Random(args.seed)
    splits = {key: [] for key in ("train", "val", "test")}
    for root_index, source in enumerate(args.source):
        for folder in sorted(Path(source).iterdir()):
            if not folder.is_dir():
                continue
            images = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".pgm"})
            if len(images) < 10:
                continue
            rng.shuffle(images)
            crops = []
            for path in images:
                try:
                    with Image.open(path) as image:
                        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
                except OSError:
                    continue
                faces = list(detector.faces(rgb)) if detector else []
                if detector is None or len(faces) == 1:
                    crop = faces[0][1] if detector else Image.fromarray(rgb).resize((224, 224))
                    crops.append((crop, path))
                    if args.samples and len(crops) >= args.samples:
                        break
            if len(crops) < 10:
                print(f"跳过 {folder}，有效单人样本少于 10 张")
                continue
            rng.shuffle(crops)
            name = f"{root_index}/{folder.name}"
            print(f"{name}: {len(crops)} crops", flush=True)
            identity = output / name
            identity.mkdir(parents=True)
            count = len(crops)
            train_count = int(count * .7)
            val_count = int(count * .2)
            for i, (crop, original) in enumerate(crops):
                path = identity / f"{i:04d}.jpg"
                crop.save(path)
                originals[path.relative_to(output).as_posix()] = original.as_posix()
                split = "train" if i < train_count else "val" if i < train_count + val_count else "test"
                splits[split].append([path.relative_to(output).as_posix(), name])
            if args.identities and len({name for _, name in splits["train"]}) >= args.identities:
                break
        if args.identities and len({name for _, name in splits["train"]}) >= args.identities:
            break
    if not splits["train"]:
        raise ValueError("没有符合要求的身份，每人需要至少 10 张有效单人图片")
    (output / "splits.json").write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "originals.json").write_text(json.dumps(originals, ensure_ascii=False, indent=2), encoding="utf-8")
    print({key: len(rows) for key, rows in splits.items()})


def load_splits(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: [(path.parent / image, name) for image, name in rows] for key, rows in data.items()}


def train(args):
    torch.manual_seed(args.seed)
    rows = load_splits(args.splits)
    classes = sorted({name for _, name in rows["train"]})
    if len(classes) < 2:
        raise ValueError("训练至少需要两个身份")
    model = build_model(len(classes), pretrained=True).to(args.device)
    for layer in model.features[:args.freeze]:
        layer.requires_grad_(False)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    loaders = {
        key: DataLoader(FaceDataset(rows[key], classes, key == "train"), batch_size=args.batch, shuffle=key == "train")
        for key in ("train", "val")
    }
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = (-1, float("-inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        metrics = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        for key, loader in loaders.items():
            training = key == "train"
            model.train(training)
            if training:
                model.features[:args.freeze].eval()
            total_loss = correct = 0
            for images, labels in loader:
                images, labels = images.to(args.device), labels.to(args.device)
                with torch.set_grad_enabled(training):
                    logits = model(images)
                    loss = loss_fn(logits, labels)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                total_loss += loss.item() * len(labels)
                correct += (logits.argmax(1) == labels).sum().item()
            metrics[key + "_loss"] = total_loss / len(loader.dataset)
            metrics[key + "_accuracy"] = correct / len(loader.dataset)
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        score = (metrics["val_accuracy"], -metrics["val_loss"])
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "classes": classes}, checkpoint)
        checkpoint.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        scheduler.step()


def evaluate(args):
    rows = load_splits(args.splits)
    encoder = Encoder(args.checkpoint, args.device)
    manifest = Path(args.splits)
    originals = json.loads(Path(args.originals).read_text(encoding="utf-8")) if args.originals else None
    detector = Detector() if originals else None

    def read_image(path):
        key = path.relative_to(manifest.parent).as_posix()
        source = originals[key] if originals else path
        with Image.open(source) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    def crop_face(image):
        if detector is None:
            return image
        faces = list(detector.faces(np.asarray(image)))
        return faces[0][1] if len(faces) == 1 else None

    grouped = {}
    for path, name in rows["train"]:
        crop = crop_face(read_image(path))
        if crop is not None:
            grouped.setdefault(name, []).append(encoder.encode([crop])[0])
    names = sorted(grouped)
    templates = names, centroid_matrix(grouped, names)
    correct = rejected = missed = 0
    times = []
    predictions = []
    for path, name in rows["test"]:
        image = read_image(path)
        start = perf_counter()
        crop = crop_face(image)
        if crop is None:
            predicted, score = "未知", None
            missed += 1
        else:
            predicted, score = match(encoder.encode([crop])[0], templates)
        times.append((perf_counter() - start) * 1000)
        correct += predicted == name
        rejected += predicted == "未知"
        key = path.relative_to(manifest.parent).as_posix()
        predictions.append({
            "image": originals[key] if originals else str(path),
            "expected": name, "predicted": predicted, "similarity": score,
        })
    result = {
        "identities": len(names), "test_samples": len(times), "correct": correct,
        "accuracy": correct / len(times), "rejected": rejected, "detection_misses": missed,
        "timing_scope": "detect_encode_match" if detector else "crop_encode_match",
        "mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)),
        "max_ms": float(np.max(times)), "threshold": .85, "device": args.device,
        "predictions": predictions,
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "predictions"}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", nargs="+", required=True)
    prep.add_argument("--output", default="prepared")
    prep.add_argument("--identities", type=int, default=0)
    prep.add_argument("--pre-cropped", action="store_true", help="Use already aligned face images without detection")
    prep.add_argument("--samples", type=int, default=0)
    prep.add_argument("--seed", type=int, default=42)
    prep.set_defaults(run=prepare)
    for name, handler in (("train", train), ("evaluate", evaluate)):
        command = commands.add_parser(name)
        command.add_argument("--splits", default="prepared/splits.json")
        command.add_argument("--checkpoint", default="models/best.pt")
        command.add_argument("--device", default="cpu")
        command.set_defaults(run=handler)
        if name == "train":
            command.add_argument("--epochs", type=int, default=20)
            command.add_argument("--batch", type=int, default=16)
            command.add_argument("--freeze", type=int, choices=range(19), default=14, metavar="0-18")
            command.add_argument("--seed", type=int, default=42)
        else:
            command.add_argument("--output", default="evaluation.json")
            command.add_argument("--originals", help="Map prepared samples back to original images for end-to-end evaluation")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.run(args)


if __name__ == "__main__":
    main()
