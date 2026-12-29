"""Score full-frame recognition for groups of 2 to 5 people at cosine 0.85."""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from face_core import Encoder, Gallery, GroupEncoder, LIVE_THRESHOLD, LiveDetector, identify_live, live_templates
from webcam_test import enroll, read


def score_frame(rgb, expected, detector, encoder, templates, slots=None,
                group_encoder=None, group_templates=None):
    start = time.perf_counter()
    faces = sorted(detector.observations(rgb), key=lambda face: (face[0][0] + face[0][2]) / 2)
    matches = identify_live(rgb, faces, detector, encoder, templates, group_encoder, group_templates)
    predicted = [name for name, _ in matches]
    elapsed = (time.perf_counter() - start) * 1000

    if len(faces) < len(expected):
        return "too_few_faces", elapsed
    if len(faces) > len(expected):
        return "too_many_faces", elapsed
    if slots:
        for ((x1, y1, x2, y2), _), (left, top, right, bottom) in zip(faces, slots):
            if not (left <= (x1 + x2) / 2 < right and top <= (y1 + y2) / 2 < bottom):
                return "wrong_face_position", elapsed
    if any(score is None or score < LIVE_THRESHOLD for _, score in matches):
        return "rejected_identity", elapsed
    if predicted != expected:
        return "wrong_identity", elapsed
    return "all_correct", elapsed


def summarize(outcomes, times):
    count = len(times)
    successes = outcomes["all_correct"]
    return {
        "frames": count,
        "all_correct": successes,
        "all_correct_rate": successes / count,
        "meets_85_percent": successes * 100 >= count * 85,
        "failures": {name: total for name, total in outcomes.items() if name != "all_correct"},
        "mean_ms": float(np.mean(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "max_ms": float(np.max(times)),
    }


def group_scene(group, rng):
    canvas = Image.new("RGB", (640, 480), (96, 96, 96))
    slots = []
    for index, (image, _) in enumerate(group):
        left, right = index * 640 // len(group), (index + 1) * 640 // len(group)
        width = min(185, int((right - left) * rng.uniform(.77, .92)))
        height = round(image.height * width / image.width)
        portrait = image.resize((width, height), Image.Resampling.BILINEAR)
        portrait = portrait.rotate(rng.uniform(-7, 7), Image.Resampling.BILINEAR, fillcolor=(96, 96, 96))
        x = left + rng.randint(0, right - left - width)
        y = (480 - height) // 2 + rng.randint(-32, 32)
        canvas.paste(portrait, (x, y))
        slots.append((x, y, x + width, y + height))
    return np.asarray(canvas), slots


def replay(detector, encoder, templates, group_encoder=None, group_templates=None):
    prepared = Path("prepared_orl")
    rows = json.loads((prepared / "splits.json").read_text(encoding="utf-8"))["test"]
    originals = json.loads((prepared / "originals.json").read_text(encoding="utf-8"))
    held_out = []
    for crop_path, identity in rows:
        with Image.open(originals[crop_path]) as source:
            held_out.append((source.convert("RGB"), identity.split("/", 1)[1]))
    if len({name for _, name in held_out}) != len(held_out):
        raise ValueError("This replay expects one held-out ORL photo per identity")

    rng = random.Random(42)
    warmup = rng.sample(held_out, 5)
    rgb, slots = group_scene(warmup, rng)
    score_frame(rgb, [name for _, name in warmup], detector, encoder, templates, slots,
                group_encoder, group_templates)
    groups = {}
    for count in range(2, 6):
        errors, times = Counter(), []
        for _ in range(40):
            group = rng.sample(held_out, count)
            rgb, slots = group_scene(group, rng)
            outcome, duration = score_frame(
                rgb, [name for _, name in group], detector, encoder, templates, slots, group_encoder, group_templates
            )
            errors[outcome] += 1
            times.append(duration)
        groups[str(count)] = summarize(errors, times)
    return {"mode": "orl_composite_replay", "status": "complete", "size": [640, 480],
            "source_photos": len(held_out), "gallery_identities": len(set(templates[0])),
            "specialized_group_metric": group_templates is not None, "groups": groups}


def wait_until_ready(camera, prompt):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        _, key = read(camera, f"{prompt} | SPACE: start", with_key=True)
        if key == 32:
            return
    raise TimeoutError("No confirmation before the camera test timed out")


def save_result(path, result):
    result["threshold"] = LIVE_THRESHOLD
    result["tested_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def camera_test(args, detector, encoder, templates, group_encoder=None, group_templates=None):
    camera = cv2.VideoCapture(args.camera, {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}[args.backend])
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Unable to open the requested camera")
    result = {"mode": "physical_camera", "status": "in_progress", "participants": args.participants,
              "camera": args.camera, "backend": args.backend, "groups": {}}
    try:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        height, width = read(camera, "Preparing group test. ESC cancels.").shape[:2]
        result["size"] = [width, height]
        people = [f"P{i}" for i in range(1, args.participants + 1)]
        enrollment, group_enrollment = {}, {}
        for person in people:
            wait_until_ready(camera, f"Only {person} in view")
            extra_features = []
            features, _ = enroll(camera, detector, encoder, person, group_encoder, extra_features)
            if len(features) != 10:
                result["status"] = "insufficient_enrollment"
                return result
            enrollment[person] = features
            if extra_features:
                group_enrollment[person] = extra_features
        names, matrix = live_templates(enrollment)
        gallery_names, gallery_matrix = templates
        candidates = (gallery_names + names, np.concatenate([gallery_matrix, matrix])) if gallery_names else (names, matrix)
        group_candidates = None
        if group_templates is not None:
            extra_names, extra = live_templates(group_enrollment, alternates=group_encoder.alternates)
            group_candidates = group_templates[0] + extra_names, np.concatenate([group_templates[1], extra])
        result["specialized_group_metric"] = group_candidates is not None
        result["gallery_identities"] = len(set(candidates[0]))
        del enrollment, group_enrollment, extra_features

        for count in range(2, args.participants + 1):
            outcomes, times, total_times = Counter(), [], []
            for round_index in range(4):
                offset = round_index % len(people)
                rotated = people[offset:] + people[:offset]
                expected = rotated[:count]
                if round_index % 2:
                    expected = expected[::-1]
                order = " ".join(expected)
                wait_until_ready(camera, f"{count} ppl R{round_index + 1} L->R: {order}")
                for index in range(5):
                    total_start = time.perf_counter()
                    frame = read(camera, f"L->R: {order} | hold order {index + 1}/5")
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    outcome, duration = score_frame(rgb, expected, detector, encoder, candidates,
                                                    group_encoder=group_encoder, group_templates=group_candidates)
                    total_times.append((time.perf_counter() - total_start) * 1000)
                    outcomes[outcome] += 1
                    times.append(duration)
                    time.sleep(.65)
            scores = summarize(outcomes, times)
            scores["capture_to_result_max_ms"] = float(np.max(total_times))
            result["groups"][str(count)] = scores
            save_result(args.output, result)
        result["status"] = "complete"
        return result
    except (SystemExit, TimeoutError):
        result["status"] = "interrupted"
        return result
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "camera"))
    parser.add_argument("--baseline", action="store_true", help="Use the original metric for all group sizes")
    parser.add_argument("--participants", type=int, choices=range(2, 6))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("msmf", "dshow"), default="msmf")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/orl-metric.pt"))
    parser.add_argument("--database", default="metric-demo.sqlite3")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "camera" and args.participants is None:
        parser.error("--participants is required for the physical camera")
    if args.output is None:
        suffix = "replay-optimized" if args.mode == "replay" and not args.baseline else args.mode
        args.output = Path(f"models/multiface-{suffix}.json")

    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    detector = LiveDetector()
    encoder = Encoder(args.checkpoint)
    fingerprint = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    group_encoder = None if args.baseline else GroupEncoder.load(encoder, fingerprint)
    gallery = Gallery(args.database, fingerprint)
    try:
        templates = gallery.templates(live=True)
        group_templates = gallery.group_templates(group_encoder)
    finally:
        gallery.db.close()
    if args.mode == "replay":
        result = replay(detector, encoder, templates, group_encoder, group_templates)
    else:
        result = camera_test(args, detector, encoder, templates, group_encoder, group_templates)
    save_result(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
