"""Measure webcam enrollment and recognition without saving frames or features."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from face_core import Encoder, Gallery, LIVE_THRESHOLD, LiveDetector, live_templates, match

WINDOW = "Face recognition - live test"
LABEL = "Live participant"


def read(camera, caption, with_key=False):
    ok, frame = camera.read()
    if not ok:
        raise RuntimeError("Camera opened but did not deliver a frame")
    preview = frame.copy()
    cv2.rectangle(preview, (0, 0), (preview.shape[1], 45), (15, 20, 35), -1)
    cv2.putText(preview, caption, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
    cv2.imshow(WINDOW, preview)
    key = cv2.waitKey(1)
    if key == 27:
        raise SystemExit("Live test cancelled")
    return (frame, key) if with_key else frame


def pause(camera, instruction, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        read(camera, f"{instruction}  {max(1, int(deadline - time.monotonic()) + 1)}s")


def feature(detector, encoder, frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = list(detector.faces(rgb))
    if len(faces) == 1:
        return encoder.encode([faces[0][1]])[0], 1
    return None, len(faces)


def enroll(camera, detector, model, label="Enroll", group_model=None, group_features=None):
    enrollment = []
    attempts = 0
    deadline = time.monotonic() + 60
    last_pose = None
    while len(enrollment) < 10 and time.monotonic() < deadline:
        pose = "face forward" if len(enrollment) < 4 else "turn slightly left" if len(enrollment) < 7 else "turn slightly right"
        if pose != last_pose:
            pause(camera, f"{label}: {pose}", 2)
            last_pose = pose
        frame = read(camera, f"{label}: {pose}. {len(enrollment)}/10")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        observations = list(detector.observations(rgb))
        attempts += 1
        if len(observations) == 1:
            observation = observations[0]
            enrollment.append(model.encode([detector.crop(rgb, observation)])[0])
            if group_model is not None:
                crop = group_model.crop(detector, rgb, observation)
                group_features.append(group_model.encode([crop])[0])
        time.sleep(.25)
    return enrollment, attempts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("msmf", "dshow"), default="msmf")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/orl-metric.pt"))
    parser.add_argument("--database", default="metric-demo.sqlite3")
    parser.add_argument("--output", type=Path, default=Path("models/webcam-yunet-test.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = Encoder(args.checkpoint)
    cv2.setNumThreads(2)
    detector = LiveDetector()
    gallery = Gallery(args.database, hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    try:
        names, templates = gallery.templates(live=True)
    finally:
        gallery.db.close()
    backend = cv2.CAP_MSMF if args.backend == "msmf" else cv2.CAP_DSHOW
    camera = cv2.VideoCapture(args.camera, backend)
    try:
        if not camera.isOpened():
            raise RuntimeError("Unable to open the requested camera")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        first = read(camera, "Preparing webcam test. ESC cancels.")
        height, width = first.shape[:2]
        print(f"Camera read OK: {args.backend}/{args.camera}, {width}x{height}", flush=True)
        pause(camera, "Enrollment starts in", 5)
        enrollment, attempts = enroll(camera, detector, model)
        durations, capture_durations = [], []
        if len(enrollment) < 10:
            result = {"status": "insufficient_enrollment", "camera": args.camera,
                      "backend": args.backend, "size": [width, height], "enrolled": len(enrollment),
                      "enrollment_attempts": attempts, "threshold": LIVE_THRESHOLD}
        else:
            probe_names, probe = live_templates({LABEL: enrollment})
            candidates = names + probe_names, np.concatenate([templates, probe]) if names else probe
            pause(camera, "Next: change expression or turn slightly", 4)
            stats = {"correct": 0, "rejected": 0, "wrong": 0, "missing_or_multiple_faces": 0}
            for index in range(20):
                capture_start = time.perf_counter()
                frame = read(camera, f"Testing: small natural movements. {index + 1}/20")
                start = time.perf_counter()
                embedding, count = feature(detector, model, frame)
                predicted, score = match(embedding, candidates, LIVE_THRESHOLD) if embedding is not None else (None, None)
                end = time.perf_counter()
                durations.append((end - start) * 1000)
                capture_durations.append((end - capture_start) * 1000)
                if count != 1:
                    stats["missing_or_multiple_faces"] += 1
                elif predicted == LABEL:
                    stats["correct"] += 1
                elif score is None or score < LIVE_THRESHOLD:
                    stats["rejected"] += 1
                else:
                    stats["wrong"] += 1
                time.sleep(.25)
            result = {"status": "complete", "camera": args.camera, "backend": args.backend,
                      "size": [width, height], "threshold": LIVE_THRESHOLD, "enrolled": len(enrollment),
                      "gallery_identities": len(set(candidates[0])), "frames": len(durations), **stats,
                      "accuracy": stats["correct"] / len(durations), "mean_ms": float(np.mean(durations)),
                      "p95_ms": float(np.percentile(durations, 95)), "max_ms": float(np.max(durations))}
        result["detector"] = "YuNet"
        result["detection_max_side"] = 320
        if durations:
            result["within_500_ms"] = sum(duration <= 500 for duration in durations)
            result["capture_to_result_mean_ms"] = float(np.mean(capture_durations))
            result["capture_to_result_max_ms"] = float(np.max(capture_durations))
            result["capture_to_result_within_500_ms"] = sum(duration <= 500 for duration in capture_durations)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
        pause(camera, "Test finished. Camera will close.", 2)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
