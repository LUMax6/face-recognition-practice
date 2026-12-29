import hashlib
import io
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
])


def build_model(classes, pretrained=False):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    cached = Path(__file__).resolve().parent / "models" / "mobilenet_v2-7ebf99e0.pth"
    if pretrained and cached.is_file():
        model = mobilenet_v2()
        model.load_state_dict(torch.load(cached, map_location="cpu", weights_only=True))
    else:
        model = mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, classes)
    return model


class Detector:
    def __init__(self):
        import tensorflow as tf
        from mtcnn import MTCNN

        try:
            tf.config.threading.set_intra_op_parallelism_threads(4)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except RuntimeError:
            pass
        self.model = MTCNN(device="CPU:0")

    def faces(self, rgb, max_side=None):
        height, width = rgb.shape[:2]
        detection = rgb
        if max_side and max(height, width) > max_side:
            ratio = max_side / max(height, width)
            size = round(width * ratio), round(height * ratio)
            detection = np.asarray(Image.fromarray(rgb).resize(size))
        scale_x = width / detection.shape[1]
        scale_y = height / detection.shape[0]
        for face in self.model.detect_faces(detection):
            x, y, w, h = face["box"]
            left, top = max(0, round(x * scale_x)), max(0, round(y * scale_y))
            right = min(width, round((x + w) * scale_x))
            bottom = min(height, round((y + h) * scale_y))
            if face["confidence"] >= .90 and right > left and bottom > top:
                yield (left, top, right, bottom), Image.fromarray(
                    rgb[top:bottom, left:right]
                ).resize((224, 224))


LIVE_THRESHOLD = .85


class LiveDetector:
    def __init__(self):
        path = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2026may.onnx"
        weights = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        self.model = cv2.FaceDetectorYN.create("onnx", weights, np.empty(0, dtype=np.uint8),
                                               (320, 320), .8, .3, 100,
                                               cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)

    def observations(self, rgb):
        height, width = rgb.shape[:2]
        factor = min(320 / max(height, width), 1.0)
        scan_width, scan_height = max(1, round(width * factor)), max(1, round(height * factor))
        scaled = cv2.resize(rgb, (scan_width, scan_height), interpolation=cv2.INTER_AREA)
        scan = np.zeros((320, 320, 3), dtype=np.uint8)
        scan[:scan_height, :scan_width] = scaled[:, :, ::-1]
        _, detections = self.model.detect(scan)
        if detections is None:
            return
        sx, sy = width / scan_width, height / scan_height
        for detection in detections:
            x, y, w, h = detection[:4]
            left = max(0, round(x * sx))
            top = max(0, round(y * sy))
            right = min(width, round((x + w) * sx))
            bottom = min(height, round((y + h) * sy))
            if right - left >= 24 and bottom - top >= 24:
                landmarks = detection[4:14].reshape(5, 2) * np.array([sx, sy], dtype=np.float32)
                yield (left, top, right, bottom), landmarks

    @staticmethod
    def crop(rgb, observation, mode="box"):
        (left, top, right, bottom), landmarks = observation
        if mode == "aligned":
            target = np.array([[.29, .37], [.71, .37], [.5, .56],
                               [.33, .76], [.67, .76]], dtype=np.float32) * 224
            matrix, _ = cv2.estimateAffinePartial2D(landmarks, target, method=cv2.LMEDS)
            if matrix is not None:
                return Image.fromarray(cv2.warpAffine(
                    rgb, matrix, (224, 224), borderMode=cv2.BORDER_REPLICATE
                ))
        return Image.fromarray(rgb[top:bottom, left:right]).resize((224, 224))

    def faces(self, rgb):
        for observation in self.observations(rgb):
            yield observation[0], self.crop(rgb, observation)


class Encoder:
    def __init__(self, checkpoint, device="cpu"):
        self.device = device
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.model = build_model(len(state["classes"])).to(device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.metric = state.get("metric")

    @torch.inference_mode()
    def extract(self, images):
        batch = torch.stack([transform(image) for image in images]).to(self.device)
        return self.model.features(batch).mean(dim=(2, 3))

    @torch.inference_mode()
    def features(self, images, flip=False):
        features = self.extract(images)
        if flip:
            mirrored = [image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for image in images]
            features = (features + self.extract(mirrored)) * .5
        return features

    @torch.inference_mode()
    def encode(self, images):
        if self.metric is None:
            return nn.functional.normalize(self.features(images)).cpu().numpy()
        features = self.features(images, flip=self.metric["flip"])
        return self.project(features, self.metric).cpu().numpy()

    @staticmethod
    def project(features, metric):
        normalized = nn.functional.normalize(features)
        projected = nn.functional.linear(normalized - metric["center"], metric["weight"])
        return nn.functional.normalize(projected)


class GroupEncoder:
    def __init__(self, encoder, fingerprint, state):
        self.encoder = encoder
        self.fingerprint = fingerprint
        self.metric = state["metric"]
        self.crop_mode = state["mode"]
        self.alternates = state["alternates"]

    @classmethod
    def load(cls, encoder, base_fingerprint):
        path = Path(__file__).resolve().parent / "models" / "orl-group-metric.pt"
        if not path.is_file():
            return None
        raw = path.read_bytes()
        state = torch.load(io.BytesIO(raw), map_location=encoder.device, weights_only=True)
        if state.get("base_fingerprint") != base_fingerprint:
            return None
        return cls(encoder, hashlib.sha256(raw).hexdigest(), state)

    def crop(self, detector, rgb, observation):
        if self.crop_mode == "fusion":
            return tuple(detector.crop(rgb, observation, mode) for mode in ("box", "aligned"))
        return detector.crop(rgb, observation, self.crop_mode)

    @torch.inference_mode()
    def encode(self, crops):
        if self.crop_mode == "fusion":
            views = [nn.functional.normalize(self.encoder.features(images, flip=self.metric["flip"]))
                     for images in zip(*crops)]
            features = torch.cat(views, dim=1)
        else:
            features = self.encoder.features(crops, flip=self.metric["flip"])
        return self.encoder.project(features, self.metric).cpu().numpy()


def identify_live(rgb, observations, detector, encoder, templates,
                  group_encoder=None, group_templates=None):
    group = len(observations) >= 4 and group_encoder is not None and group_templates is not None
    crops = [
        group_encoder.crop(detector, rgb, observation) if group else detector.crop(rgb, observation)
        for observation in observations
    ]
    if not crops:
        return []
    features = (group_encoder if group else encoder).encode(crops)
    references = group_templates if group else templates
    return [match(feature, references, LIVE_THRESHOLD) for feature in features]


class Gallery:
    def __init__(self, path, fingerprint):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS people (
                model TEXT REFERENCES models(id), name TEXT, PRIMARY KEY(model,name)
            );
            CREATE TABLE IF NOT EXISTS samples (
                model TEXT, name TEXT, feature BLOB NOT NULL, crop BLOB NOT NULL,
                FOREIGN KEY(model,name) REFERENCES people(model,name) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS live_samples (
                model TEXT, name TEXT, feature BLOB NOT NULL,
                FOREIGN KEY(model,name) REFERENCES people(model,name) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS group_samples (
                model TEXT, group_model TEXT, name TEXT, feature BLOB NOT NULL,
                FOREIGN KEY(model,name) REFERENCES people(model,name) ON DELETE CASCADE
            );
        """)
        self.fingerprint = fingerprint
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO models VALUES (?)", (fingerprint,))

    def names(self):
        return [row[0] for row in self.db.execute(
            "SELECT name FROM people WHERE model=? ORDER BY name", (self.fingerprint,)
        )]

    def add(self, name, features, crops, group_fingerprint=None, group_features=()):
        samples = list(zip(features, crops, strict=True))
        if not samples:
            raise ValueError("需要至少一张人脸")
        with self.db:
            self.db.execute("INSERT INTO people VALUES (?,?)", (self.fingerprint, name))
            self.db.executemany("INSERT INTO samples VALUES (?,?,?,?)", [
                (self.fingerprint, name, feature.astype(np.float32).tobytes(), crop)
                for feature, crop in samples
            ])
            if group_fingerprint:
                self._insert_group_features(group_fingerprint, {name: group_features})

    def _insert_group_features(self, group_fingerprint, features_by_name):
        self.db.executemany("INSERT INTO group_samples VALUES (?,?,?,?)", [
            (self.fingerprint, group_fingerprint, name, feature.astype(np.float32).tobytes())
            for name, features in features_by_name.items() for feature in features
        ])

    def set_group_features(self, group_fingerprint, features_by_name):
        with self.db:
            self.db.executemany("DELETE FROM group_samples WHERE model=? AND group_model=? AND name=?", [
                (self.fingerprint, group_fingerprint, name) for name in features_by_name
            ])
            self._insert_group_features(group_fingerprint, features_by_name)

    def group_templates(self, encoder):
        if encoder is None:
            return None
        grouped = {}
        rows = self.db.execute("SELECT name,feature FROM group_samples WHERE model=? AND group_model=?",
                               (self.fingerprint, encoder.fingerprint))
        for name, blob in rows:
            grouped.setdefault(name, []).append(np.frombuffer(blob, dtype=np.float32))
        if not grouped or set(grouped) != set(self.names()):
            return None
        return live_templates(grouped, alternates=encoder.alternates)

    def delete(self, name):
        with self.db:
            self.db.execute("DELETE FROM people WHERE model=? AND name=?", (self.fingerprint, name))

    def set_live_features(self, features_by_name):
        with self.db:
            self.db.execute("DELETE FROM live_samples WHERE model=?", (self.fingerprint,))
            self.db.executemany("INSERT INTO live_samples VALUES (?,?,?)", [
                (self.fingerprint, name, feature.astype(np.float32).tobytes())
                for name, features in features_by_name.items() for feature in features
            ])

    def templates(self, live=False, use_live_features=True):
        grouped = {}
        rows = self.db.execute("SELECT name,feature FROM samples WHERE model=?", (self.fingerprint,))
        for name, blob in rows:
            grouped.setdefault(name, []).append(np.frombuffer(blob, dtype=np.float32))
        if live:
            if use_live_features:
                adapted = {}
                rows = self.db.execute(
                    "SELECT name,feature FROM live_samples WHERE model=?", (self.fingerprint,)
                )
                for name, blob in rows:
                    adapted.setdefault(name, []).append(np.frombuffer(blob, dtype=np.float32))
                grouped.update(adapted)
            return live_templates(grouped)
        names = list(grouped)
        return names, centroid_matrix(grouped, names)


def centroid_matrix(grouped, names):
    if not names:
        return np.empty((0, 0), dtype=np.float32)
    matrix = np.stack([np.mean(grouped[name], axis=0) for name in names])
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def live_templates(grouped, alternates=3):
    """Keep a global template and locally consistent pose templates for each identity."""
    names, matrix = [], []
    for name, vectors in grouped.items():
        samples = np.asarray(vectors, dtype=np.float32)
        samples = samples / np.maximum(np.linalg.norm(samples, axis=1, keepdims=True), 1e-12)
        centers = [samples.mean(axis=0)]
        if len(samples) > 1:
            similarities = samples @ samples.T
            np.fill_diagonal(similarities, -np.inf)
            neighbors = similarities.argmax(axis=1)
            for index, neighbor in enumerate(neighbors):
                if similarities[index, neighbor] >= LIVE_THRESHOLD:
                    centers.append((samples[index] + samples[neighbor]) * .5)
        candidates = np.asarray(centers)
        candidates /= np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-12)
        # Start from the global center and keep a small set of distinct pose centers.
        chosen = [0]
        nearest = candidates @ candidates[0]
        for _ in range(min(alternates, len(candidates) - 1)):
            index = int(nearest.argmin())
            if nearest[index] >= .98:
                break
            chosen.append(index)
            nearest = np.maximum(nearest, candidates @ candidates[index])
        names.extend([name] * len(chosen))
        matrix.extend(candidates[chosen])
    if not matrix:
        return names, np.empty((0, 0), dtype=np.float32)
    return names, np.stack(matrix)


def match(feature, templates, threshold=.85):
    names, matrix = templates
    if not names:
        return "未知", None
    scores = matrix @ feature
    index = int(scores.argmax())
    score = float(scores[index])
    return (names[index] if score >= threshold else "未知"), score
