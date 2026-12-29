import argparse
import hashlib
import io
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

from face_core import Detector, Encoder, Gallery, GroupEncoder, LIVE_THRESHOLD, LiveDetector, identify_live, match


def jpeg(image):
    memory = io.BytesIO()
    image.save(memory, "JPEG", quality=95)
    return memory.getvalue()


class Recognition:
    def __init__(self, args):
        fingerprint = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
        self.encoder = Encoder(args.checkpoint, args.device)
        self.group_encoder = GroupEncoder.load(self.encoder, fingerprint)
        self.detector = None
        self.live_detector = LiveDetector()
        self.gallery = Gallery(args.database, fingerprint)
        self.camera = None
        self.camera_index = args.camera
        self.camera_backend = {
            "auto": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW,
        }[args.camera_backend]
        self.image_threshold = args.image_threshold
        self.crops = []
        self.group_crops = []
        self.live_gallery = None
        self.group_gallery = None
        font = Path("C:/Windows/Fonts/msyh.ttc")
        self.font = ImageFont.truetype(str(font), 17) if font.exists() else ImageFont.load_default()

    def start(self):
        if self.camera is None:
            camera = cv2.VideoCapture(self.camera_index, self.camera_backend)
            if not camera.isOpened():
                camera.release()
                raise RuntimeError("无法打开摄像头")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera = camera

    def stop(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def frame(self, enroll, capture):
        success, frame = self.camera.read()
        if not success:
            raise RuntimeError("摄像头读取失败")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.process(rgb, enroll, capture, live=True)

    def image(self, path):
        if self.detector is None:
            self.detector = Detector()
        with Image.open(path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        return self.process(rgb, threshold=self.image_threshold)

    def process(self, rgb, enroll=False, capture=False, threshold=LIVE_THRESHOLD, live=False):
        start = time.perf_counter()
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas)
        if live:
            observations = list(self.live_detector.observations(rgb))
            boxes = [box for box, _ in observations]
            if enroll:
                if capture and len(observations) == 1 and len(self.crops) < 20:
                    observation = observations[0]
                    self.crops.append(self.live_detector.crop(rgb, observation))
                    if self.group_encoder:
                        self.group_crops.append(self.group_encoder.crop(self.live_detector, rgb, observation))
                names = ["录入预览"] * len(boxes)
            else:
                if self.live_gallery is None:
                    self.live_gallery = self.gallery.templates(live=True)
                    self.group_gallery = self.gallery.group_templates(self.group_encoder)
                matches = identify_live(rgb, observations, self.live_detector, self.encoder,
                                        self.live_gallery, self.group_encoder, self.group_gallery)
                names = [name if score is None else f"{name}  {score:.2f}" for name, score in matches]
        else:
            faces = list(self.detector.faces(rgb))
            boxes = [box for box, _ in faces]
            names = []
            if faces:
                templates = self.gallery.templates()
                for feature in self.encoder.encode([crop for _, crop in faces]):
                    name, score = match(feature, templates, threshold)
                    names.append(name if score is None else f"{name}  {score:.2f}")
        elapsed = (time.perf_counter() - start) * 1000
        for (left, top, right, bottom), label in zip(boxes, names):
            draw.rectangle((left, top, right, bottom), outline="#39e4a4", width=3)
            draw.text((left, max(0, top - 24)), label, font=self.font, fill="white",
                      stroke_width=2, stroke_fill="black")
        canvas.thumbnail((800, 560))
        return canvas, len(boxes), len(self.crops), elapsed

    def begin(self):
        self.crops.clear()
        self.group_crops.clear()
        self.start()

    def save(self, name):
        features = self.encoder.encode(self.crops)
        group_fingerprint = self.group_encoder.fingerprint if self.group_encoder else None
        group_features = self.group_encoder.encode(self.group_crops) if self.group_encoder else ()
        self.gallery.add(name, features, [jpeg(image) for image in self.crops], group_fingerprint, group_features)
        self.live_gallery = None
        self.crops.clear()
        self.group_crops.clear()
        return self.gallery.names()

    def delete(self, name):
        self.gallery.delete(name)
        self.live_gallery = None
        return self.gallery.names()

    def close(self):
        self.stop()
        self.gallery.db.close()


class App:
    def __init__(self, root, args):
        self.root = root
        self.initial_image = args.image
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.service = None
        self.pending = None
        self.mode = "idle"
        self.capture = False
        self.count = 0
        self.name = ""
        root.title("人脸识别系统")
        root.geometry("1080x700")
        root.protocol("WM_DELETE_WINDOW", self.close)
        base = ttk.Frame(root, padding=16)
        base.pack(fill="both", expand=True)
        header = ttk.Frame(base)
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="人脸识别系统", font=("Microsoft YaHei UI", 20, "bold")).pack(side="left")
        body = ttk.Frame(base)
        body.pack(fill="both", expand=True)
        self.video = tk.Label(body, bg="#142136", fg="white", text="摄像头预览",
                              font=("Microsoft YaHei UI", 15))
        self.video.pack(side="left", fill="both", expand=True)
        side = ttk.Frame(body, padding=(14, 0, 0, 0))
        side.pack(side="right", fill="y")
        ttk.Label(side, text="已录入身份").pack(anchor="w")
        self.people = tk.Listbox(side, width=24, exportselection=False)
        self.people.pack(fill="both", expand=True, pady=8)
        actions = ttk.Frame(base)
        actions.pack(fill="x", pady=(12, 6))
        self.buttons = {}
        for key, label, action in (
            ("start", "开始识别", self.start), ("image", "识别图片", self.choose_image), ("stop", "停止 / 取消", self.stop),
            ("enroll", "录入新人脸", self.enroll), ("capture", "采集一张", self.take),
            ("save", "保存录入", self.save), ("delete", "删除所选", self.delete),
        ):
            button = ttk.Button(side if key == "delete" else actions, text=label, command=action)
            button.pack(side="top" if key == "delete" else "left", padx=(0, 6))
            self.buttons[key] = button
        self.status = tk.StringVar(value="正在加载模型与检测器…")
        ttk.Label(base, textvariable=self.status).pack(anchor="w")
        self.submit(lambda: Recognition(args), self.ready)
        self.sync_buttons()

    def ready(self, service):
        self.service = service
        self.submit(service.gallery.names, self.loaded)
        self.status.set("就绪")

    def loaded(self, names):
        self.refresh(names)
        if self.initial_image:
            self.submit(lambda: self.service.image(self.initial_image), self.show_image)

    def submit(self, operation, callback=None):
        self.pending = self.worker.submit(operation)
        self.callback = callback

    def refresh(self, names):
        self.people.delete(0, "end")
        for name in names:
            self.people.insert("end", name)

    def sync_buttons(self):
        ready = self.service is not None
        idle = self.mode == "idle" and self.pending is None
        enabled = {
            "start": idle, "image": idle, "enroll": idle, "delete": idle,
            "stop": self.mode in ("recognize", "enroll"),
            "capture": self.mode == "enroll", "save": self.mode == "enroll" and self.count >= 10,
        }
        for name, button in self.buttons.items():
            button.configure(state="normal" if ready and enabled[name] else "disabled")

    def start(self):
        self.mode = "recognize"
        self.submit(self.service.start)
        self.sync_buttons()

    def choose_image(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="选择待识别图片",
            initialdir=str(Path("demo_samples").resolve()) if Path("demo_samples").is_dir() else None,
            filetypes=[("图片", "*.jpg *.jpeg *.png *.webp *.pgm"), ("所有文件", "*.*")],
        )
        if path:
            self.submit(lambda: self.service.image(path), self.show_image)
            self.sync_buttons()

    def show_image(self, result):
        image, faces, _, elapsed = result
        self.photo = ImageTk.PhotoImage(image)
        self.video.configure(image=self.photo, text="")
        self.status.set(f"检测到 {faces} 张人脸 · 检测和匹配 {elapsed:.1f} ms")

    def enroll(self):
        name = simpledialog.askstring("录入新人脸", "请输入姓名或编号", parent=self.root)
        if not name or not name.strip():
            return
        self.name = name.strip()
        if self.name in self.people.get(0, "end"):
            messagebox.showinfo("身份已存在", "请使用其他姓名或编号。")
            return
        self.count = 0
        self.capture = False
        self.mode = "enroll"
        self.submit(self.service.begin)
        self.sync_buttons()

    def take(self):
        self.capture = True

    def stop(self):
        self.mode = "stopping"
        self.capture = False
        self.status.set("正在停止…")
        self.sync_buttons()

    def save(self):
        self.mode = "saving"
        self.capture = False
        self.status.set("正在保存…")
        self.sync_buttons()

    def saved(self, names):
        self.refresh(names)
        self.mode = "stopping"

    def stopped(self, _):
        self.mode = "idle"
        self.video.configure(image="", text="摄像头预览")
        self.status.set("就绪")

    def delete(self):
        selection = self.people.curselection()
        if selection:
            name = self.people.get(selection[0])
            if messagebox.askyesno("删除身份", f"删除 {name} 的全部录入样本？"):
                self.submit(lambda: self.service.delete(name), self.refresh)
                self.sync_buttons()

    def update_frame(self, result):
        if self.mode not in ("enroll", "recognize"):
            return
        image, faces, self.count, elapsed = result
        self.photo = ImageTk.PhotoImage(image)
        self.video.configure(image=self.photo, text="")
        if self.mode == "enroll":
            self.status.set(f"{self.name} · 已采集 {self.count}/20 张 · 请保持画面中只有一张脸，至少采集 10 张")
        else:
            self.status.set(f"检测到 {faces} 张人脸 · 本帧检测和匹配 {elapsed:.1f} ms")

    def tick(self):
        if self.pending is not None and self.pending.done():
            pending, callback = self.pending, self.callback
            self.pending = None
            try:
                result = pending.result()
                if callback:
                    callback(result)
            except Exception as error:
                if self.service and self.mode != "idle":
                    self.mode = "stopping"
                self.status.set(str(error))
                messagebox.showerror("操作失败", str(error))
        if self.pending is None and self.service:
            if self.mode == "stopping":
                self.submit(self.service.stop, self.stopped)
            elif self.mode == "saving":
                self.submit(lambda: self.service.save(self.name), self.saved)
            elif self.mode in ("enroll", "recognize"):
                enrolling = self.mode == "enroll"
                capture, self.capture = self.capture, False
                self.submit(lambda: self.service.frame(enrolling, capture), self.update_frame)
        self.sync_buttons()
        self.root.after(25, self.tick)

    def close(self):
        if self.service:
            self.worker.submit(self.service.close)
        elif self.pending:
            future = self.pending
            self.worker.submit(lambda: future.result().close())
        self.worker.shutdown(wait=False)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--database", default="faces.sqlite3")
    parser.add_argument("--image", type=Path, help="Open a demonstration image on startup")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--camera-backend", choices=("auto", "msmf", "dshow"), default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image-threshold", type=float, default=.85)
    args = parser.parse_args()
    if not 0 <= args.image_threshold <= 1:
        parser.error("--image-threshold must be between 0 and 1")
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    root = tk.Tk()
    app = App(root, args)
    root.after(25, app.tick)
    root.mainloop()


if __name__ == "__main__":
    main()
