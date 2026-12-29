import argparse
from pathlib import Path
from uuid import uuid4

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    count = sum(p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") for p in args.folder.iterdir())
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError("无法打开摄像头")
        while count < 20:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("摄像头读取失败")
            preview = frame.copy()
            cv2.putText(preview, f"{count}/20 | SPACE: capture | ESC: quit", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (50, 255, 100), 2)
            cv2.imshow("Collect training images", preview)
            key = cv2.waitKey(20) & 255
            if key == 27:
                break
            if key == 32:
                ok, encoded = cv2.imencode(".jpg", frame)
                if ok:
                    (args.folder / f"{uuid4().hex}.jpg").write_bytes(encoded.tobytes())
                    count += 1
        print(f"{args.folder}: {count} images")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
