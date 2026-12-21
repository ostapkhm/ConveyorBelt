"""Pick the crop for a camera, in the format env.processor.image_preprocessing.crop_params_dict expects.

LeRobot's ImageCropResizeProcessorStep crops the full-resolution frame with
    F.crop(image, top, left, height, width)
and then resizes it to resize_size (128x128 here), under the key "observation.images.<camera>".
The crop must be fixed before recording: the dataset stores the processed (cropped, resized) images.

Opens the camera with the settings from env_config.json (index, resolution, fps, fourcc), lets you
drag a rectangle (Enter/Space to confirm, c to redo), shows what the policy will see at the final
resolution, and prints the line to paste into BOTH configs (env_config.json and train_config.json).

Stop run_env / the actor first: the camera can only be opened by one process.

Run from the repo root:
    uv run experiments/hil-serl/select_crop.py [--camera top] [--square]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "configs" / "env_config.json"
WARMUP_FRAMES = 30  # auto exposure / white balance settle
PREVIEW_SCALE = 4  # show the resized image this many times larger


def open_camera(cam):
    cap = cv2.VideoCapture(cam["index_or_path"])
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {cam['index_or_path']} (in use by another process?)")
    if cam.get("fourcc"):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam["fourcc"]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    cap.set(cv2.CAP_PROP_FPS, cam["fps"])
    return cap


def grab(cap):
    for _ in range(WARMUP_FRAMES):
        cap.read()
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("camera returned no frame")
    return frame


def make_square(x, y, w, h, img_w, img_h):
    """Grow the shorter side around the centre so the 128x128 resize does not squash the image."""
    side = min(max(w, h), img_w, img_h)
    cx, cy = x + w / 2, y + h / 2
    x = int(np.clip(round(cx - side / 2), 0, img_w - side))
    y = int(np.clip(round(cy - side / 2), 0, img_h - side))
    return x, y, side, side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="side", help="camera name in env.robot.cameras")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--square", action="store_true", help="force a square crop (no aspect distortion)")
    args = ap.parse_args()

    env = json.loads(Path(args.config).read_text())["env"]
    cam = env["robot"]["cameras"][args.camera]
    size = env["processor"]["image_preprocessing"]["resize_size"]  # [height, width]
    key = f"observation.images.{args.camera}"

    cap = open_camera(cam)
    frame = grab(cap)
    img_h, img_w = frame.shape[:2]
    print(f"{args.camera}: {img_w}x{img_h} from {cam['index_or_path']}, resized to {size[1]}x{size[0]}")
    if (img_w, img_h) != (cam["width"], cam["height"]):
        print(f"WARNING: config asks for {cam['width']}x{cam['height']}, camera delivered {img_w}x{img_h}")

    while True:
        win = f"{args.camera}: drag the workspace, Enter/Space confirm, c redo"
        x, y, w, h = cv2.selectROI(win, frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(win)
        if w == 0 or h == 0:
            cap.release()
            raise SystemExit("no rectangle selected")
        if args.square:
            x, y, w, h = make_square(x, y, w, h, img_w, img_h)

        # what the policy sees: crop, resize to resize_size (same order as ImageCropResizeProcessorStep)
        policy = cv2.resize(frame[y:y + h, x:x + w], (size[1], size[0]), interpolation=cv2.INTER_AREA)
        preview = cv2.resize(policy, (size[1] * PREVIEW_SCALE, size[0] * PREVIEW_SCALE),
                             interpolation=cv2.INTER_NEAREST)
        boxed = frame.copy()
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imshow("full frame (green = crop)", boxed)
        cv2.imshow(f"policy view {size[1]}x{size[0]} (x{PREVIEW_SCALE}): Enter accept, r redo, n new frame", preview)
        print(f"crop top={y} left={x} height={h} width={w}  (aspect {w / h:.2f}, squashed to 1.00 by the resize)")

        k = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        if k == ord("n"):
            frame = grab(cap)
            continue
        if k in (13, 10, 32):  # Enter / Space
            break

    cap.release()
    print("\nPaste into env.processor.image_preprocessing in BOTH configs:")
    print(f'"crop_params_dict": {{"{key}": [{y}, {x}, {h}, {w}]}}')
    print("\n(order is [top, left, height, width]; keep the wrist camera uncropped)")


if __name__ == "__main__":
    main()
