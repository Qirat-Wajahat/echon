"""Facial-movement features for the face-emotion model.

Runs MediaPipe Face Landmarker (the same model the browser runs) over the
RAF-DB and FER2013 photographs and stores its 52 "blendshapes": how far each
facial movement is active (smile, brow raise, jaw drop...). ECHON's classifier
reads only these movements - never identity, skin colour or the picture itself.

    python ml/scripts/extract_face_features.py --dataset raf_db --split train --shard 0/3
Needs requirements-train.txt. Output: ml/data/external/face_feat/*.npz
"""

import argparse
import io
import os

import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTERNAL = os.path.join(ROOT, "ml", "data", "external")
MODEL = os.path.join(EXTERNAL, "models", "face", "face_landmarker.task")


NAMES: list[str] = []  # the detector's own order, saved with the features


def landmarker():
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=open(MODEL, "rb").read()), output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))


def read(detector, rgb: np.ndarray):
    """(52 blendshape scores, face points) or None when no face is found."""
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not result.face_blendshapes:
        return None
    NAMES[:] = [c.category_name for c in result.face_blendshapes[0]][:52]
    return ([c.score for c in result.face_blendshapes[0]][:52],
            face_points(np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]]), rgb.shape[1], rgb.shape[0]))


# Points on the brows, eyes, nose, lips and jaw (MediaPipe's face-mesh numbers).
KEY_POINTS = sorted({
    70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285,
    33, 160, 158, 133, 153, 144, 159, 145, 362, 385, 387, 263, 373, 380, 386, 374, 468, 473,
    1, 2, 98, 327, 129, 358, 48, 278, 168, 6, 195, 9, 8,
    61, 291, 0, 17, 13, 14, 78, 308, 37, 267, 40, 270, 39, 269, 185, 409, 146, 375, 91, 321, 181, 405, 84, 314,
    81, 311, 82, 312, 87, 317, 178, 402, 95, 324, 88, 318, 80, 310, 191, 415,
    152, 148, 377, 176, 400, 149, 378, 150, 379, 172, 397, 58, 288, 199, 200, 18, 164,
    50, 280, 205, 425, 206, 426, 207, 427, 187, 411, 117, 346, 118, 347})


def face_points(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """KEY_POINTS in the face's own frame, so head position, distance and turn
    drop out: x along the eyes, y down the nose, unit = distance between the
    outer eye corners. The three anchors sit on bone and do not move with
    expression. frontend/js/face.js does the same arithmetic."""
    points = points * [width, height, width]
    left, right, bridge, base = points[33], points[263], points[168], points[2]
    unit = np.linalg.norm(right - left)
    x = (right - left) / unit
    down = base - bridge
    y = down - x * down.dot(x)
    y = y / np.linalg.norm(y)
    axes = np.stack([x, y, np.cross(x, y)])
    return ((points[KEY_POINTS] - (left + right) / 2) @ axes.T / unit).reshape(-1)


def framed(image: Image.Image) -> np.ndarray:
    """Dataset photos are tight face crops; the detector expects some margin."""
    image = image.convert("RGB").resize((256, 256), Image.BICUBIC)
    canvas = Image.new("RGB", (400, 400), (110, 110, 110))
    canvas.paste(image, (72, 72))
    return np.array(canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["raf_db", "fer2013"], required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    table = pd.read_parquet(os.path.join(EXTERNAL, args.dataset, f"{args.split}.parquet"))
    table = table.iloc[shard::shards]
    detector = landmarker()
    shapes, points, labels = [], [], []
    for count, (image, label) in enumerate(zip(table["image"], table["label"]), 1):
        found = read(detector, framed(Image.open(io.BytesIO(image["bytes"]))))
        if found:
            shapes.append(found[0]), points.append(found[1]), labels.append(label)
        if count % 2000 == 0:
            print(args.dataset, args.split, args.shard, count, "faces", len(labels), flush=True)
    out = os.path.join(EXTERNAL, "face_feat")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, f"{args.dataset}_{args.split}_{shard}.npz"), shapes=np.float32(shapes),
                        points=np.float16(points), label=np.array(labels), total=len(table),
                        names=np.array(NAMES), point_ids=np.array(KEY_POINTS))
    print("saved", args.dataset, args.split, args.shard, len(labels), "of", len(table), flush=True)


if __name__ == "__main__":
    main()
