import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm


def mouth_crop(frame, landmarks, width, height, margin=0.55):
    """Crop a stable box centered between FaceMesh lip corners 61 and 291."""
    left, right = landmarks[61], landmarks[291]
    x1, x2 = sorted((left.x * width, right.x * width))
    center_x, center_y = (x1 + x2) / 2, (left.y + right.y) * height / 2
    mouth_width = max(x2 - x1, 8)
    half_width, half_height = mouth_width * (0.5 + margin), mouth_width * (0.32 + margin / 2)
    xa, xb = int(max(0, center_x - half_width)), int(min(width, center_x + half_width))
    ya, yb = int(max(0, center_y - half_height)), int(min(height, center_y + half_height))
    if xb <= xa or yb <= ya:
        return None
    return cv2.resize(cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY), (100, 50))


def extract(video_path, landmarker, timestamp):
    capture = cv2.VideoCapture(video_path)
    crops = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(image, timestamp)
        timestamp += 40  # GRID is 25 fps
        if not result.face_landmarks:
            capture.release()
            return None, timestamp
        crop = mouth_crop(frame, result.face_landmarks[0], frame.shape[1], frame.shape[0])
        if crop is None:
            capture.release()
            return None, timestamp
        crops.append(crop)
    capture.release()
    return (np.stack(crops).astype(np.float32) if crops else None), timestamp


def main():
    parser = argparse.ArgumentParser(description="Extract 100x50 grayscale mouth tensors.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--landmarker", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-per-speaker", type=int, default=None,
                        help="For a quick pipeline test, process at most this many utterances per speaker.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if args.limit_per_speaker:
        selected, counts = [], {}
        for row in rows:
            speaker = row["speaker"]
            if counts.get(speaker, 0) < args.limit_per_speaker:
                selected.append(row)
                counts[speaker] = counts.get(speaker, 0) + 1
        rows = selected
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.landmarker)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )
    kept = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        timestamp = 0
        for row in tqdm(rows, desc="Cropping mouths"):
            output = args.output_dir / row["speaker"] / (Path(row["video_path"]).stem + ".npy")
            output.parent.mkdir(parents=True, exist_ok=True)
            frames, timestamp = extract(row["video_path"], landmarker, timestamp)
            if frames is None:
                continue
            np.save(output, frames)
            row["crop_path"] = str(output.resolve())
            kept.append(row)
    output_manifest = args.manifest.with_name(args.manifest.stem + "_with_crops.csv")
    with open(output_manifest, "w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=[*rows[0].keys(), "crop_path"])
        writer.writeheader()
        writer.writerows(kept)
    print(f"Saved {len(kept)}/{len(rows)} utterances. Manifest: {output_manifest}")


if __name__ == "__main__":
    main()
