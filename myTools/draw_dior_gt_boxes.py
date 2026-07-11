"""
Draw DIOR YOLO-format ground-truth boxes on selected test images.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "img" / "testimg"
DEFAULT_LABEL_DIR = Path(r"E:\Project\yolo\dataset\DIOR\test\labels")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "img" / "testimg_label"

DIOR_NAMES = [
    "airplane",
    "airport",
    "baseballfield",
    "basketballcourt",
    "bridge",
    "chimney",
    "dam",
    "Expressway-Service-area",
    "Expressway-toll-station",
    "golffield",
    "groundtrackfield",
    "harbor",
    "overpass",
    "ship",
    "stadium",
    "storagetank",
    "tenniscourt",
    "trainstation",
    "vehicle",
    "windmill",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(image_dir: Path) -> Iterable[Path]:
    for path in sorted(image_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def color_for_class(cls_id: int) -> tuple[int, int, int]:
    if cls_id == 11:
        rng = np.random.default_rng(cls_id + 2041)
    else:
        rng = np.random.default_rng(cls_id + 2026)
    color = rng.integers(64, 256, size=3).tolist()
    return int(color[0]), int(color[1]), int(color[2])


def yolo_to_xyxy(
    xc: float,
    yc: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    x1 = int(round((xc - bw / 2.0) * img_w))
    y1 = int(round((yc - bh / 2.0) * img_h))
    x2 = int(round((xc + bw / 2.0) * img_w))
    y2 = int(round((yc + bh / 2.0) * img_h))
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(0, min(img_w - 1, x2))
    y2 = max(0, min(img_h - 1, y2))
    return x1, y1, x2, y2


def draw_text_box(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float,
    thickness: int,
) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    y_top = max(0, y - th - baseline - 4)
    cv2.rectangle(image, (x, y_top), (x + tw + 6, y_top + th + baseline + 4), color, -1)
    cv2.putText(
        image,
        text,
        (x + 3, y_top + th + 1),
        font,
        scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )


def draw_labels(image_path: Path, label_path: Path, output_path: Path) -> tuple[int, bool]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    img_h, img_w = image.shape[:2]
    line_thickness = max(2, round(min(img_h, img_w) / 320))
    text_scale = max(0.45, min(img_h, img_w) / 900)
    box_count = 0
    has_label_file = label_path.exists()

    if has_label_file:
        for line_no, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 5:
                print(f"[WARN] Skip malformed line {line_no} in {label_path}: {raw_line}")
                continue

            try:
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
            except ValueError:
                print(f"[WARN] Skip unparsable line {line_no} in {label_path}: {raw_line}")
                continue

            x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h)
            if x2 <= x1 or y2 <= y1:
                print(f"[WARN] Skip invalid box line {line_no} in {label_path}: {raw_line}")
                continue

            color = color_for_class(cls_id)
            name = DIOR_NAMES[cls_id] if 0 <= cls_id < len(DIOR_NAMES) else f"class-{cls_id}"
            label = f"{cls_id}:{name}"
            cv2.rectangle(image, (x1, y1), (x2, y2), color, line_thickness)
            draw_text_box(image, label, (x1, max(line_thickness + 2, y1)), color, text_scale, 1)
            box_count += 1
    else:
        cv2.putText(
            image,
            "No matching label file",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            lineType=cv2.LINE_AA,
        )

    cv2.imwrite(str(output_path), image)
    return box_count, has_label_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw YOLO labels on DIOR test images.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="Directory containing test images.")
    parser.add_argument(
        "--label-dir", type=Path, default=DEFAULT_LABEL_DIR, help="Directory containing YOLO txt labels."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory to save visualized images."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    images = list(iter_images(args.image_dir))
    if not images:
        raise FileNotFoundError(f"No images found in {args.image_dir}")

    missing = 0
    total_boxes = 0
    for image_path in images:
        label_path = args.label_dir / f"{image_path.stem}.txt"
        output_path = args.output_dir / image_path.name
        count, has_label = draw_labels(image_path, label_path, output_path)
        total_boxes += count
        missing += 0 if has_label else 1
        print(f"[OK] {image_path.name}: boxes={count}, label={'yes' if has_label else 'missing'}")

    print(f"Done. images={len(images)}, boxes={total_boxes}, missing_labels={missing}, output={args.output_dir}")


if __name__ == "__main__":
    main()
