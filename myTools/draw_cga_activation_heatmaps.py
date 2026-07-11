"""
Generate feature-activation heatmaps for YOLO11 baseline and CGA-enhanced models.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO


DEFAULT_IMAGE_DIR = PROJECT_ROOT / "img" / "testimg"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "img" / "testimg_hotmap"
DEFAULT_BASELINE_WEIGHTS = PROJECT_ROOT / "runs" / "train" / "DIOR_baseline" / "weights" / "best.pt"
DEFAULT_CGA_WEIGHTS = PROJECT_ROOT / "runs" / "train" / "DIOR_MLC_ACW" / "weights" / "best.pt"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class ActivationCapture:
    def __init__(self, model: YOLO, mode: str) -> None:
        self.model = model
        self.mode = mode
        self.handles: list[Any] = []
        self.features: list[torch.Tensor] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        detect = self.model.model.model[-1]

        if self.mode == "detect_input":

            def pre_hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
                self.features.clear()
                if not inputs:
                    return
                feature_list = inputs[0]
                if isinstance(feature_list, (list, tuple)):
                    self.features.extend([feat.detach().cpu() for feat in feature_list if torch.is_tensor(feat)])
                elif torch.is_tensor(feature_list):
                    self.features.append(feature_list.detach().cpu())

            self.handles.append(detect.register_forward_pre_hook(pre_hook))
            return

        if self.mode == "cga_output":
            if not hasattr(detect, "cga"):
                raise AttributeError(
                    "The selected improved model does not expose detect.cga. "
                    "Please pass weights trained with Detect_CGA."
                )

            def make_hook() -> Any:
                def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                    if torch.is_tensor(output):
                        self.features.append(output.detach().cpu())

                return hook

            for block in detect.cga:
                self.handles.append(block.register_forward_hook(make_hook()))
            return

        raise ValueError(f"Unsupported capture mode: {self.mode}")

    def clear(self) -> None:
        self.features.clear()

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def iter_images(image_dir: Path) -> list[Path]:
    return [path for path in sorted(image_dir.iterdir()) if path.is_file() and path.suffix.lower() in IMAGE_EXTS]


def normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    arr -= arr.min()
    max_value = arr.max()
    if max_value > 1e-6:
        arr /= max_value
    return arr


def features_to_heatmap(features: list[torch.Tensor], image_shape: tuple[int, int]) -> np.ndarray:
    if not features:
        raise RuntimeError("No feature maps were captured. Check model hooks and input image.")

    out_h, out_w = image_shape
    maps: list[np.ndarray] = []

    for feature in features:
        if feature.ndim != 4:
            continue
        fmap = feature[0].float().abs().mean(dim=0).numpy()
        fmap = normalize_map(fmap)
        fmap = cv2.resize(fmap, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        maps.append(fmap)

    if not maps:
        raise RuntimeError("Captured features had unsupported shapes.")

    heatmap = normalize_map(np.mean(maps, axis=0))
    return heatmap


def overlay_heatmap(
    image_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_bgr, 1.0 - alpha, colored, alpha, 0)
    return colored, overlay


def put_panel_title(image: np.ndarray, title: str) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    scale = max(0.55, min(h, w) / 900)
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(canvas, (0, 0), (tw + 18, th + baseline + 14), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        title,
        (9, th + 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return canvas


def run_model_and_capture(
    model: YOLO,
    capture: ActivationCapture,
    image_path: Path,
    imgsz: int,
    device: str | None,
) -> list[torch.Tensor]:
    capture.clear()
    with torch.no_grad():
        model.predict(
            source=str(image_path),
            imgsz=imgsz,
            device=device,
            verbose=False,
            save=False,
        )
    return list(capture.features)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw baseline/CGA activation heatmaps for selected test images.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR, help="Directory containing test images.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory to save heatmap images.")
    parser.add_argument(
        "--baseline-weights", type=Path, default=DEFAULT_BASELINE_WEIGHTS, help="YOLO baseline weights."
    )
    parser.add_argument(
        "--cga-weights", type=Path, default=DEFAULT_CGA_WEIGHTS, help="Detect_CGA or full improved weights."
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument(
        "--device", default="cuda:0", help="Inference device, e.g. cuda:0 or cpu. Default lets Ultralytics choose."
    )
    parser.add_argument("--alpha", type=float, default=0.45, help="Heatmap overlay opacity.")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N images. 0 means all images.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    images = iter_images(args.image_dir)
    if args.limit and args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise FileNotFoundError(f"No images found in {args.image_dir}")
    if not args.baseline_weights.exists():
        raise FileNotFoundError(f"Baseline weights not found: {args.baseline_weights}")
    if not args.cga_weights.exists():
        raise FileNotFoundError(f"CGA/Ours weights not found: {args.cga_weights}")

    baseline_model = YOLO(str(args.baseline_weights))
    cga_model = YOLO(str(args.cga_weights))

    baseline_capture = ActivationCapture(baseline_model, mode="detect_input")
    cga_capture = ActivationCapture(cga_model, mode="cga_output")

    try:
        for image_path in images:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"[WARN] Failed to read image: {image_path}")
                continue

            img_h, img_w = image.shape[:2]
            baseline_features = run_model_and_capture(
                baseline_model,
                baseline_capture,
                image_path,
                imgsz=args.imgsz,
                device=args.device,
            )
            cga_features = run_model_and_capture(
                cga_model,
                cga_capture,
                image_path,
                imgsz=args.imgsz,
                device=args.device,
            )

            baseline_map = features_to_heatmap(baseline_features, (img_h, img_w))
            cga_map = features_to_heatmap(cga_features, (img_h, img_w))
            _, baseline_overlay = overlay_heatmap(image, baseline_map, alpha=args.alpha)
            _, cga_overlay = overlay_heatmap(image, cga_map, alpha=args.alpha)

            stem = image_path.stem
            baseline_path = args.output_dir / f"{stem}_baseline_heatmap.jpg"
            cga_path = args.output_dir / f"{stem}_cga_heatmap.jpg"
            compare_path = args.output_dir / f"{stem}_compare.jpg"

            cv2.imwrite(str(baseline_path), baseline_overlay)
            cv2.imwrite(str(cga_path), cga_overlay)

            panel_original = put_panel_title(image, "Original")
            panel_baseline = put_panel_title(baseline_overlay, "YOLO11n")
            panel_cga = put_panel_title(cga_overlay, "CGA / Ours")
            compare = np.concatenate([panel_original, panel_baseline, panel_cga], axis=1)
            cv2.imwrite(str(compare_path), compare)
            print(f"[OK] {image_path.name} -> {compare_path.name}")
    finally:
        baseline_capture.close()
        cga_capture.close()

    print(f"Done. images={len(images)}, output={args.output_dir}")


if __name__ == "__main__":
    main()
