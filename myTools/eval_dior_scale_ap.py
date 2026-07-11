"""Evaluate DIOR APs, APm, and APl with the native Ultralytics validator.
python myTools/eval_dior_scale_ap.py --weights runs/train/ablation_DIOR/DIOR_baseline/weights/best.pt --imgsz=640
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils import LOGGER  # noqa: E402
from ultralytics.utils.metrics import box_iou, compute_ap  # noqa: E402


AREA_RANGES = {
    "small": (0.0, float(32**2)),
    "medium": (float(32**2), float(96**2)),
    "large": (float(96**2), float("inf")),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Detection checkpoint, for example best.pt.")
    parser.add_argument("--data", type=Path, default=r"E:/Project/yolo/dataset/DIOR/data.yaml", help="Ultralytics DIOR data.yaml.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size.")
    parser.add_argument("--workers", type=int, default=2, help="Data-loader workers.")
    parser.add_argument("--device", default="0", help="CUDA device such as 0, or cpu.")
    parser.add_argument("--conf", type=float, default=0.01, help="Confidence floor used to build PR curves.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections retained per image.")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference on supported CUDA devices.")
    parser.add_argument("--verbose", action="store_true", help="Print class-wise standard metrics.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/scale_ap"),
        help="Validation directory and destination for scale_ap_results.json.",
    )
    return parser.parse_args()


def _empty_scale_stats() -> dict[str, list[torch.Tensor]]:
    return {"tp": [], "ignore": [], "conf": [], "pred_cls": [], "target_cls": []}


def _match_ignored_predictions(
    pred_classes: torch.Tensor,
    true_classes: torch.Tensor,
    iou: torch.Tensor,
    eligible_tp: torch.Tensor,
    thresholds: torch.Tensor,
) -> torch.Tensor:
    """Match out-of-range targets after eligible matches have taken priority."""
    correct = np.zeros_like(eligible_tp.cpu().numpy(), dtype=bool)
    if pred_classes.numel() == 0 or true_classes.numel() == 0:
        return torch.as_tensor(correct, device=pred_classes.device)

    valid_iou = (iou * (true_classes[:, None] == pred_classes)).cpu().numpy()
    eligible_tp_numpy = eligible_tp.cpu().numpy()
    for iou_index, threshold in enumerate(thresholds.cpu().tolist()):
        available = np.flatnonzero(~eligible_tp_numpy[:, iou_index])
        if available.size == 0:
            continue
        matches = np.array(np.nonzero(valid_iou[:, available] >= threshold)).T
        if matches.shape[0]:
            matches[:, 1] = available[matches[:, 1]]
            if matches.shape[0] > 1:
                matches = matches[valid_iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), iou_index] = True
    return torch.as_tensor(correct, dtype=torch.bool, device=pred_classes.device)


def _scale_average_precision(stats: dict[str, list[torch.Tensor]]) -> dict[str, float | int]:
    """Calculate AP while excluding detections ignored for a given area and IoU."""
    arrays = {key: torch.cat(value, 0).cpu().numpy() for key, value in stats.items()}
    target_cls = arrays["target_cls"].astype(int)
    unique_classes, target_counts = np.unique(target_cls, return_counts=True)
    if unique_classes.size == 0:
        return {"AP50:95": float("nan"), "AP50": float("nan"), "AP75": float("nan"), "objects": 0}

    order = np.argsort(-arrays["conf"])
    tp = arrays["tp"][order]
    ignore = arrays["ignore"][order]
    pred_cls = arrays["pred_cls"][order].astype(int)
    ap = np.zeros((unique_classes.size, tp.shape[1]), dtype=np.float64)

    for class_index, class_id in enumerate(unique_classes):
        class_predictions = pred_cls == class_id
        n_labels = target_counts[class_index]
        for iou_index in range(tp.shape[1]):
            valid = class_predictions & ~ignore[:, iou_index]
            if not valid.any():
                continue
            true_positive = tp[valid, iou_index].astype(np.float64)
            false_positive = 1.0 - true_positive
            true_positive = np.cumsum(true_positive)
            false_positive = np.cumsum(false_positive)
            recall = true_positive / (n_labels + 1e-16)
            precision = true_positive / (true_positive + false_positive + 1e-16)
            ap[class_index, iou_index] = compute_ap(recall, precision)[0]

    return {
        "AP50:95": float(ap.mean()),
        "AP50": float(ap[:, 0].mean()),
        "AP75": float(ap[:, 5].mean()),
        "objects": int(target_counts.sum()),
        "classes": int(unique_classes.size),
    }


class ScaleAwareDetectionValidator(DetectionValidator):
    """Ultralytics detection validator with COCO-style area-range statistics."""

    def init_metrics(self, model: torch.nn.Module) -> None:
        super().init_metrics(model)
        self.scale_stats = {name: _empty_scale_stats() for name in AREA_RANGES}
        self.scale_results: dict[str, dict[str, float | int]] = {}

    def _update_one_scale(
        self,
        name: str,
        predn: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_classes: torch.Tensor,
    ) -> None:
        lower, upper = AREA_RANGES[name]
        gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp_(min=0) * (
            gt_boxes[:, 3] - gt_boxes[:, 1]
        ).clamp_(min=0)
        eligible = (gt_area >= lower) & (gt_area < upper)

        n_predictions = len(predn)
        tp = torch.zeros(n_predictions, self.niou, dtype=torch.bool, device=self.device)
        ignore = torch.zeros_like(tp)

        if n_predictions:
            pred_area = (predn[:, 2] - predn[:, 0]).clamp_(min=0) * (
                predn[:, 3] - predn[:, 1]
            ).clamp_(min=0)
            pred_outside = ~((pred_area >= lower) & (pred_area < upper))

            if eligible.any():
                tp = self._process_batch(predn, gt_boxes[eligible], gt_classes[eligible])

            ineligible = ~eligible
            if ineligible.any():
                ignored_iou = box_iou(gt_boxes[ineligible], predn[:, :4])
                ignored_classes = gt_classes[ineligible]
                ignore = _match_ignored_predictions(
                    predn[:, 5], ignored_classes, ignored_iou, tp, self.iouv
                )

            ignore |= (~tp) & pred_outside[:, None]
            ignore &= ~tp

        scale_stats = self.scale_stats[name]
        scale_stats["tp"].append(tp)
        scale_stats["ignore"].append(ignore)
        scale_stats["conf"].append(predn[:, 4])
        scale_stats["pred_cls"].append(predn[:, 5])
        scale_stats["target_cls"].append(gt_classes[eligible])

    def update_metrics(self, preds: list[torch.Tensor], batch: dict[str, Any]) -> None:
        super().update_metrics(preds, batch)
        for image_index, pred in enumerate(preds):
            prepared = self._prepare_batch(image_index, batch)
            gt_classes = prepared["cls"]
            gt_boxes = prepared["bbox"]
            predn = self._prepare_pred(pred, prepared) if len(pred) else pred.clone()
            for name in AREA_RANGES:
                self._update_one_scale(name, predn, gt_boxes, gt_classes)

    def get_stats(self) -> dict[str, float]:
        standard_results = super().get_stats()
        all_stats = {
            "tp": self.stats["tp"],
            "ignore": [torch.zeros_like(value) for value in self.stats["tp"]],
            "conf": self.stats["conf"],
            "pred_cls": self.stats["pred_cls"],
            "target_cls": self.stats["target_cls"],
        }
        all_result = _scale_average_precision(all_stats)
        if not np.isclose(all_result["AP50:95"], self.metrics.box.map, rtol=0.0, atol=1e-12):
            raise RuntimeError(
                "Scale AP aggregation is inconsistent with the native validator: "
                f"{all_result['AP50:95']:.12f} != {self.metrics.box.map:.12f}"
            )
        self.scale_results = {
            "all": all_result,
            **{name: _scale_average_precision(self.scale_stats[name]) for name in AREA_RANGES},
        }
        self.metrics.scale_results = self.scale_results
        return standard_results

    def print_results(self) -> None:
        super().print_results()
        if self.scale_results:
            LOGGER.info(
                "Scale AP (IoU 0.50:0.95): "
                + ", ".join(f"{name}={values['AP50:95']:.4f}" for name, values in self.scale_results.items())
            )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve()
    data = args.data.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights}")
    if not data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")

    model = YOLO(str(weights))
    metrics = model.val(
        validator=ScaleAwareDetectionValidator,
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        half=args.half,
        verbose=args.verbose,
        plots=False,
        save_json=False,
        project=str(output.parent),
        name=output.name,
        exist_ok=True,
    )

    scale_results = metrics.scale_results
    result = {
        "weights": str(weights),
        "data": str(data),
        "split": args.split,
        "imgsz": args.imgsz,
        "max_det": args.max_det,
        "standard_ultralytics_metrics": {
            "Precision": float(metrics.box.mp),
            "Recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50:95": float(metrics.box.map),
        },
        "area_ranges_original_pixels": {
            "small": "area < 32^2",
            "medium": "32^2 <= area < 96^2",
            "large": "area >= 96^2",
        },
        "scale_metrics": {
            "APs": scale_results["small"]["AP50:95"],
            "APm": scale_results["medium"]["AP50:95"],
            "APl": scale_results["large"]["AP50:95"],
            "all_area_consistency_check": scale_results["all"]["AP50:95"],
            "details": scale_results,
        },
    }
    output_file = output / "scale_ap_results.json"
    write_json(output_file, result)

    print("\nValidated metrics")
    print(f"       P: {metrics.box.mp:.4f}")
    print(f"       R: {metrics.box.mr:.4f}")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50:95: {metrics.box.map:.4f}")
    print(f"     APs: {scale_results['small']['AP50:95']:.4f}")
    print(f"     APm: {scale_results['medium']['AP50:95']:.4f}")
    print(f"     APl: {scale_results['large']['AP50:95']:.4f}")
    print(f"Saved scale metrics to: {output_file}")


if __name__ == "__main__":
    main()
