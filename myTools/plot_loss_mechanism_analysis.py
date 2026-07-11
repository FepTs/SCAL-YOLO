from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(r"E:\Project\yolo\yolov11\ultralytics-8.3.20")
DEFAULT_OUT_PATH = ROOT / "results" / "loss_function_mechanism_analysis.png"

GT_BOX = np.array([56.0, 56.0, 72.0, 72.0])
CIoU_RESULT = {"mAP50": 0.758, "mAP50-95": 0.547}
TEST_RESULTS = {
    "NWD": {"mAP50": 0.760, "mAP50-95": 0.544},
    "ACW-0.2": {"mAP50": 0.766, "mAP50-95": 0.548},
    "ACW-0.3": {"mAP50": 0.769, "mAP50-95": 0.549},
    "ACW-0.4": {"mAP50": 0.764, "mAP50-95": 0.548},
}


def xywh_to_xyxy(cx: np.ndarray | float, cy: np.ndarray | float, w: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), axis=-1)


def ciou_similarity(boxes: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    b1_x1, b1_y1, b1_x2, b1_y2 = [boxes[..., i] for i in range(4)]
    b2_x1, b2_y1, b2_x2, b2_y2 = gt

    inter_w = np.maximum(0.0, np.minimum(b1_x2, b2_x2) - np.maximum(b1_x1, b2_x1))
    inter_h = np.maximum(0.0, np.minimum(b1_y2, b2_y2) - np.maximum(b1_y1, b2_y1))
    inter = inter_w * inter_h

    w1 = np.maximum(b1_x2 - b1_x1, eps)
    h1 = np.maximum(b1_y2 - b1_y1, eps)
    w2 = max(b2_x2 - b2_x1, eps)
    h2 = max(b2_y2 - b2_y1, eps)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    c1x = (b1_x1 + b1_x2) / 2
    c1y = (b1_y1 + b1_y2) / 2
    c2x = (b2_x1 + b2_x2) / 2
    c2y = (b2_y1 + b2_y2) / 2
    rho2 = (c1x - c2x) ** 2 + (c1y - c2y) ** 2

    cw = np.maximum(b1_x2, b2_x2) - np.minimum(b1_x1, b2_x1)
    ch = np.maximum(b1_y2, b2_y2) - np.minimum(b1_y1, b2_y1)
    c2 = cw**2 + ch**2 + eps

    v = (4 / np.pi**2) * (np.arctan(w2 / h2) - np.arctan(w1 / h1)) ** 2
    alpha = v / (v - iou + 1 + eps)
    return iou - (rho2 / c2 + v * alpha)


def nwd_similarity(boxes: np.ndarray, gt: np.ndarray, constant: float = 12.8, eps: float = 1e-6) -> np.ndarray:
    b1_x1, b1_y1, b1_x2, b1_y2 = [boxes[..., i] for i in range(4)]
    b2_x1, b2_y1, b2_x2, b2_y2 = gt
    b1_cx = (b1_x1 + b1_x2) / 2
    b1_cy = (b1_y1 + b1_y2) / 2
    b1_w = b1_x2 - b1_x1
    b1_h = b1_y2 - b1_y1
    b2_cx = (b2_x1 + b2_x2) / 2
    b2_cy = (b2_y1 + b2_y2) / 2
    b2_w = b2_x2 - b2_x1
    b2_h = b2_y2 - b2_y1
    w2_sq = (b1_cx - b2_cx) ** 2 + (b1_cy - b2_cy) ** 2 + ((b1_w - b2_w) / 2) ** 2 + ((b1_h - b2_h) / 2) ** 2
    return np.exp(-np.sqrt(w2_sq + eps) / constant)


def acw_similarity(boxes: np.ndarray, gt: np.ndarray, alpha: float, eps: float = 1e-7) -> np.ndarray:
    b1_x1, b1_y1, b1_x2, b1_y2 = [boxes[..., i] for i in range(4)]
    b2_x1, b2_y1, b2_x2, b2_y2 = gt
    b1_w = b1_x2 - b1_x1
    b1_h = b1_y2 - b1_y1
    b2_w = b2_x2 - b2_x1
    b2_h = b2_y2 - b2_y1
    b1_cx = b1_x1 + b1_w * 0.5
    b1_cy = b1_y1 + b1_h * 0.5
    b2_cx = b2_x1 + b2_w * 0.5
    b2_cy = b2_y1 + b2_h * 0.5

    d_center = (b1_cx - b2_cx) ** 2 + (b1_cy - b2_cy) ** 2
    dw = b1_w - b2_w
    dh = b1_h - b2_h
    penalty_w = np.where(dw > 0, alpha * dw**2, dw**2)
    penalty_h = np.where(dh > 0, alpha * dh**2, dh**2)
    mw2_sq = d_center + (penalty_w + penalty_h) * 0.25

    cw = np.maximum(b1_x2, b2_x2) - np.minimum(b1_x1, b2_x1)
    ch = np.maximum(b1_y2, b2_y2) - np.minimum(b1_y1, b2_y1)
    c2 = cw**2 + ch**2 + eps
    return np.exp(-np.sqrt(np.maximum(mw2_sq, 0.0) + eps) / np.sqrt(c2))


def loss_curves(scale: np.ndarray) -> dict[str, np.ndarray]:
    gt_w = GT_BOX[2] - GT_BOX[0]
    gt_h = GT_BOX[3] - GT_BOX[1]
    cx = (GT_BOX[0] + GT_BOX[2]) / 2
    cy = (GT_BOX[1] + GT_BOX[3]) / 2
    boxes = xywh_to_xyxy(cx, cy, gt_w * scale, gt_h * scale)

    ciou = ciou_similarity(boxes, GT_BOX)
    nwd = 0.5 * ciou + 0.5 * nwd_similarity(boxes, GT_BOX)
    return {
        "CIoU": 1 - ciou,
        "NWD omega=0.5": 1 - nwd,
        "ACW alpha=0.2": 1 - acw_similarity(boxes, GT_BOX, 0.2),
        "ACW alpha=0.3": 1 - acw_similarity(boxes, GT_BOX, 0.3),
        "ACW alpha=0.4": 1 - acw_similarity(boxes, GT_BOX, 0.4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot mechanism analysis for CIoU, NWD and ACW-Loss.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output image path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )

    colors = {
        "CIoU": "#4C78A8",
        "NWD omega=0.5": "#72B7B2",
        "ACW alpha=0.2": "#F58518",
        "ACW alpha=0.3": "#54A24B",
        "ACW alpha=0.4": "#B279A2",
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.05))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.30, wspace=0.32)

    scale = np.linspace(0.5, 1.5, 241)
    curves = loss_curves(scale)
    response_labels = ("CIoU", "NWD omega=0.5", "ACW alpha=0.3")
    for label in response_labels:
        values = curves[label]
        axes[0].plot(
            scale, values, color=colors[label], linewidth=2.2 if label == "ACW alpha=0.3" else 1.55, label=label
        )
    axes[0].axvline(1.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[0].set_title("(a) Scale Response", fontsize=10)
    axes[0].set_xlabel("Predicted / GT scale", fontsize=9)
    axes[0].set_ylabel("Regression loss", fontsize=9)
    axes[0].grid(True, linestyle="--", linewidth=0.55, alpha=0.45)

    z = np.linspace(-0.5, 0.5, 241)
    axes[1].plot(z, z**2, color="#666666", linestyle="--", linewidth=1.65, label="Symmetric $z^2$")
    for alpha in (0.2, 0.3, 0.4):
        label = f"ACW alpha={alpha}"
        penalty = np.where(z > 0, alpha * z**2, z**2)
        axes[1].plot(z, penalty, color=colors[label], linewidth=2.2 if alpha == 0.3 else 1.55, label=label)
    axes[1].axvline(0.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[1].set_title("(b) Shape Penalty Function", fontsize=10)
    axes[1].set_xlabel("Shape error z", fontsize=9)
    axes[1].set_ylabel("Penalty $\\psi(z)$", fontsize=9)
    axes[1].grid(True, linestyle="--", linewidth=0.55, alpha=0.45)

    methods = list(TEST_RESULTS)
    x = np.arange(len(methods))
    width = 0.34
    map50_gain = [(TEST_RESULTS[m]["mAP50"] - CIoU_RESULT["mAP50"]) * 100 for m in methods]
    map5095_gain = [(TEST_RESULTS[m]["mAP50-95"] - CIoU_RESULT["mAP50-95"]) * 100 for m in methods]
    axes[2].bar(x - width / 2, map50_gain, width, label="mAP@0.5", color="#4C78A8", alpha=0.88)
    axes[2].bar(x + width / 2, map5095_gain, width, label="mAP@0.5:0.95", color="#54A24B", alpha=0.88)
    axes[2].axhline(0.0, color="#666666", linewidth=0.8)
    axes[2].set_title("(c) Test Gain over CIoU", fontsize=10)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(methods, fontsize=8)
    axes[2].set_ylabel("Gain (percentage point)", fontsize=9)
    axes[2].grid(True, axis="y", linestyle="--", linewidth=0.55, alpha=0.45)
    axes[2].legend(loc="upper left", fontsize=8, frameon=False)

    for ax in axes:
        ax.tick_params(axis="both", labelsize=8)

    handles0, labels0 = axes[0].get_legend_handles_labels()
    handles1, labels1 = axes[1].get_legend_handles_labels()
    by_label = dict(zip(labels0 + labels1, handles0 + handles1))
    fig.legend(
        by_label.values(),
        by_label.keys(),
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8.2,
        bbox_to_anchor=(0.5, 0.055),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved figure to {args.out}")


if __name__ == "__main__":
    main()
