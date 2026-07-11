from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(r"E:\Project\yolo\yolov11\ultralytics-8.3.20")
RUN_ROOT = ROOT / "runs" / "train"
DEFAULT_OUT_PATH = ROOT / "results" / "loss_function_training_curves.png"

RUNS = {
    "CIoU": "DIOR_MLC",
    "ACW alpha=0.2": "DIOR_MLC_ACW_0.2",
    "ACW alpha=0.3": "DIOR_MLC_ACW_0.3",
    "ACW alpha=0.4": "DIOR_MLC_ACW_0.4",
    "NWD omega=0.5": "DIOR_MLC_NWD",
}

PLOTS = [
    ("train/box_loss", "Train Box Loss"),
    ("val/box_loss", "Val Box Loss"),
    ("metrics/mAP50(B)", "mAP@0.5"),
    ("metrics/mAP50-95(B)", "mAP@0.5:0.95"),
]


def read_results(run_dir: str) -> pd.DataFrame:
    csv_path = RUN_ROOT / run_dir / "results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing results file: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [col.strip() for col in df.columns]
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training curves for bbox regression loss comparison.")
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

    data = {label: read_results(run_dir) for label, run_dir in RUNS.items()}
    colors = {
        "CIoU": "#4C78A8",
        "ACW alpha=0.2": "#F58518",
        "ACW alpha=0.3": "#54A24B",
        "ACW alpha=0.4": "#B279A2",
        "NWD omega=0.5": "#72B7B2",
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    fig.subplots_adjust(top=0.94, bottom=0.20, hspace=0.42, wspace=0.18)
    axes = axes.ravel()

    for ax, (column, title) in zip(axes, PLOTS):
        for label, df in data.items():
            ax.plot(
                df["epoch"],
                df[column],
                label=label,
                color=colors[label],
                linewidth=1.8 if label == "ACW alpha=0.3" else 1.35,
                alpha=0.95 if label == "ACW alpha=0.3" else 0.82,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.grid(True, linestyle="--", linewidth=0.55, alpha=0.45)
        ax.tick_params(axis="both", labelsize=8)

    axes[0].set_ylabel("Loss", fontsize=9)
    axes[1].set_ylabel("Loss", fontsize=9)
    axes[2].set_ylabel("Score", fontsize=9)
    axes[3].set_ylabel("Score", fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.02))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved figure to {args.out}")


if __name__ == "__main__":
    main()
