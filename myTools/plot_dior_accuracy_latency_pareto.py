"""Plot the DIOR accuracy--latency bubble chart."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


MODELS = [
    # name, parameters (M), GFLOPs, FPS, mAP50:95
    ("YOLOv5n", 1.9, 4.5, 482.5, 0.495),
    ("YOLOv8n", 3.2, 8.7, 430.1, 0.521),
    ("YOLOv8s", 11.2, 28.6, 210.5, 0.540),
    ("YOLOv10n", 2.3, 6.4, 420.3, 0.530),
    ("YOLO11n", 2.6, 6.5, 416.7, 0.534),
    ("RT-DETR-L", 32.8, 108.1, 62.1, 0.555),
    ("Faster R-CNN", 41.4, 134.6, 35.4, 0.510),
    ("DETR", 41.3, 86.0, 42.8, 0.475),
    ("DINO", 47.5, 118.2, 38.5, 0.553),
    ("D-FINE-N", 4.0, 7.8, 315.4, 0.541),
    ("RF-DETR-Nano", 30.5, 75.4, 52.6, 0.548),
    ("SCAL-YOLO", 2.8, 7.0, 357.1, 0.549),
]

# Distinct, high-contrast colors for individual detectors.
COLORS = [
    "#FF595E", "#FF924C", "#FFCA3A", "#C5CA30",
    "#8AC926", "#1982C4", "#4267AC", "#6A4C93",
    "#9D4EDD", "#FF99C8", "#00B4D8", "#009E73",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("myTools/figures"))
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.linewidth": 1.2,
            "savefig.facecolor": "white",
        }
    )


def build_figure() -> plt.Figure:
    configure_style()
    figure, axis = plt.subplots(figsize=(12.0, 7.5), constrained_layout=True)
    axis.set_facecolor("#FBFBFC")

    # Bubble area is linear in normalized parameter count.
    all_params = [params for _, params, _, _, _ in MODELS]
    params_min = min(all_params)
    params_max = max(all_params)
    size_min = 700
    size_max = 14500
    font_min = 6.5
    font_max = 15.0

    def bubble_size(params: float) -> float:
        normalized = (params - params_min) / (params_max - params_min)
        return size_min + (size_max - size_min) * normalized

    def label_font_size(params: float) -> float:
        normalized = (params - params_min) / (params_max - params_min)
        return font_min + (font_max - font_min) * normalized

    # A detector lies on the frontier when no faster detector has equal or
    # higher accuracy. The line remains below the bubbles and their labels.
    pareto_models = []
    best_score = float("-inf")
    for model in sorted(MODELS, key=lambda item: 1000.0 / item[3]):
        if model[4] > best_score:
            pareto_models.append(model)
            best_score = model[4]

    pareto_latency = [1000.0 / model[3] for model in pareto_models]
    pareto_score = [model[4] for model in pareto_models]
    pareto_color = "#376B63"
    axis.plot(
        pareto_latency,
        pareto_score,
        color=pareto_color,
        linewidth=2.0,
        linestyle=(0, (5, 3)),
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor=pareto_color,
        markeredgewidth=1.2,
        zorder=2,
    )

    for i, (name, params, _, fps, score) in enumerate(MODELS):
        color = COLORS[i % len(COLORS)]
        latency = 1000.0 / fps
        size = bubble_size(params)
        font_size = label_font_size(params)
        if name == "YOLOv5n":
            font_size = label_font_size(32.8)  # Match RT-DETR-L.
        stroke_width = max(1.4, font_size * 0.24)
        is_scal = name == "SCAL-YOLO"

        axis.scatter(
            latency,
            score,
            s=size,
            marker="o",
            color=color,
            edgecolor="#006B58" if is_scal else "white",
            linewidth=2.8 if is_scal else 1.5,
            alpha=0.92,
            zorder=3,
        )

        if is_scal:
            axis.scatter(
                latency,
                score,
                s=size + 260,
                marker="o",
                facecolor="none",
                edgecolor="white",
                linewidth=1.3,
                zorder=2.8,
            )

        axis.text(
            latency,
            score,
            f"{name}\n({latency:.1f} ms)",
            fontsize=font_size,
            fontweight="bold",
            color="#222222",
            ha="center",
            va="center",
            path_effects=[pe.withStroke(linewidth=stroke_width, foreground="white")],
            zorder=4,
        )

    axis.set_xlim(0.0, 32.0)
    axis.set_ylim(0.460, 0.575)
    axis.set_xlabel("Inference Latency (ms per image)")
    axis.set_ylabel(r"DIOR $\mathrm{mAP}_{50:95}$")
    axis.set_title(
        "Accuracy-Latency Trade-off on DIOR",
        pad=14,
        fontweight="bold",
    )

    axis.set_axisbelow(True)
    axis.grid(True, which="major", color="#E2E5E8", linewidth=0.85, zorder=0)
    axis.tick_params(direction="out", length=4.5, width=1.1, color="#333333")
    for spine in axis.spines.values():
        spine.set_color("#222222")

    # Three reference circles explain bubble area; the dashed sample identifies
    # the Pareto frontier. The lower-left region is otherwise unoccupied.
    legend_handles = [
        Line2D(
            [], [], linestyle="none", marker="o", markersize=5.5,
            markerfacecolor="none", markeredgecolor="#555A60",
            markeredgewidth=1.1, label="3 M",
        ),
        Line2D(
            [], [], linestyle="none", marker="o", markersize=9.0,
            markerfacecolor="none", markeredgecolor="#555A60",
            markeredgewidth=1.1, label="20 M",
        ),
        Line2D(
            [], [], linestyle="none", marker="o", markersize=13.0,
            markerfacecolor="none", markeredgecolor="#555A60",
            markeredgewidth=1.1, label="45 M",
        ),
        Line2D(
            [], [], color=pareto_color, linewidth=2.0,
            linestyle=(0, (5, 3)), marker="o", markersize=4.2,
            markerfacecolor="white", markeredgecolor=pareto_color,
            label="Pareto frontier",
        ),
    ]
    legend = axis.legend(
        handles=legend_handles,
        title="Circle size represents parameters",
        loc="lower left",
        bbox_to_anchor=(0.018, 0.018),
        borderaxespad=0.0,
        borderpad=0.75,
        labelspacing=0.55,
        handlelength=2.2,
        handletextpad=0.8,
        fontsize=9.5,
        title_fontsize=9.8,
        frameon=True,
        fancybox=True,
        framealpha=0.96,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#C9CDD1")
    legend.get_frame().set_linewidth(0.9)
    legend._legend_box.align = "left"

    return figure


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    figure = build_figure()

    png = output / "accuracy_latency_bubble.png"
    pdf = output / "accuracy_latency_bubble.pdf"
    figure.savefig(png, dpi=args.dpi, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
