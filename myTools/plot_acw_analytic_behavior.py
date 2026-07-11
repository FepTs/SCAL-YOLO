"""Plot publication-ready analytical behavior of ACW-Loss.

The figure is generated entirely from the equations in the manuscript; no
dataset samples or fitted values are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


COLORS = ("#0072B2", "#D55E00", "#009E73")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("myTools/figures"),
        help="Directory for PNG and PDF outputs.",
    )
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution.")
    return parser.parse_args()


def acw_parameters(axis_length: np.ndarray, q: float = 1.0) -> tuple[np.ndarray, ...]:
    rho = axis_length / (axis_length + q)
    alpha = rho**2
    beta = 2.0 - rho
    relative_margin = 0.5 * (1.0 - rho)
    margin = relative_margin * axis_length
    return rho, alpha, beta, relative_margin, margin


def single_side_loss(displacement: np.ndarray, axis_length: float, q: float = 1.0) -> np.ndarray:
    """ACW loss for one displaced side; negative is outward and positive inward."""
    _, alpha, beta, _, margin = acw_parameters(np.asarray(axis_length), q)
    outward = np.maximum(-displacement, 0.0)
    inward = np.maximum(displacement, 0.0)
    boundary_penalty = (
        beta * inward**2
        + alpha * outward**2
        + (1.0 - alpha) * np.maximum(outward - margin, 0.0) ** 2
    )
    axis_distance = 0.5 * boundary_penalty / (axis_length**2 + q**2 + 1e-9)
    similarity = np.exp(-np.sqrt(axis_distance / 2.0 + 1e-12))
    return 1.0 - similarity


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 2.0,
            "savefig.facecolor": "white",
        }
    )


def build_figure() -> plt.Figure:
    configure_style()
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.25), constrained_layout=True)

    lengths = np.geomspace(1.0, 64.0, 400)
    _, alpha, beta, relative_margin, margin = acw_parameters(lengths)

    ax = axes[0]
    ax.plot(lengths, alpha, color=COLORS[0], label=r"Outward weight $\alpha$")
    ax.plot(lengths, beta, color=COLORS[1], label=r"Inward weight $\beta$")
    ax.axhline(1.0, color="0.45", linestyle="--", linewidth=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlim(1, 64)
    ax.set_ylim(0, 1.55)
    ax.set_xlabel("Target axis length (grid cells)")
    ax.set_ylabel("Penalty weight")
    ax.set_title("(a) Scale-adaptive asymmetry", fontweight="bold")
    ax.legend(frameon=False, loc="center right")
    ax.grid(True, which="both", color="0.9", linewidth=0.6)

    ax = axes[1]
    absolute_line = ax.plot(lengths, margin, color=COLORS[2], label=r"Absolute margin $m$")[0]
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlim(1, 64)
    ax.set_ylim(0, 0.52)
    ax.set_xlabel("Target axis length (grid cells)")
    ax.set_ylabel("Margin (grid cells)", color=COLORS[2])
    ax.tick_params(axis="y", labelcolor=COLORS[2])
    twin = ax.twinx()
    relative_line = twin.plot(
        lengths,
        100.0 * relative_margin,
        color="#CC79A7",
        linestyle="--",
        label=r"Relative margin $m/l$",
    )[0]
    twin.set_ylim(0, 27)
    twin.set_ylabel("Relative margin (%)", color="#CC79A7")
    twin.tick_params(axis="y", labelcolor="#CC79A7")
    ax.set_title("(b) Bounded outward context", fontweight="bold")
    ax.legend([absolute_line, relative_line], [absolute_line.get_label(), relative_line.get_label()], frameon=False)
    ax.grid(True, which="both", color="0.9", linewidth=0.6)

    ax = axes[2]
    displacement = np.linspace(-1.5, 1.5, 600)
    for length, color in zip((2.0, 8.0, 32.0), COLORS):
        ax.plot(displacement, single_side_loss(displacement, length), color=color, label=fr"$l={length:.0f}$")
    ax.axvspan(-1.5, 0, color=COLORS[0], alpha=0.055)
    ax.axvspan(0, 1.5, color=COLORS[1], alpha=0.055)
    ax.axvline(0, color="0.35", linewidth=1.0)
    ax.text(-0.75, 0.97, "Outward", color=COLORS[0], ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.text(0.75, 0.97, "Inward", color=COLORS[1], ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Signed side displacement (grid cells)")
    ax.set_ylabel(r"Single-side $L_{\mathrm{ACW}}$")
    ax.set_title("(c) Directional boundary response", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=3, columnspacing=1.0)
    ax.grid(True, color="0.9", linewidth=0.6)

    return figure


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    figure = build_figure()
    png = output / "acw_analytic_behavior.png"
    pdf = output / "acw_analytic_behavior.pdf"
    figure.savefig(png, dpi=args.dpi, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {png}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main()
