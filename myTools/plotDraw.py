import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
]
plt.rcParams["axes.unicode_minus"] = False

df_modified = pd.read_csv(r"E:\Project\yolo\yolov11\c3k2DbbDevelop\runs\train\exp_smallobj640_nwdloss2\results.csv")
df_original = pd.read_csv(r"E:\Project\yolo\yolov11\c3k2DbbDevelop\runs\train\exp_smallobj640_ori\results.csv")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("YOLO11改良版 vs YOLO11原版 训练过程对比", fontsize=16, fontweight="bold")

color_modified = "#2E86AB"
color_original = "#A23B72"

ax1 = axes[0, 0]
ax1.plot(
    df_modified["epoch"],
    df_modified["train/box_loss"],
    label="改良版 - Box Loss",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
)
ax1.plot(
    df_original["epoch"],
    df_original["train/box_loss"],
    label="原版 - Box Loss",
    color=color_original,
    linewidth=2,
    alpha=0.8,
)
ax1.plot(
    df_modified["epoch"],
    df_modified["train/cls_loss"],
    label="改良版 - Cls Loss",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax1.plot(
    df_original["epoch"],
    df_original["train/cls_loss"],
    label="原版 - Cls Loss",
    color=color_original,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("训练损失值")
ax1.set_title("训练损失对比")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(bottom=0)

ax2 = axes[0, 1]
ax2.plot(
    df_modified["epoch"],
    df_modified["val/box_loss"],
    label="改良版 - Box Loss",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
)
ax2.plot(
    df_original["epoch"],
    df_original["val/box_loss"],
    label="原版 - Box Loss",
    color=color_original,
    linewidth=2,
    alpha=0.8,
)
ax2.plot(
    df_modified["epoch"],
    df_modified["val/cls_loss"],
    label="改良版 - Cls Loss",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax2.plot(
    df_original["epoch"],
    df_original["val/cls_loss"],
    label="原版 - Cls Loss",
    color=color_original,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("验证损失值")
ax2.set_title("验证损失对比")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)
ax2.set_ylim(bottom=0)

ax3 = axes[0, 2]
ax3.plot(
    df_modified["epoch"],
    df_modified["train/dfl_loss"],
    label="改良版 - 训练DFL Loss",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
)
ax3.plot(
    df_original["epoch"],
    df_original["train/dfl_loss"],
    label="原版 - 训练DFL Loss",
    color=color_original,
    linewidth=2,
    alpha=0.8,
)
ax3.plot(
    df_modified["epoch"],
    df_modified["val/dfl_loss"],
    label="改良版 - 验证DFL Loss",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax3.plot(
    df_original["epoch"],
    df_original["val/dfl_loss"],
    label="原版 - 验证DFL Loss",
    color=color_original,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax3.set_xlabel("Epoch")
ax3.set_ylabel("DFL损失值")
ax3.set_title("DFL损失对比")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)
ax3.set_ylim(bottom=0)

ax4 = axes[1, 0]
ax4.plot(
    df_modified["epoch"],
    df_modified["metrics/precision(B)"],
    label="改良版 - 精度",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
)
ax4.plot(
    df_original["epoch"],
    df_original["metrics/precision(B)"],
    label="原版 - 精度",
    color=color_original,
    linewidth=2,
    alpha=0.8,
)
ax4.plot(
    df_modified["epoch"],
    df_modified["metrics/recall(B)"],
    label="改良版 - 召回率",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax4.plot(
    df_original["epoch"],
    df_original["metrics/recall(B)"],
    label="原版 - 召回率",
    color=color_original,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax4.set_xlabel("Epoch")
ax4.set_ylabel("精度/召回率")
ax4.set_title("精度和召回率对比")
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)
ax4.set_ylim(0, 1.1)

ax5 = axes[1, 1]
ax5.plot(
    df_modified["epoch"],
    df_modified["metrics/mAP50(B)"],
    label="改良版 - mAP50",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
)
ax5.plot(
    df_original["epoch"],
    df_original["metrics/mAP50(B)"],
    label="原版 - mAP50",
    color=color_original,
    linewidth=2,
    alpha=0.8,
)
ax5.plot(
    df_modified["epoch"],
    df_modified["metrics/mAP50-95(B)"],
    label="改良版 - mAP50-95",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax5.plot(
    df_original["epoch"],
    df_original["metrics/mAP50-95(B)"],
    label="原版 - mAP50-95",
    color=color_original,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax5.set_xlabel("Epoch")
ax5.set_ylabel("mAP值")
ax5.set_title("mAP指标对比")
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3)
ax5.set_ylim(0, 1.1)

ax6 = axes[1, 2]
ax6.plot(
    df_modified["epoch"], df_modified["lr/pg0"], label="改良版 - LR pg0", color=color_modified, linewidth=2, alpha=0.8
)
ax6.plot(
    df_original["epoch"], df_original["lr/pg0"], label="原版 - LR pg0", color=color_original, linewidth=2, alpha=0.8
)
ax6.plot(
    df_modified["epoch"],
    df_modified["lr/pg1"],
    label="改良版 - LR pg1",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax6.plot(
    df_original["epoch"],
    df_original["lr/pg1"],
    label="原版 - LR pg1",
    color=color_original,
    linewidth=2,
    alpha=0.8,
    linestyle="--",
)
ax6.plot(
    df_modified["epoch"],
    df_modified["lr/pg2"],
    label="改良版 - LR pg2",
    color=color_modified,
    linewidth=2,
    alpha=0.8,
    linestyle=":",
)
ax6.plot(
    df_original["epoch"],
    df_original["lr/pg2"],
    label="原版 - LR pg2",
    color=color_original,
    linewidth=2,
    alpha=0.8,
    linestyle=":",
)
ax6.set_xlabel("Epoch")
ax6.set_ylabel("学习率")
ax6.set_title("学习率对比")
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3)
ax6.set_yscale("log")

plt.tight_layout()
plt.show()
