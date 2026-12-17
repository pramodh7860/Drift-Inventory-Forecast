"""Generate research figures from the 10-seed experiment results."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "results.csv")

required = {
    "features", "drift_factor", "seed", "strategy",
    "post_cost", "retrains", "train_s", "pred_ms"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

if len(df) != 240 or df["seed"].nunique() != 10:
    raise ValueError("Expected 240 observations from 10 seeds.")

# 95% two-sided t critical value for 9 degrees of freedom (10 seeds).
T_CRITICAL_95_DF9 = 2.262

plt.rcParams.update({
    "figure.figsize": (8, 5),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

strategies = ["static", "periodic", "detect"]
labels = {
    "static": "Static",
    "periodic": "Periodic",
    "detect": "Drift-triggered",
}
features_list = ["raw", "scale-free"]
feature_labels = {
    "raw": "Raw features",
    "scale-free": "Scale-free features",
}

# Figure 1: Mean post-drift cost with 95% t confidence intervals.
fig1, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, feature in zip(axes, features_list):
    subset = df[df["features"] == feature]

    for strategy in strategies:
        grouped = (
            subset[subset["strategy"] == strategy]
            .groupby("drift_factor")["post_cost"]
            .agg(["mean", "std", "count"])
            .sort_index()
        )

        ci = T_CRITICAL_95_DF9 * grouped["std"] / np.sqrt(grouped["count"])

        ax.errorbar(
            grouped.index,
            grouped["mean"],
            yerr=ci,
            marker="o",
            capsize=4,
            linewidth=1.8,
            label=labels[strategy],
        )

    ax.set_title(feature_labels[feature])
    ax.set_xlabel("Injected demand drift factor")
    ax.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel("Mean post-drift inventory cost")
axes[1].legend()
fig1.suptitle("Inventory cost under different demand drift levels")
fig1.tight_layout()
fig1.savefig(FIGURES / "cost_vs_drift.png", bbox_inches="tight")

# Figure 2: Retraining overhead after drift.
fig2, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, metric, ylabel, title in [
    (axes[0], "retrains", "Mean number of retrainings",
     "Post-period retraining frequency"),
    (axes[1], "train_s", "Mean training time (seconds)",
     "Training overhead"),
]:
    for strategy in ["periodic", "detect"]:
        subset = df[df["strategy"] == strategy]
        grouped = (
            subset.groupby(["features", "drift_factor"])[metric]
            .mean()
            .reset_index()
        )

        for feature in features_list:
            part = grouped[grouped["features"] == feature]
            ax.plot(
                part["drift_factor"],
                part[metric],
                marker="o",
                label=f"{labels[strategy]} - {feature_labels[feature]}",
            )

    ax.set_title(title)
    ax.set_xlabel("Injected demand drift factor")
    ax.set_ylabel(ylabel)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax.grid(True, alpha=0.3)
    ax.legend(
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=2,
    )

fig2.suptitle("Computational overhead of retraining strategies", y=1.02)
fig2.tight_layout(rect=[0, 0, 1, 0.91])
fig2.savefig(FIGURES / "retraining_overhead.png", bbox_inches="tight")

# Figure 3: Paired periodic cost minus detection cost.
# Positive values mean detection has lower cost.
fig3, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, feature in zip(axes, features_list):
    subset = df[df["features"] == feature]
    records = []

    for factor in [1.5, 2.0, 2.5]:
        part = subset[subset["drift_factor"] == factor]

        periodic = (
            part[part["strategy"] == "periodic"]
            .set_index("seed")["post_cost"]
        )
        detect = (
            part[part["strategy"] == "detect"]
            .set_index("seed")["post_cost"]
        )

        paired = periodic - detect
        se = paired.std(ddof=1) / np.sqrt(len(paired))
        records.append((factor, paired.mean(), T_CRITICAL_95_DF9 * se))

    x = np.array([r[0] for r in records])
    means = np.array([r[1] for r in records])
    ci = np.array([r[2] for r in records])

    ax.errorbar(x, means, yerr=ci, marker="o", capsize=4)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title(feature_labels[feature])
    ax.set_xlabel("Injected demand drift factor")
    ax.set_xticks([1.5, 2.0, 2.5])
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel("Periodic cost − detection cost")
axes[1].text(
    0.98, 0.03,
    "Positive values favor detection",
    transform=axes[1].transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
)
fig3.suptitle("Paired comparison: detection versus periodic retraining")
fig3.tight_layout()
fig3.savefig(FIGURES / "detection_vs_periodic.png", bbox_inches="tight")

# Combine the three figures into one PDF.
with PdfPages(FIGURES / "research_figures.pdf") as pdf:
    pdf.savefig(fig1, bbox_inches="tight")
    pdf.savefig(fig2, bbox_inches="tight")
    pdf.savefig(fig3, bbox_inches="tight")

plt.close("all")

print("Figures generated successfully:")
for path in sorted(FIGURES.iterdir()):
    print(f"{path.name}: {path.stat().st_size:,} bytes")
