# Overlays every training mode from results/*_metrics_seed*.json: mean over seeds, band from min to max.
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = {
    "unconstrained": ("Unconstrained", "#257de0"),
    "standard": ("Standard Lagrangian", "#f47230"),
    "curriculum": ("Curriculum Lagrangian", "#00b894"),
    "fixed_ablation": ("Fixed λ = 0.5", "#6a4ce2"),
}


def smooth(x, n=20):
    return np.convolve(x, np.ones(n) / n, mode="valid")


def main(results="results", out="results/comparison.png"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    keys = [("lambda_history", "Lagrange multiplier λ"), ("violation_history", "Violation rate (20 episode mean)"),
            ("success_history", "Success rate (20 episode mean)")]
    for mode, (label, color) in MODES.items():
        runs = [json.loads(p.read_text()) for p in sorted(Path(results).glob(f"{mode}_metrics_seed*.json"))]
        if not runs:
            continue
        for ax, (key, _) in zip(axes, keys):
            ys = [np.asarray(r[key], float) for r in runs]
            if key != "lambda_history":
                ys = [smooth(y) for y in ys]
            y = np.stack([v[: min(map(len, ys))] for v in ys])
            x = np.arange(y.shape[1])
            ax.plot(x, y.mean(0), color=color, lw=2, label=label if key == "lambda_history" else None)
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15, lw=0)
    for ax, (_, title) in zip(axes, keys):
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("episode")
        ax.grid(color="#e6e6e6")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ep in (150, 300):
        axes[0].axvline(ep, color="#999999", ls=":", lw=1)
    axes[1].axhline(0.05, color="#666666", ls="--", lw=1)
    fig.legend(loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=150, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
