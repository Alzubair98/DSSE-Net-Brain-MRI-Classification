"""Export learning curves from the saved inner folds of the residual study."""

from __future__ import annotations

import argparse
from pathlib import Path

from summarize_results import ABLATIONS, MODEL, ORIGINAL_ABLATIONS, REFERENCE

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
VARIANTS = {
    MODEL: ROOT / REFERENCE / "models",
    **{label: ROOT / ABLATIONS / subdir / "models" for subdir, label in ORIGINAL_ABLATIONS.items()},
    "Remove all augmentation": ROOT / ABLATIONS / "with_residual_without_augmentation/models",
}

METRICS = [
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "validation_accuracy",
    "validation_macro_f1",
]


def load_inner_histories(label: str, models_dir: Path) -> pd.DataFrame:
    # The frozen full model includes an additional ``paper_default`` directory;
    # the ablation runs store ``inner_fold_*`` directly under inner_selection.
    pattern = "outer_fold_*/inner_selection/**/inner_fold_*/history.csv"
    paths = sorted(models_dir.glob(pattern))
    if len(paths) != 25:
        raise RuntimeError(
            f"{label}: expected 25 inner-fold histories, found {len(paths)} in {models_dir}"
        )

    frames: list[pd.DataFrame] = []
    for path in paths:
        outer_part = next(part for part in path.parts if part.startswith("outer_fold_"))
        inner_part = next(part for part in path.parts if part.startswith("inner_fold_"))
        outer_fold = int(outer_part.split("_")[-1])
        inner_fold = int(inner_part.split("_")[-1])
        frame = pd.read_csv(path)
        missing = {"epoch", *METRICS} - set(frame.columns)
        if missing:
            raise RuntimeError(f"{path} is missing columns: {sorted(missing)}")
        frame = frame[["epoch", *METRICS]].copy()
        frame.insert(0, "inner_fold", inner_fold)
        frame.insert(0, "outer_fold", outer_fold)
        frame.insert(0, "variant", label)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def aggregate(histories: pd.DataFrame) -> pd.DataFrame:
    summary = (
        histories.groupby(["variant", "epoch"], sort=False)[METRICS]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in col if part).rstrip("_")
        if isinstance(col, tuple)
        else col
        for col in summary.columns
    ]
    return summary


def draw_all_validation_curves(histories: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.8), sharex=True, sharey=True)
    axes = axes.ravel()

    for panel_index, (ax, label) in enumerate(zip(axes, VARIANTS)):
        subset = histories[histories["variant"] == label]
        for (_, _), run in subset.groupby(["outer_fold", "inner_fold"]):
            ax.plot(
                run["epoch"],
                run["validation_macro_f1"],
                color="#8fa8c7",
                alpha=0.20,
                linewidth=0.9,
            )
        mean_curve = subset.groupby("epoch")["validation_macro_f1"].mean()
        ax.plot(
            mean_curve.index,
            mean_curve.values,
            color="#173f6b",
            linewidth=2.4,
            label="Mean of 25 inner runs",
        )
        ax.text(
            0.035,
            0.965,
            f"({chr(ord('a') + panel_index)})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=20,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82},
        )
        ax.set_ylim(0.15, 1.01)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.tick_params(axis="both", labelsize=13)

    axes[-1].axis("off")
    for ax in axes[:4]:
        ax.set_ylabel("Validation macro F1", fontsize=15)
    for ax in axes[4:7]:
        ax.set_xlabel("Epoch", fontsize=15)
    axes[0].legend(loc="lower right", fontsize=12, frameon=False)
    fig.tight_layout(pad=1.0)
    fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_selected_vs_standard(summary: pd.DataFrame, output_path: Path) -> None:
    labels = [MODEL, "Use standard 3x3 convolution"]
    colors = {
        MODEL: "#0b6e4f",
        "Use standard 3x3 convolution": "#b23a48",
    }
    panels = [
        "train_loss",
        "validation_loss",
        "validation_accuracy",
        "validation_macro_f1",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.6), sharex=True)
    for panel_index, (ax, metric) in enumerate(zip(axes.ravel(), panels)):
        for label in labels:
            curve = summary[summary["variant"] == label].sort_values("epoch")
            x = curve["epoch"].to_numpy(dtype=float)
            mean = curve[f"{metric}_mean"].to_numpy(dtype=float)
            std = curve[f"{metric}_std"].fillna(0).to_numpy(dtype=float)
            ax.plot(x, mean, color=colors[label], linewidth=2.4, label=label)
            ax.fill_between(x, mean - std, mean + std, color=colors[label], alpha=0.14)
        ax.text(
            0.035,
            0.965,
            f"({chr(ord('a') + panel_index)})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=18,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82},
        )
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.set_xlabel("Epoch", fontsize=13)
        ax.tick_params(axis="both", labelsize=11)
    axes[0, 0].set_ylabel("Cross-entropy", fontsize=13)
    axes[0, 1].set_ylabel("Cross-entropy", fontsize=13)
    axes[1, 0].set_ylabel("Proportion", fontsize=13)
    axes[1, 1].set_ylabel("Score", fontsize=13)
    axes[0, 0].legend(loc="upper right", fontsize=10, frameon=False)
    fig.tight_layout(pad=1.0)
    fig.savefig(output_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated/learning_curves")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    histories = pd.concat(
        [load_inner_histories(label, path) for label, path in VARIANTS.items()],
        ignore_index=True,
    )
    summary = aggregate(histories)
    histories.to_csv(output / "inner_fold_histories.csv", index=False)
    summary.to_csv(output / "learning_curve_summary.csv", index=False)
    draw_all_validation_curves(histories, output / "ablation_validation_macro_f1.png")
    draw_selected_vs_standard(summary, output / "reference_vs_standard_convolution.png")
    print(f"Saved curves to {output}")


if __name__ == "__main__":
    main()
