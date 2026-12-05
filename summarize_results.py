"""Summarize the frozen patient-level results and reproduce the paired comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests


REFERENCE = Path("nested_cv_results/split_554d062a5bd7")
BASELINES = Path("nested_cv_baseline_results")
ABLATIONS = Path("nested_cv_ablation_results/split_ablation")
MODEL = "DSSE-Net with residual connections"
ORIGINAL_BASELINES = {
    "efficientnet_b0": "EfficientNet-B0",
    "regnet_y_400mf": "RegNet-Y-400MF",
    "mobilenet_v3_large": "MobileNetV3-Large",
    "resnet50": "ResNet-50",
    "densenet121": "DenseNet-121",
}
LIGHTWEIGHT_BASELINES = {
    "shufflenet_v2_x0_5": "ShuffleNetV2 0.5x",
    "mobilenet_v3_small": "MobileNetV3-Small",
    "ghostnet_050": "GhostNet 0.5x",
}
ORIGINAL_ABLATIONS = {
    "without_residual": "Remove residual shortcuts",
    "without_vertical_flip": "Remove vertical flips",
    "without_se": "Remove SE attention",
    "standard_convolution": "Use standard 3x3 convolution",
    "without_dropout": "Remove dropout",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def patient_results(run: Path, label: str) -> tuple[dict, pd.Series]:
    evaluation = run / "oof_evaluation"
    metrics = read_json(evaluation / "oof_patient_level_overall_metrics.json")
    patients = pd.read_csv(
        evaluation / "oof_patient_level_predictions.csv", dtype={"patient_id": str}
    )
    if len(patients) != 233 or not patients["patient_id"].is_unique:
        raise ValueError(f"Expected one OOF prediction for each of 233 patients: {run}")
    patients = patients.set_index(["patient_id", "outer_fold", "true_label"]).sort_index()
    correct = patients["predicted_label"] == patients.index.get_level_values("true_label")
    if not np.isclose(correct.mean(), metrics["accuracy"], atol=1e-12, rtol=0):
        raise ValueError(f"Patient accuracy differs from the saved predictions: {run}")
    summary = {
        "model": label,
        "correct": int(correct.sum()),
        "patients": len(correct),
        **{key: metrics[key] for key in (
            "accuracy", "balanced_accuracy", "macro_f1", "macro_roc_auc_ovr"
        )},
    }
    return summary, correct


def paired_results(project: Path, reference: pd.Series, runs: list, *, holm: bool) -> pd.DataFrame:
    rows = []
    for path, label in runs:
        summary, correct = patient_results(project / path, label)
        if not reference.index.equals(correct.index):
            raise ValueError(f"Patient, held-out fold, or reference label differs: {path}")
        b = int((reference & ~correct).sum())
        c = int((~reference & correct).sum())
        rows.append({
            **summary,
            "reference_only_correct": b,
            "comparator_only_correct": c,
            "exact_mcnemar_p": binomtest(b, b + c).pvalue if b + c else 1.0,
        })
    table = pd.DataFrame(rows)
    if holm:
        table["holm_p"] = multipletests(table["exact_mcnemar_p"], method="holm")[1]
    return table


def build_tables(project: Path) -> dict[str, pd.DataFrame]:
    reference, correct = patient_results(project / REFERENCE, MODEL)
    no_aug_path = ABLATIONS / "with_residual_without_augmentation"
    no_aug_result, no_aug_correct = patient_results(project / no_aug_path, "No augmentation")
    return {
        "primary": pd.DataFrame([reference]),
        "from_scratch": paired_results(project, correct, [
            *((BASELINES / "split_554d062a5bd7_from_scratch" / subdir, label)
              for subdir, label in ORIGINAL_BASELINES.items()),
            *((BASELINES / "split_554d062a5bd7_lightweight_from_scratch" / subdir, label)
              for subdir, label in LIGHTWEIGHT_BASELINES.items()),
        ], holm=True),
        "imagenet": paired_results(project, correct, [
            (BASELINES / "split_baseline" / subdir, label)
            for subdir, label in ORIGINAL_BASELINES.items()
        ], holm=True),
        "ablation": paired_results(project, correct, [
            (ABLATIONS / subdir, label) for subdir, label in ORIGINAL_ABLATIONS.items()
        ], holm=True),
        "no_augmentation_vs_primary": paired_results(
            project, correct, [(no_aug_path, no_aug_result["model"])], holm=False
        ),
        "no_crop_vs_no_augmentation": paired_results(project, no_aug_correct, [
            (ABLATIONS / "with_residual_without_crop_without_augmentation", "No crop or augmentation")
        ], holm=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, help="Optional destination for new CSVs.")
    args = parser.parse_args()
    for name, table in build_tables(args.project).items():
        print(f"\n{name}\n{table.to_string(index=False, float_format=lambda value: f'{value:.4f}')}")
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            table.to_csv(args.output_dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
