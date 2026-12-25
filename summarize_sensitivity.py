"""Recompute aggregate sensitivity comparisons from local saved predictions.

No MRI, weights, or training required. Inputs come from the three default
generated/ runs. Only cohort-level counts and fold histories are exported.
"""
from pathlib import Path
import json

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "generated"
EPOCH = LOCAL / "epoch_selection_comparison" / "res_epoch_selection_v1"
FROZEN = LOCAL / "qc_reintroduction_frozen"
FULL = LOCAL / "res_no_qc_nested_cv" / "res_no_qc_v1"
REFERENCE = ROOT / "nested_cv_results/split_554d062a5bd7/oof_evaluation"
ARTIFACTS = ROOT / "nested_cv_artifacts"


def read(path, index):
    return pd.read_csv(path, dtype={"patient_id": str}).set_index(index, verify_integrity=True).sort_index()


def paired(primary, alternative):
    """Exact McNemar test of paired patient correctness, primary vs alternative."""
    if len(primary) != 233 or not primary.index.equals(alternative.index):
        raise ValueError("Expected the same 233 patients in each arm.")
    for column in ["outer_fold", "true_label"]:
        if not primary[column].equals(alternative[column]):
            raise ValueError(f"Paired records differ in {column}.")
    a = primary.predicted_label.eq(primary.true_label)
    b = alternative.predicted_label.eq(primary.true_label)
    first = int((a & ~b).sum())
    second = int((~a & b).sum())
    return {
        "both_correct": int((a & b).sum()),
        "primary_only_correct": first,
        "alternative_only_correct": second,
        "both_wrong": int((~a & ~b).sum()),
        "changed_predictions": int(primary.predicted_label.ne(alternative.predicted_label).sum()),
        "exact_mcnemar_p": binomtest(first, first + second, 0.5).pvalue if first + second else 1.0,
    }


def epoch_summary():
    choices = []
    histories = []
    for outer in range(5):
        for inner in range(5):
            frame = pd.read_csv(EPOCH / f"inner/outer_{outer}/inner_{inner}/history.csv")
            if frame.epoch.tolist() != list(range(1, 51)):
                raise ValueError("Expected 50 consecutive epochs per inner fit.")
            scores = frame[["slice_macro_f1", "patient_macro_f1"]]
            if not scores.ge(0).all().all() or not scores.le(1).all().all():
                raise ValueError("Invalid validation F1.")
            histories.append(frame[["epoch", *scores.columns]].assign(outer_fold=outer, inner_fold=inner))
            choices.append({
                "outer_fold": outer, "inner_fold": inner,
                "slice_epoch": int(frame.loc[scores.slice_macro_f1.idxmax(), "epoch"]),
                "patient_epoch": int(frame.loc[scores.patient_macro_f1.idxmax(), "epoch"]),
                "spearman": scores.slice_macro_f1.corr(scores.patient_macro_f1, method="spearman"),
            })
    result = pd.DataFrame(choices)
    plan = json.loads((EPOCH / "locked_epoch_plan.json").read_text(encoding="utf-8"))
    for fold in plan["folds"]:
        group = result[result.outer_fold == fold["outer_fold"]]
        for rule in ("slice", "patient"):
            if group[f"{rule}_epoch"].median() != fold[f"{rule}_refit_epochs"]:
                raise ValueError("Epoch choices disagree with the locked plan.")
    return result, pd.concat(histories, ignore_index=True)


def summarize():
    primary = read(REFERENCE / "oof_patient_level_predictions.csv", "patient_id")
    replay = read(EPOCH / "slice_selected_oof_patients.csv", "patient_id")
    alternative = read(EPOCH / "patient_selected_oof_patients.csv", "patient_id")
    retrained = read(FULL / "oof_patient_predictions.csv", "patient_id")
    frozen = read(FROZEN / "paired_patient_predictions.csv", "patient_id")
    if not primary.predicted_label.equals(replay.predicted_label):
        raise ValueError("Slice-selected replay differs from the archived primary predictions.")
    if not primary.predicted_label.equals(frozen.predicted_label_retained):
        raise ValueError("Frozen retained predictions differ from the primary predictions.")
    restored = frozen.rename(columns={"predicted_label_all": "predicted_label"})
    pairs = pd.DataFrame({
        "patient_epoch_selection": paired(replay, alternative),
        "frozen_reintroduction": paired(primary, restored),
        "full_retraining": paired(primary, retrained),
    }).T.rename_axis("alternative").reset_index()
    for col in pairs.columns.difference(["alternative", "exact_mcnemar_p"]):
        pairs[col] = pairs[col].astype(int)

    original = read(REFERENCE / "oof_slice_level_predictions.csv", "file_name")
    fixed = read(FROZEN / "all_slice_predictions.csv", "file_name")
    full = read(FULL / "oof_slice_predictions.csv", "file_name")
    excluded = read(ARTIFACTS / "manual_quality_exclusions.csv", "file_name")
    if (len(original), len(excluded)) != (2931, 133) or not original.index.intersection(excluded.index).empty:
        raise ValueError("Invalid retained/excluded slice sets.")
    if not fixed.loc[original.index, "predicted_label"].equals(original.predicted_label):
        raise ValueError("Frozen slice replay differs from the original predictions.")
    subsets = {"shared": original.index, "reinstated": excluded.index}
    rows = []
    for run, data in [("frozen", fixed), ("retrained", full)]:
        if not data.index.equals(original.index.union(excluded.index)):
            raise ValueError("Expected exactly the shared and reinstated slices.")
        for subset, names in subsets.items():
            group = data.loc[names]
            manifest = original if subset == "shared" else excluded
            if not group.patient_id.equals(manifest.loc[names, "patient_id"]):
                raise ValueError("Slice-to-patient assignment changed.")
            expected = primary.loc[group.patient_id]
            for key in ("outer_fold", "true_label"):
                if not (group[key].to_numpy() == expected[key].to_numpy()).all():
                    raise ValueError(f"Slice mismatch in {key}.")
            correct = group.true_label.eq(group.predicted_label)
            rows.append({"run": run, "subset": subset, "slices": len(group),
                         "correct": int(correct.sum()), "accuracy": correct.mean()})
    counts = []
    for name, group in primary.groupby("true_class"):
        removed = excluded[excluded.class_name == name]
        affected = group.index.isin(removed.patient_id)
        correct = group.true_label.eq(group.predicted_label)
        counts.append({
            "class": name, "total_slices": int(group.slice_count.sum() + len(removed)),
            "excluded_slices": len(removed), "patients": len(group), "affected": int(affected.sum()),
            "correct_affected": int(correct[affected].sum()), "correct_unaffected": int(correct[~affected].sum()),
        })
    choices, histories = epoch_summary()
    out = LOCAL / "sensitivity_summary"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("paired_tests", pairs), ("qc_slice_counts", pd.DataFrame(rows)),
                        ("qc_by_class", pd.DataFrame(counts)), ("epoch_choices", choices),
                        ("validation_f1", histories)]:
        table.to_csv(out / f"{name}.csv", index=False)
    print(pairs.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Aggregate results: {out}")


if __name__ == "__main__":
    summarize()
