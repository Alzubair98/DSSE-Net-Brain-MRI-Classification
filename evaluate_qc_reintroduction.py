"""Score all 3,064 Figshare slices with the frozen, fold-matched residual models.

The retained arm uses the archived crops. The all-slice arm adds the 133 omitted
slices after the original automatic crop. This evaluation never fits a model.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score, recall_score
import torch

from notebook_tools import load_definitions
from prepare_data import load_partitions
from residual_checkpoint import CLASSES, EVALUATION_TRANSFORM, RESULTS, load_refit, residual_model


PROJECT = Path(__file__).resolve().parent
REFERENCE = PROJECT / RESULTS
ARTIFACTS = PROJECT / "nested_cv_artifacts"
OUTPUT = PROJECT / "generated" / "qc_reintroduction_frozen"
LABELS = list(range(len(CLASSES)))
PROBABILITIES = [f"probability_{name}" for name in CLASSES]
IDENTITY = ["file_name", "patient_id", "outer_fold", "true_label"]
NO_QC = "all_3064"
WITH_QC = "retained_2931"


def read_csv(path):
    return pd.read_csv(path, dtype={"patient_id": str})


def image_tensor(project, row, transforms, crop_hashes, crop_padding):
    if not row.reintroduced:
        with Image.open(project / row.cropped_relative_path) as source:
            pixels = np.asarray(source.convert("L"))
        if sha256(pixels.tobytes()).hexdigest() != crop_hashes[row.file_name]:
            raise ValueError(f"Archived crop pixels do not match the manifest for {row.file_name}")
        return EVALUATION_TRANSFORM(Image.fromarray(pixels)), "archived_crop"

    with h5py.File(project / row.relative_path, "r") as stream:
        data = stream["cjdata"]
        patient = transforms["decode_matlab_char_array"](data["PID"][()])
        label = int(np.asarray(data["label"][()]).squeeze())
        normalized = transforms["normalize_to_uint8"](data["image"][()])
    if patient != row.patient_id or label != row.raw_label:
        raise ValueError(f"Raw metadata do not match the manifest for {row.file_name}")
    crop, info, _, _ = transforms["crop_brain_extreme_points"](normalized, padding_pixels=crop_padding)
    # Retain a decodable image even when the automatic crop cannot produce an ROI.
    pixels = normalized if crop is None else crop
    source = f"full_frame_fallback:{info['status']}" if crop is None else "recreated_auto_crop"
    return EVALUATION_TRANSFORM(Image.fromarray(pixels)), source


@torch.inference_mode()
def score(cohort, archive, crop_hashes, crop_padding, device):
    notebook = load_definitions(PROJECT, (
        "decode_matlab_char_array", "normalize_to_uint8", "crop_brain_extreme_points",
    ), {"np": np, "cv2": cv2})
    predictions = []
    for fold in range(5):
        model = load_refit(residual_model(PROJECT), REFERENCE, "DSSE_Net", fold, REFERENCE).to(device)
        retained_order = archive.loc[archive.outer_fold.eq(fold), "file_name"]
        reinstated_order = cohort.loc[cohort.outer_fold.eq(fold) & cohort.reintroduced].index.sort_values()
        print(f"Outer fold {fold + 1}: {len(retained_order)} archived crops and {len(reinstated_order)} reintroduced slices.", flush=True)
        # Preserve the original batch ordering for the archived arm.
        for names in (retained_order, reinstated_order):
            group = cohort.loc[names].reset_index()
            for start in range(0, len(group), 32):
                subset = group.iloc[start:start + 32]
                inputs = [image_tensor(PROJECT, row, notebook, crop_hashes, crop_padding)
                          for row in subset.itertuples(index=False)]
                images, methods = zip(*inputs)
                scores = torch.softmax(model(torch.stack(images).to(device)), dim=1).cpu().numpy()
                if not np.isfinite(scores).all() or not np.allclose(scores.sum(axis=1), 1):
                    raise ValueError(f"Invalid probabilities in outer fold {fold + 1}.")
                rows = subset[IDENTITY + ["true_class", "reintroduced"]].copy()
                rows[PROBABILITIES] = scores
                rows["predicted_label"] = scores.argmax(axis=1)
                rows["preprocessing"] = methods
                predictions.append(rows)
        del model
    return pd.concat(predictions, ignore_index=True)


def aggregate(slices):
    patients = slices.groupby(["outer_fold", "patient_id", "true_label", "true_class"], as_index=False).agg(
        **{column: (column, "mean") for column in PROBABILITIES},
        slices=("file_name", "size"), reintroduced_slices=("reintroduced", "sum"),
    )
    patients["predicted_label"] = patients[PROBABILITIES].to_numpy().argmax(axis=1)
    return patients


def metrics(rows):
    targets = rows.true_label.to_numpy()
    predictions = rows.predicted_label.to_numpy()
    recalls = recall_score(targets, predictions, labels=LABELS, average=None, zero_division=0)
    correct = int((targets == predictions).sum())
    return {
        "n": len(rows), "correct": correct, "accuracy": correct / len(rows),
        "macro_f1": f1_score(targets, predictions, labels=LABELS, average="macro", zero_division=0),
        "balanced_accuracy": recalls.mean(),
        **{f"recall_{name}": recalls[index] for index, name in enumerate(CLASSES)},
    }


def paired_statistics(pair):
    actual = pair.true_label.to_numpy()
    retained = pair.predicted_label_retained.to_numpy()
    full = pair.predicted_label_all.to_numpy()
    correct_retained = retained == actual
    correct_full = full == actual
    changed = retained != full
    affected = pair.reintroduced_slices_all.gt(0).to_numpy()
    if affected.sum() != 56 or changed[~affected].any():
        raise ValueError("The cohort changed beyond the 56 patients who had slices reintroduced.")
    rng = np.random.default_rng(920042)
    strata = [np.flatnonzero(actual == label) for label in LABELS]
    differences = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(stratum, len(stratum), replace=True) for stratum in strata])
        differences.append([
            correct_full[idx].mean() - correct_retained[idx].mean(),
            f1_score(actual[idx], full[idx], labels=LABELS, average="macro", zero_division=0)
            - f1_score(actual[idx], retained[idx], labels=LABELS, average="macro", zero_division=0),
        ])
    intervals = np.quantile(differences, [0.025, 0.975], axis=0)
    return {
        "comparand": "all 3064 slices minus the retained 2931, same pretrained fold refits",
        "patients_with_reintroduced_slices": int(affected.sum()),
        "affected_correct_retained": int(correct_retained[affected].sum()),
        "affected_correct_all": int(correct_full[affected].sum()),
        "changed_patient_predictions": int(changed.sum()),
        "correct_only_without_exclusions": int((correct_full & ~correct_retained).sum()),
        "correct_only_with_exclusions": int((correct_retained & ~correct_full).sum()),
        "changed_predictions_by_true_class": {
            name: int((changed & (actual == index)).sum()) for index, name in enumerate(CLASSES)
        },
        "accuracy_delta": float(correct_full.mean() - correct_retained.mean()),
        "accuracy_delta_ci95": intervals[:, 0].tolist(),
        "macro_f1_delta": float(f1_score(actual, full, average="macro") - f1_score(actual, retained, average="macro")),
        "macro_f1_delta_ci95": intervals[:, 1].tolist(),
        "interval_method": "2000 paired patient bootstrap resamples stratified by true class, conditional on the saved predictions",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory to preserve the existing results.")
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    original, retained, _, _ = load_partitions(ARTIFACTS)
    assignment = read_csv(ARTIFACTS / "outer_fold_assignment.csv")
    cohort = original.merge(assignment[["patient_id", "outer_test_fold"]], on="patient_id", validate="many_to_one")
    cohort = cohort.rename(columns={"outer_test_fold": "outer_fold", "class_name": "true_class", "class_index": "true_label"})
    cohort["reintroduced"] = ~cohort.file_name.isin(retained.file_name)
    cohort = cohort.set_index("file_name", verify_integrity=True)
    original_oof = read_csv(REFERENCE / "oof_evaluation" / "oof_slice_level_predictions.csv")
    expected = cohort[~cohort.reintroduced].reset_index()
    if set(expected[IDENTITY].itertuples(index=False, name=None)) != set(original_oof[IDENTITY].itertuples(index=False, name=None)):
        raise ValueError("Retained images and archived predictions differ in slice, class, patient or fold assignment.")
    crop_config = json.loads((ARTIFACTS / "cropping_config.json").read_text(encoding="utf-8"))
    ref_config = json.loads((REFERENCE / "experiment_config.json").read_text(encoding="utf-8"))
    if crop_config["config_sha256"] != ref_config["crop_config_sha256"]:
        raise ValueError("Crop configuration does not match the refits.")
    crop_hashes = read_csv(ARTIFACTS / "retained_crop_bounds.csv").set_index("file_name", verify_integrity=True)["crop_sha256"]
    if set(crop_hashes.index) != set(retained.file_name):
        raise ValueError("Crop hashes do not cover all retained slices.")

    full_slices = score(cohort, original_oof, crop_hashes, crop_config["padding_pixels"], device)
    retained_slices = full_slices[~full_slices.reintroduced]
    if len(full_slices) != 3064 or not full_slices.file_name.is_unique or set(full_slices.file_name) != set(cohort.index):
        raise ValueError("The full evaluation did not cover all 3,064 original slices exactly once.")
    replay = retained_slices.merge(original_oof, on=IDENTITY, suffixes=("_replay", "_archive"), validate="one_to_one")
    if len(replay) != 2931 or not replay.predicted_label_replay.eq(replay.predicted_label_archive).all():
        raise ValueError("The retained-slice arm did not reproduce the archived slice labels.")
    current = replay[[f"{p}_replay" for p in PROBABILITIES]].to_numpy()
    archived = replay[[f"{p}_archive" for p in PROBABILITIES]].to_numpy()
    if not np.allclose(current, archived, rtol=5e-5, atol=5e-5):
        raise ValueError("Retained-slice probabilities differ from the archived refit output.")

    # Use float64 means, as in the original aggregation over saved slice probabilities.
    full_slices[PROBABILITIES] = full_slices[PROBABILITIES].astype("float64")
    retained_slices = full_slices[~full_slices.reintroduced]
    retained_patients, full_patients = aggregate(retained_slices), aggregate(full_slices)
    pair = retained_patients.merge(
        full_patients, on=["outer_fold", "patient_id", "true_label", "true_class"],
        suffixes=("_retained", "_all"), validate="one_to_one",
    )
    if len(pair) != len(retained_patients) or len(pair) != len(full_patients) or len(pair) != 233:
        raise ValueError("The two arms must each cover the same 233 patients exactly once.")
    original_patients = read_csv(REFERENCE / "oof_evaluation" / "oof_patient_level_predictions.csv")
    restored = retained_patients.merge(
        original_patients, on=["outer_fold", "patient_id", "true_label"],
        suffixes=("_replay", "_archive"), validate="one_to_one",
    )
    if len(restored) != 233 or not restored.predicted_label_replay.eq(restored.predicted_label_archive).all():
        raise ValueError("The retained arm did not reproduce the 233 archived patient classifications.")

    results = pd.DataFrame([
        {"policy": policy, "unit": unit, **metrics(rows)}
        for policy, slices, patients in (
            (WITH_QC, retained_slices, retained_patients), (NO_QC, full_slices, full_patients),
        )
        for unit, rows in (("patient", patients), ("slice", slices))
    ])
    paired = paired_statistics(pair)
    metadata = {
        "protocol": "fixed-checkpoint patient-disjoint test-time QC sensitivity",
        "training": False, "split_assignment_sha256": ref_config["split_assignment_sha256"],
        "crop_config_sha256": ref_config["crop_config_sha256"], "device": str(device),
        "retained_prediction_max_abs_diff_from_archive": float(np.max(np.abs(current - archived))),
        "preprocessing_counts": full_slices["preprocessing"].value_counts().to_dict(),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    results.to_csv(args.output / "metrics.csv", index=False)
    full_slices.to_csv(args.output / "all_slice_predictions.csv", index=False)
    pair.to_csv(args.output / "paired_patient_predictions.csv", index=False)
    (args.output / "comparison.json").write_text(json.dumps({**metadata, **paired}, indent=2), encoding="utf-8")
    print(results.to_string(index=False))
    print(json.dumps(paired, indent=2))
    print(f"Results saved in {args.output.resolve()}")


if __name__ == "__main__":
    main()
