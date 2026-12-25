"""Train original residual DSSE-Net on all 3,064 Figshare slices in the archived 5×5 patient folds."""

import argparse
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
import random
import re
from statistics import median
from timeit import default_timer as timer

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
    log_loss, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms
from tqdm.auto import tqdm

from notebook_tools import load_definitions
from prepare_data import load_partitions
from residual_checkpoint import CLASSES, EVALUATION_TRANSFORM, INPUT_SHAPE, RESULTS


PROJECT = Path(__file__).resolve().parent
NOTEBOOK = PROJECT / "DSSE_Net_Nested_CV.ipynb"
ARTIFACTS = PROJECT / "nested_cv_artifacts"
OUTPUT_ROOT = PROJECT / "generated" / "res_no_qc_nested_cv"
DEFAULT_RUN = "res_no_qc_v1"
FOLDS = range(5)
SEED = 42
CLASS_TO_INDEX = dict(zip(CLASSES, range(len(CLASSES))))
PROBABILITIES = [f"probability_{name}" for name in CLASSES]
EXPECTED_SPLIT = "554d062a5bd78bc4c2e014e2d53f44d4f5aeb243d2a52a61302bdb90a75d8ea3"
EXPECTED_CROP = "a240fed604b98ac9d65e72c916307a01207740c22cea1ecd7f54acdc59691f29"
EXPECTED_CONFIG = {
    "name": "paper_default", "epochs": 50, "batch_size": 32,
    "learning_rate": 0.001, "weight_decay": 0.0001, "loss": "cross_entropy",
    "optimizer": "Adam", "monitor": "macro_f1",
    "reproducibility_revision": "cublas_workspace_4096_8_v1",
}
INNER_ROLES = {"inner_train": "inner_train", "inner_validation": "inner_tune"}
OUTER_ROLES = {"outer_development": "development", "locked_outer_test": "outer_test"}
LOADER_OFFSETS = dict(zip((*INNER_ROLES, *OUTER_ROLES), (1, 2, 3, 4)))
TRAINING_ROLES = {"inner_train", "outer_development"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    return pd.read_csv(path, dtype={"patient_id": str})


def recover_excluded_crop(row, helpers, padding):
    with h5py.File(PROJECT / row.relative_path, "r") as stream:
        data = stream["cjdata"]
        patient = helpers["decode_matlab_char_array"](data["PID"][()])
        label = int(np.asarray(data["label"][()]).squeeze())
        normalized = helpers["normalize_to_uint8"](data["image"][()])
    if patient != row.patient_id or label != row.raw_label:
        raise ValueError(f"Raw metadata differ from the original census for {row.file_name}.")
    crop, info, _, _ = helpers["crop_brain_extreme_points"](normalized, padding_pixels=padding)
    if crop is None:
        return normalized, f"full_frame_fallback:{info['status']}"
    return crop.copy(), "recreated_auto_crop"


def full_cohort():
    original, retained, outer, inner = load_partitions(ARTIFACTS)
    ref = read_json(PROJECT / RESULTS / "experiment_config.json")
    split = read_json(ARTIFACTS / "split_config.json")
    crop = read_json(ARTIFACTS / "cropping_config.json")
    augmentation = ref["augmentation"]
    expected_augmentation = {
        "application": "on_the_fly_training_only", "input_size": list(INPUT_SHAPE),
        "random_rotation_degrees": [-20, 20], "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5, "validation_random_augmentation": False,
        "outer_test_random_augmentation": False, "batch_size": 32,
        "class_to_index": CLASS_TO_INDEX,
    }
    if (
        ref["candidate_configurations"] != [EXPECTED_CONFIG] or augmentation != expected_augmentation
        or split["assignment_sha256"] != EXPECTED_SPLIT or ref["split_assignment_sha256"] != EXPECTED_SPLIT
        or crop["config_sha256"] != EXPECTED_CROP or ref["crop_config_sha256"] != EXPECTED_CROP
        or (ref["outer_folds"], ref["inner_folds"], split["seed"]) != (5, 5, SEED)
    ):
        raise ValueError("The archived patient split, crop or training settings differ from the expected protocol.")
    if (
        not original.class_name.map(CLASS_TO_INDEX).eq(original.class_index).all()
        or not original.groupby("patient_id").class_index.nunique().eq(1).all()
        or original.groupby("class_name").size().to_dict() != {"glioma": 1426, "meningioma": 708, "pituitary": 930}
    ):
        raise ValueError("The full original class census does not match Figshare v8.")
    crop_hashes = read_csv(ARTIFACTS / "retained_crop_bounds.csv").set_index("file_name", verify_integrity=True)["crop_sha256"]
    if set(crop_hashes.index) != set(retained.file_name):
        raise ValueError("The archived crop checksums do not cover the 2,931 retained slices.")
    helpers = load_definitions(PROJECT, (
        "decode_matlab_char_array", "normalize_to_uint8", "crop_brain_extreme_points",
    ), {"np": np, "cv2": cv2})
    assignment = read_csv(ARTIFACTS / "outer_fold_assignment.csv")
    cohort = original.merge(assignment[["patient_id", "outer_test_fold"]], on="patient_id", validate="many_to_one")
    if len(cohort) != 3064 or cohort.patient_id.nunique() != 233:
        raise ValueError("The full cohort must contain 3,064 original slices and 233 patients.")

    restored, hashes, methods = {}, {}, {}
    for row in cohort.itertuples(index=False):
        if row.file_name in crop_hashes.index:
            with Image.open(PROJECT / row.cropped_relative_path) as source:
                pixels = np.asarray(source.convert("L"))
            digest = sha256(pixels.tobytes()).hexdigest()
            if digest != crop_hashes[row.file_name]:
                raise ValueError(f"Archived crop pixels changed for {row.file_name}.")
            hashes[row.file_name] = digest
            methods[row.file_name] = "archived_crop"
        else:
            pixels, method = recover_excluded_crop(row, helpers, crop["padding_pixels"])
            restored[row.file_name] = pixels
            hashes[row.file_name] = sha256(pixels.tobytes()).hexdigest()
            methods[row.file_name] = method
    cohort["input_sha256"] = cohort.file_name.map(hashes)
    cohort["input_preprocessing"] = cohort.file_name.map(methods)
    cohort["previously_excluded"] = cohort.file_name.isin(restored)
    if len(restored) != 133 or cohort.input_sha256.isna().any():
        raise ValueError("The no-QC cohort must restore all 133 previously excluded slices.")

    *pre_tensor, to_tensor = EVALUATION_TRANSFORM.transforms
    train_transform = transforms.Compose([
        *pre_tensor,
        transforms.RandomRotation(
            augmentation["random_rotation_degrees"],
            interpolation=transforms.InterpolationMode.BILINEAR, fill=0,
        ),
        transforms.RandomHorizontalFlip(augmentation["horizontal_flip_probability"]),
        transforms.RandomVerticalFlip(augmentation["vertical_flip_probability"]),
        to_tensor,
    ])
    return cohort, outer, inner, restored, train_transform, augmentation


class FullSliceDataset(Dataset):
    """Present archived and reconstructed crops through the original loader interface."""

    def __init__(self, rows, restored, transform):
        self.samples = [
            (str(PROJECT / (row.relative_path if row.file_name in restored else row.cropped_relative_path)),
             int(row.class_index))
            for row in rows.itertuples(index=False)
        ]
        self.restored = restored
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        restored = self.restored.get(Path(path).with_suffix(".mat").name)
        if restored is None:
            with Image.open(path) as image:
                pixels = image.convert("RGB")
        else:
            pixels = Image.fromarray(restored).convert("RGB")
        return self.transform(pixels), label


def build_datasets(cohort, outer, inner, restored, train_transform):
    datasets, counts = {}, []
    all_patients = set(cohort.patient_id)
    for fold in FOLDS:
        outer_rows = outer[outer.outer_fold.eq(fold)]
        inner_rows = inner[inner.outer_fold.eq(fold)]
        outer_groups = {role: set(outer_rows.loc[outer_rows.role.eq(key), "patient_id"]) for role, key in OUTER_ROLES.items()}
        dev, test = outer_groups["outer_development"], outer_groups["locked_outer_test"]
        if dev & test or dev | test != all_patients or test != set(cohort.loc[cohort.outer_test_fold.eq(fold), "patient_id"]):
            raise ValueError(f"Outer fold {fold + 1} fails the archived separation check.")
        validation_ids = inner_rows.loc[inner_rows.role.eq("inner_tune"), "patient_id"]
        if not validation_ids.is_unique or set(validation_ids) != dev:
            raise ValueError(f"Each development patient must validate exactly once in outer fold {fold + 1}.")
        groups = {(fold, None, role): ids for role, ids in outer_groups.items()}
        for subfold in FOLDS:
            section = inner_rows[inner_rows.inner_fold.eq(subfold)]
            subgroups = {role: set(section.loc[section.role.eq(key), "patient_id"]) for role, key in INNER_ROLES.items()}
            train, validate = subgroups["inner_train"], subgroups["inner_validation"]
            if train & validate or train | validate != dev:
                raise ValueError(f"Inner split {fold + 1}/{subfold + 1} fails patient separation.")
            groups.update({(fold, subfold, role): ids for role, ids in subgroups.items()})
        for (fold_idx, subfold, role), ids in groups.items():
            rows = cohort.loc[cohort.patient_id.isin(ids)].sort_values(["class_name", "file_name"])
            if set(rows.patient_id) != ids or set(rows.class_index) != set(CLASS_TO_INDEX.values()):
                raise ValueError(f"Missing patients or classes from {fold_idx}/{subfold}/{role}.")
            transform = train_transform if role in TRAINING_ROLES else EVALUATION_TRANSFORM
            datasets[fold_idx, subfold, role] = FullSliceDataset(rows, restored, transform)
            counts.append({
                "outer_fold": fold_idx, "inner_fold": subfold, "role": role,
                "patients": len(ids), "slices": len(rows),
                "previously_excluded_slices_included": int(rows.previously_excluded.sum()),
            })
    counts = pd.DataFrame(counts)
    tests = counts[counts.role.eq("locked_outer_test")]
    if len(tests) != 5 or tests.slices.sum() != 3064 or tests.patients.sum() != 233:
        raise ValueError("The outer test folds must cover every original slice and patient once.")
    return datasets, counts


def original_training_api(datasets, cohort, root, device):
    def create_loaders(outer_fold, inner_fold, *, batch_size, use_augmentation=True, use_crop=True):
        if not use_augmentation or not use_crop:
            raise ValueError("This protocol keeps the original crop and training augmentation.")
        data = {role: datasets[outer_fold, inner_fold, role] for role in INNER_ROLES}
        data.update({role: datasets[outer_fold, None, role] for role in OUTER_ROLES})
        run_seed = SEED + outer_fold * 1000 + inner_fold * 10
        loaders = {
            role: api["make_data_loader"](
                dataset, shuffle=role in TRAINING_ROLES, seed=run_seed + LOADER_OFFSETS[role],
                batch_size=batch_size, num_workers=0,
            )
            for role, dataset in data.items()
        }
        return loaders, data, {}

    names = (
        "SEBlock", "DSSE_Block", "DSSE_Net", "set_reproducibility",
        "seed_data_worker", "make_data_loader", "to_jsonable", "write_json",
        "save_model_checkpoint", "load_dsse_checkpoint", "train_one_epoch",
        "collect_predictions", "compute_classification_metrics", "make_slice_prediction_frame",
        "aggregate_patient_predictions", "safe_candidate_name", "training_config_sha256",
        "train_inner_model", "train_outer_development_model",
    )
    scope = {
        "torch": torch, "nn": nn, "DataLoader": DataLoader, "ExplicitClassImageFolder": FullSliceDataset,
        "np": np, "pd": pd, "os": os, "gc": gc, "random": random, "json": json,
        "sha256": sha256, "Path": Path, "tqdm": tqdm, "timer": timer,
        "DEVICE": device, "PIN_MEMORY": device.type == "cuda", "SEED": SEED,
        "CLASS_NAMES": CLASSES, "CLASS_TO_INDEX": CLASS_TO_INDEX, "IMAGE_SIZE": INPUT_SHAPE[1:],
        "BATCH_SIZE": EXPECTED_CONFIG["batch_size"], "DEFAULT_NUM_WORKERS": 0,
        "OUTER_FOLDS": len(FOLDS), "INNER_FOLDS": len(FOLDS), "RESUME_COMPLETED_RUNS": True,
        "EXPERIMENT_ROOT": root, "PROJECT_ROOT": PROJECT, "slice_manifest": cohort,
        "split_sha256": EXPECTED_SPLIT, "crop_config_sha256": EXPECTED_CROP,
        "create_nested_cv_dataloaders": create_loaders,
    }
    scope.update({function.__name__: function for function in (
        accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
        log_loss, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
    )})
    api = load_definitions(PROJECT, names, scope)
    return api


def outputs(api, slice_frames, root, cohort):
    slices = pd.concat(slice_frames, ignore_index=True)
    expected = cohort.set_index("file_name")
    observed = slices.set_index("file_name")
    if not observed.index.is_unique or set(observed.index) != set(expected.index):
        raise RuntimeError("Expected all 3,064 slices exactly once in the OOF evaluation.")
    expected = expected.loc[observed.index]
    if (
        not observed.outer_fold.eq(expected.outer_test_fold).all()
        or not observed.patient_id.eq(expected.patient_id).all()
        or not observed.true_label.eq(expected.class_index).all()
    ):
        raise RuntimeError("OOF predictions do not match the locked patient assignments.")
    slices["previously_excluded"] = slices.file_name.map(expected.previously_excluded)
    patients = api["aggregate_patient_predictions"](slices)
    if (
        len(patients) != 233 or not patients.patient_id.is_unique
        or patients.slice_count.sum() != 3064 or set(patients.patient_id) != set(cohort.patient_id)
    ):
        raise RuntimeError("Expected one OOF prediction per patient using all available slices.")

    def metrics(data):
        overall, per_class, confusion = api["compute_classification_metrics"](
            data.true_label.to_numpy(), data.predicted_label.to_numpy(), data[PROBABILITIES].to_numpy(),
        )
        return overall, per_class, confusion

    summaries = []
    for unit, rows in (("patient", patients), ("slice", slices)):
        overall, classes, matrix = metrics(rows)
        rows.to_csv(root / f"oof_{unit}_predictions.csv", index=False)
        classes.to_csv(root / f"{unit}_per_class_metrics.csv", index=False)
        pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(root / f"{unit}_confusion_matrix.csv")
        summaries.append({"unit": unit, **overall})
    summary = pd.DataFrame(summaries)
    summary.to_csv(root / "pooled_oof_metrics.csv", index=False)
    fold_metrics = [
        {"outer_fold": int(fold), **metrics(data)[0]}
        for fold, data in patients.groupby("outer_fold")
    ]
    pd.DataFrame(fold_metrics).to_csv(root / "outer_fold_patient_metrics.csv", index=False)
    print(summary[["unit", "samples", "accuracy", "macro_f1", "balanced_accuracy"]].to_string(index=False))


def run_training(api, counts, cohort, augmentation, root, device):
    signature_columns = ["file_name", "patient_id", "class_index", "outer_test_fold", "input_sha256", "input_preprocessing"]
    signature = cohort[signature_columns].sort_values("file_name").to_csv(index=False, lineterminator="\n")
    input_hash = sha256(signature.encode("utf-8")).hexdigest()
    training_config = {**EXPECTED_CONFIG, "qc_policy": "no_slice_exclusions", "input_cohort_sha256": input_hash}
    protocol = {
        "architecture": "DSSE-Net with residual connections", "training_initialization": "from scratch",
        "patient_partitions": "archived stratified 5x5 nested cross-validation",
        "epoch_selection": "earliest maximum slice-level validation macro F1; median of five inner epochs",
        "dataset_images": 3064, "dataset_patients": 233, "manual_exclusions": 0,
        "split_assignment_sha256": EXPECTED_SPLIT, "crop_config_sha256": EXPECTED_CROP,
        "training_config": training_config, "augmentation": augmentation,
        "input_preprocessing_counts": cohort.input_preprocessing.value_counts().to_dict(),
        "notebook_sha256": sha256(NOTEBOOK.read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
    }
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".running"
    with lock.open("x", encoding="utf-8") as marker:
        marker.write(str(os.getpid()))
    try:
        config_path = root / "protocol.json"
        if config_path.is_file() and read_json(config_path) != protocol:
            raise ValueError("The input, code or runtime differs from this run. Use a new run name.")
        if (root / "completed.json").is_file():
            print(f"Complete run already exists in {root}")
            return root
        api["write_json"](config_path, protocol)
        counts.to_csv(root / "fold_cohort_counts.csv", index=False)
        cohort.to_csv(root / "full_slice_manifest.csv", index=False)
        choices = []
        for fold in FOLDS:
            for subfold in FOLDS:
                result = api["train_inner_model"](fold, subfold, training_config, candidate_index=0)
                choices.append({
                    "outer_fold": fold, "inner_fold": subfold,
                    "best_epoch": result["best_epoch"],
                    "best_validation_slice_macro_f1": result["best_validation_macro_f1"],
                })
        selection = pd.DataFrame(choices)
        durations = [
            int(median(selection.loc[selection.outer_fold.eq(fold), "best_epoch"].tolist()))
            for fold in FOLDS
        ]
        plan = {"chosen_before_outer_evaluation": True, "refit_epochs_by_outer_fold": durations}
        plan_path = root / "locked_epoch_plan.json"
        if plan_path.is_file() and read_json(plan_path) != plan:
            raise ValueError("The reconstructed epoch choices differ from the locked plan.")
        selection.to_csv(root / "inner_epoch_choices.csv", index=False)
        api["write_json"](plan_path, plan)

        slice_frames = []
        for fold, epochs in enumerate(durations):
            model, _, loaders, data = api["train_outer_development_model"](fold, training_config, epochs)
            test = api["collect_predictions"](model, loaders["locked_outer_test"], nn.CrossEntropyLoss())
            slices = api["make_slice_prediction_frame"](test, data["locked_outer_test"], fold)
            slice_frames.append(slices)
            del model
        outputs(api, slice_frames, root, cohort)
        api["write_json"](root / "completed.json", {"patients": 233, "slices": 3064})
        print(f"Results and checkpoints saved in {root}")
        return root
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Start training after verifying the full cohort.")
    parser.add_argument("--run-name", default=DEFAULT_RUN, help="Use the same name to resume completed fits.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_name):
        parser.error("Run name must use up to 80 letters, digits, underscores or hyphens.")
    if args.train and (not torch.cuda.is_available() or os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8"):
        parser.error("The archived training protocol requires CUDA and CUBLAS_WORKSPACE_CONFIG=:4096:8.")
    cohort, outer, inner, restored, train_transform, augmentation = full_cohort()
    datasets, counts = build_datasets(cohort, outer, inner, restored, train_transform)
    print("Verified 3,064 slices from 233 patients, all 133 restored slices and the archived 25 inner splits.")
    print(cohort.input_preprocessing.value_counts().to_string())
    print(counts[counts.role.eq("locked_outer_test")][["outer_fold", "patients", "slices", "previously_excluded_slices_included"]].to_string(index=False))
    device = torch.device("cuda" if args.train else "cpu")
    root = OUTPUT_ROOT / args.run_name
    api = original_training_api(datasets, cohort, root, device)
    if not args.train:
        print("Preflight complete. Training is disabled unless --train is passed.")
        return None
    return run_training(api, counts, cohort, augmentation, root, device)


if __name__ == "__main__":
    main()
