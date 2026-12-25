"""Compare two inner epoch-selection rules for the archived residual DSSE-Net."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from statistics import median
from types import SimpleNamespace

# Set this before importing torch, as in the original notebook.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, recall_score
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm.auto import tqdm

from notebook_tools import load_definitions
from prepare_data import load_partitions
from residual_checkpoint import CLASSES, EVALUATION_TRANSFORM, INPUT_SHAPE, RESULTS


PROJECT = Path(__file__).resolve().parent
ARTIFACTS = PROJECT / "nested_cv_artifacts"
ARCHIVE = PROJECT / RESULTS
OUTPUT_ROOT = PROJECT / "generated" / "epoch_selection_comparison"
FOLDS = range(5)
SEED = 42
CLASSES_BY_INDEX = dict(enumerate(CLASSES))
CLASS_TO_INDEX = {name: index for index, name in CLASSES_BY_INDEX.items()}
LABELS = list(CLASSES_BY_INDEX)
PROBABILITY_COLUMNS = [f"probability_{name}" for name in CLASSES]
RULES = ("slice", "patient")
EXPECTED_SPLIT = "554d062a5bd78bc4c2e014e2d53f44d4f5aeb243d2a52a61302bdb90a75d8ea3"
EXPECTED_CROP = "a240fed604b98ac9d65e72c916307a01207740c22cea1ecd7f54acdc59691f29"
TRAINING_CONFIG = {
    "name": "paper_default", "epochs": 50, "batch_size": 32,
    "learning_rate": 0.001, "weight_decay": 0.0001,
    "loss": "cross_entropy", "optimizer": "Adam", "monitor": "macro_f1",
    "reproducibility_revision": "cublas_workspace_4096_8_v1",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archived_inputs(device):
    """Read the original manifests, transforms, model and training utilities."""
    _, slices, outer, inner = load_partitions(ARTIFACTS)
    reference = read_json(ARCHIVE / "experiment_config.json")
    augmentation = reference["augmentation"]
    expected_augmentation = {
        "application": "on_the_fly_training_only", "input_size": list(INPUT_SHAPE),
        "random_rotation_degrees": [-20, 20], "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5, "validation_random_augmentation": False,
        "outer_test_random_augmentation": False, "batch_size": 32,
        "class_to_index": CLASS_TO_INDEX,
    }
    expected = {
        "augmentation": expected_augmentation, "class_to_index": CLASS_TO_INDEX,
        "candidate_configurations": [TRAINING_CONFIG], "dataset_images": 2931,
        "dataset_patients": 233, "outer_folds": 5, "inner_folds": 5,
        "split_assignment_sha256": EXPECTED_SPLIT, "crop_config_sha256": EXPECTED_CROP,
        "device": "cuda",
    }
    if any(reference.get(key) != value for key, value in expected.items()):
        raise ValueError("The archived RES configuration does not match this comparison protocol.")
    if (
        read_json(ARTIFACTS / "split_config.json")["assignment_sha256"] != EXPECTED_SPLIT
        or read_json(ARTIFACTS / "cropping_config.json")["config_sha256"] != EXPECTED_CROP
        or (PROJECT / "nested_cv_cropped" / "split_and_crop_sha256.txt").read_text().strip()
        != f"{EXPECTED_SPLIT}:{EXPECTED_CROP}"
    ):
        raise ValueError("The materialized folds need to match the archived RES split and crop.")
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
    scope = {
        "torch": torch, "nn": nn, "DataLoader": DataLoader, "ImageFolder": ImageFolder,
        "np": np, "pd": pd, "random": random, "os": os, "json": json, "Path": Path,
        "DEVICE": device, "PIN_MEMORY": device.type == "cuda",
        "BATCH_SIZE": TRAINING_CONFIG["batch_size"], "DEFAULT_NUM_WORKERS": 0,
        "CLASS_TO_INDEX": CLASS_TO_INDEX, "CLASS_NAMES": CLASSES,
        "IMAGE_SIZE": INPUT_SHAPE[1:], "split_sha256": EXPECTED_SPLIT,
        "crop_config_sha256": EXPECTED_CROP, "slice_manifest": slices,
    }
    api = SimpleNamespace(**load_definitions(PROJECT, (
        "ExplicitClassImageFolder", "seed_data_worker", "make_data_loader",
        "SEBlock", "DSSE_Block", "DSSE_Net", "set_reproducibility", "to_jsonable",
        "write_json", "save_model_checkpoint", "train_one_epoch", "collect_predictions",
        "make_slice_prediction_frame", "aggregate_patient_predictions",
    ), scope))
    lookup = slices.set_index("file_name")[["patient_id", "class_index"]]
    if not lookup.groupby("patient_id")["class_index"].nunique().eq(1).all():
        raise ValueError("A patient has more than one reference class in the retained cohort.")
    datasets = {}
    for fold in FOLDS:
        folder = PROJECT / "nested_cv_cropped" / f"outer_fold_{fold}"
        outer_roles = outer[outer["outer_fold"].eq(fold)]
        for role, directory in (("development", "train"), ("outer_test", "test")):
            patients = outer_roles.loc[outer_roles["role"].eq(role), "patient_id"]
            datasets[role, fold] = checked_dataset(
                api, folder / directory, patients, lookup,
                train_transform if role == "development" else EVALUATION_TRANSFORM,
            )
        inner_roles = inner[inner["outer_fold"].eq(fold)]
        valid_patients = inner_roles.loc[inner_roles["role"].eq("inner_tune"), "patient_id"]
        development = outer_roles.loc[outer_roles["role"].eq("development"), "patient_id"]
        if valid_patients.duplicated().any() or set(valid_patients) != set(development):
            raise ValueError(f"Each development patient must validate once in outer fold {fold}.")
        for subfold in FOLDS:
            subfolder = folder / "inner_folds" / f"inner_fold_{subfold}"
            membership = inner_roles[inner_roles["inner_fold"].eq(subfold)]
            for role, directory in (("inner_train", "train"), ("inner_tune", "validation")):
                patients = membership.loc[membership["role"].eq(role), "patient_id"]
                datasets[role, fold, subfold] = checked_dataset(
                    api, subfolder / directory, patients, lookup,
                    train_transform if role == "inner_train" else EVALUATION_TRANSFORM,
                )
    return api, datasets, lookup


def checked_dataset(api, folder, patients, lookup, transform):
    dataset = api.ExplicitClassImageFolder(folder, transform=transform)
    expected = lookup[lookup["patient_id"].isin(patients)]
    keys = [Path(path).with_suffix(".mat").name for path, _ in dataset.samples]
    if len(keys) != len(expected) or set(keys) != set(expected.index):
        raise ValueError(f"Image membership differs from archived patient roles: {folder}")
    labels = [label for _, label in dataset.samples]
    if list(expected.loc[keys, "class_index"]) != labels or set(labels) != set(LABELS):
        raise ValueError(f"Image labels or class coverage differ from the archive: {folder}")
    dataset.sample_manifest = expected.loc[keys].reset_index()
    return dataset


def macro_f1(actual, predicted):
    return float(f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0))


def validation_f1(output, samples):
    if not np.array_equal(output["y_true"], samples["class_index"].to_numpy()):
        raise ValueError("Validation predictions are out of order or have inconsistent labels.")
    # Accumulate probabilities in float64, as in the archived outer aggregation.
    by_slice = samples[["patient_id", "class_index"]].join(
        pd.DataFrame(output["probabilities"].astype("float64"), columns=PROBABILITY_COLUMNS)
    )
    by_patient = by_slice.groupby(["patient_id", "class_index"])[PROBABILITY_COLUMNS].mean().reset_index()
    return {
        "slice_macro_f1": macro_f1(output["y_true"], output["y_pred"]),
        "patient_macro_f1": macro_f1(
            by_patient["class_index"], by_patient[PROBABILITY_COLUMNS].to_numpy().argmax(axis=1)
        ),
    }


def epoch_choices(history):
    if history["epoch"].tolist() != list(range(1, TRAINING_CONFIG["epochs"] + 1)):
        raise ValueError("Unexpected inner history. Each rule requires the full 50-epoch trajectory.")
    row = {}
    for rule in RULES:
        metric = history[f"{rule}_macro_f1"]
        if not np.isfinite(metric).all() or not metric.between(0, 1).all():
            raise ValueError(f"Invalid validation F1 values for {rule}.")
        # idxmax returns the first maximum in chronological order.
        chosen = history.loc[metric.idxmax()]
        row[f"{rule}_best_epoch"] = int(chosen["epoch"])
        for score_rule in RULES:
            row[f"{score_rule}_f1_at_{rule}_best"] = float(chosen[f"{score_rule}_macro_f1"])
    return row


def new_fit(api, device, seed):
    api.set_reproducibility(seed)
    model = api.DSSE_Net(num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=TRAINING_CONFIG["learning_rate"], weight_decay=TRAINING_CONFIG["weight_decay"]
    )
    return model, nn.CrossEntropyLoss(), optimizer


def inner_fit(api, datasets, device, root, fold, subfold):
    output = root / "inner" / f"outer_{fold}" / f"inner_{subfold}"
    history_path = output / "history.csv"
    completed = output / "completed.json"
    if completed.is_file():
        if not all((output / f).is_file() for f in ("validation_samples.csv", "validation_probabilities.npz")):
            raise RuntimeError(f"Incomplete saved validation artifacts: {output}")
        history = pd.read_csv(history_path, float_precision="round_trip")
    else:
        model_seed = SEED + fold * 10000 + subfold * 100
        model, loss, optimizer = new_fit(api, device, model_seed)
        loader_seed = SEED + fold * 1000 + subfold * 10
        training = api.make_data_loader(datasets["inner_train", fold, subfold], shuffle=True, seed=loader_seed + 1)
        validation_data = datasets["inner_tune", fold, subfold]
        validation = api.make_data_loader(validation_data, shuffle=False, seed=loader_seed + 2)
        rows, probabilities = [], []
        progress = tqdm(range(1, TRAINING_CONFIG["epochs"] + 1), desc=f"Outer {fold+1} / inner {subfold+1}", unit="epoch")
        for epoch in progress:
            training_stats = api.train_one_epoch(model, training, loss, optimizer)
            predictions = api.collect_predictions(model, validation, loss)
            scores = validation_f1(predictions, validation_data.sample_manifest)
            probabilities.append(predictions["probabilities"])
            rows.append({
                "epoch": epoch, "train_loss": training_stats["loss"],
                "train_accuracy": training_stats["accuracy"], "validation_loss": predictions["loss"], **scores,
            })
            progress.set_postfix(SliceF1=f"{scores['slice_macro_f1']:.4f}", PatientF1=f"{scores['patient_macro_f1']:.4f}")
        history = pd.DataFrame(rows)
        epoch_choices(history)
        output.mkdir(parents=True, exist_ok=True)
        history.to_csv(history_path, index=False)
        validation_data.sample_manifest.to_csv(output / "validation_samples.csv", index=False)
        np.savez_compressed(
            output / "validation_probabilities.npz", epochs=history["epoch"].to_numpy(),
            probabilities=np.stack(probabilities), class_names=np.asarray(CLASSES),
        )
        api.write_json(completed, {"model_seed": model_seed, "validation_patients": int(validation_data.sample_manifest["patient_id"].nunique())})
    return {"outer_fold": fold, "inner_fold": subfold, **epoch_choices(history)}


def lock_epoch_plan(api, results, root):
    chosen = pd.DataFrame(results)
    plan = []
    for fold in FOLDS:
        subset = chosen[chosen["outer_fold"].eq(fold)]
        item = {"outer_fold": fold}
        for rule in RULES:
            epochs = subset.sort_values("inner_fold")[f"{rule}_best_epoch"].astype(int).tolist()
            item[f"{rule}_inner_epochs"] = epochs
            item[f"{rule}_refit_epochs"] = int(median(epochs))
        plan.append(item)
    path = root / "locked_epoch_plan.json"
    payload = {"chosen_before_outer_evaluation": True, "tie_rule": "earliest_epoch", "folds": plan}
    if path.is_file() and read_json(path) != payload:
        raise RuntimeError("The recomputed plan differs from the locked selections. Use a new run name.")
    chosen.to_csv(root / "inner_epoch_choices.csv", index=False)
    api.write_json(path, payload)
    return plan


def refit(api, datasets, device, root, choice):
    """Train the common outer trajectory and save weights at both locked epochs."""
    fold = choice["outer_fold"]
    epochs = sorted({choice[f"{rule}_refit_epochs"] for rule in RULES})
    folder = root / "models" / f"outer_{fold}"
    checkpoints = {epoch: folder / f"refit_epoch_{epoch:02}.pt" for epoch in epochs}
    done = folder / "completed.json"
    if done.is_file():
        if read_json(done)["epochs"] != epochs or not all(p.is_file() for p in checkpoints.values()):
            raise RuntimeError(f"Saved outer refit is inconsistent: {folder}")
        return checkpoints
    model, loss, optimizer = new_fit(api, device, SEED + 500000 + fold)
    loader = api.make_data_loader(datasets["development", fold], shuffle=True, seed=SEED + fold * 1000 + 3)
    rows = []
    progress = tqdm(range(1, max(epochs) + 1), desc=f"Outer {fold+1} refit", unit="epoch")
    for epoch in progress:
        stats = api.train_one_epoch(model, loader, loss, optimizer)
        rows.append({"epoch": epoch, **stats})
        progress.set_postfix(loss=f"{stats['loss']:.4f}", accuracy=f"{stats['accuracy']:.2%}")
        if epoch in checkpoints:
            api.save_model_checkpoint(
                checkpoints[epoch], model=model, optimizer=optimizer, epoch=epoch,
                outer_fold=fold, inner_fold=None, training_config=TRAINING_CONFIG,
                metrics=stats, checkpoint_type="final_outer_development_refit",
            )
    pd.DataFrame(rows).to_csv(folder / "history.csv", index=False)
    api.write_json(done, {"epochs": epochs})
    return checkpoints


def evaluate_refits(api, datasets, device, plan, checkpoints):
    by_rule = {rule: [] for rule in RULES}
    for choice in plan:
        fold = choice["outer_fold"]
        fold_results = {}
        test = datasets["outer_test", fold]
        loader = api.make_data_loader(test, shuffle=False, seed=SEED + fold * 1000 + 4)
        for rule in RULES:
            epoch = choice[f"{rule}_refit_epochs"]
            if epoch not in fold_results:
                with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                    saved = torch.load(checkpoints[fold][epoch], map_location="cpu", weights_only=True)
                expected = {
                    "outer_fold": fold, "epoch": epoch, "architecture": "DSSE_Net",
                    "inner_fold": None, "checkpoint_type": "final_outer_development_refit",
                    "input_shape": list(INPUT_SHAPE),
                    "training_config": TRAINING_CONFIG, "class_to_index": CLASS_TO_INDEX,
                    "split_assignment_sha256": EXPECTED_SPLIT, "crop_config_sha256": EXPECTED_CROP,
                }
                if any(saved[key] != value for key, value in expected.items()):
                    raise ValueError(f"Refit checkpoint metadata mismatch: outer {fold}, epoch {epoch}")
                model = api.DSSE_Net(num_classes=len(CLASSES)).to(device)
                model.load_state_dict(saved["model_state_dict"], strict=True)
                prediction = api.collect_predictions(model, loader, nn.CrossEntropyLoss())
                slices = api.make_slice_prediction_frame(prediction, test, fold)
                fold_results[epoch] = (slices, api.aggregate_patient_predictions(slices))
                del model
            by_rule[rule].append(fold_results[epoch])
    return by_rule


def performance(actual, predicted):
    recalls = recall_score(actual, predicted, labels=LABELS, average=None, zero_division=0)
    return {
        "n": len(actual), "macro_f1": macro_f1(actual, predicted),
        "accuracy": float(accuracy_score(actual, predicted)), "balanced_accuracy": float(recalls.mean()),
        **{f"recall_{name}": float(recalls[label]) for label, name in CLASSES_BY_INDEX.items()},
    }


def paired_summary(pair):
    actual = pair["true_label"].to_numpy()
    a = pair["predicted_label_slice"].to_numpy()
    b = pair["predicted_label_patient"].to_numpy()
    rng = np.random.default_rng(920042)
    strata = [np.flatnonzero(actual == label) for label in LABELS]
    differences = []
    for _ in range(2000):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        differences.append([
            macro_f1(actual[index], b[index]) - macro_f1(actual[index], a[index]),
            ((b[index] == actual[index]).sum() - (a[index] == actual[index]).sum()) / len(index),
        ])
    bounds = np.quantile(differences, [0.025, 0.975], axis=0)
    stats_a, stats_b = performance(actual, a), performance(actual, b)
    return {
        "contrast": "patient-selected minus slice-selected",
        "changed_patient_predictions": int((a != b).sum()),
        "slice_only_correct": int(((a == actual) & (b != actual)).sum()),
        "patient_only_correct": int(((b == actual) & (a != actual)).sum()),
        "bootstrap": "2000 paired patient resamples stratified by true class, conditional on the saved predictions",
        "macro_f1_delta": stats_b["macro_f1"] - stats_a["macro_f1"],
        "macro_f1_delta_ci95": bounds[:, 0].tolist(),
        "accuracy_delta": stats_b["accuracy"] - stats_a["accuracy"],
        "accuracy_delta_ci95": bounds[:, 1].tolist(),
    }


def write_results(api, root, by_rule, lookup):
    pooled, fold_rows = {}, []
    for rule, folds in by_rule.items():
        all_slices = pd.concat([slices for slices, _ in folds], ignore_index=True)
        all_patients = pd.concat([patients for _, patients in folds], ignore_index=True)
        if (
            not all_slices["file_name"].is_unique or set(all_slices["file_name"]) != set(lookup.index)
            or not all_patients["patient_id"].is_unique or set(all_patients["patient_id"]) != set(lookup["patient_id"])
        ):
            raise ValueError(f"Incomplete or duplicate OOF coverage for rule {rule}.")
        all_slices.to_csv(root / f"{rule}_selected_oof_slices.csv", index=False)
        all_patients.to_csv(root / f"{rule}_selected_oof_patients.csv", index=False)
        pooled[rule] = all_patients
        for fold, (_, patients) in enumerate(folds):
            fold_rows.append({"rule": rule, "outer_fold": fold, **performance(patients.true_label, patients.predicted_label)})
    pair = pooled["slice"].merge(
        pooled["patient"], on=["outer_fold", "patient_id", "true_label", "true_class"],
        validate="one_to_one", suffixes=("_slice", "_patient"),
    )
    if len(pair) != 233:
        raise ValueError("The arms did not evaluate the same patients in the same outer folds.")
    aggregate = pd.DataFrame([
        {"rule": rule, **performance(data.true_label, data.predicted_label)}
        for rule, data in pooled.items()
    ])
    aggregate.to_csv(root / "pooled_patient_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(root / "outer_fold_patient_metrics.csv", index=False)
    api.write_json(root / "paired_patient_comparison.json", paired_summary(pair))
    archive_path = ARCHIVE / "oof_evaluation" / "oof_patient_level_predictions.csv"
    if archive_path.is_file():
        archived = pd.read_csv(archive_path, dtype={"patient_id": str})
        replay = archived.merge(
            pooled["slice"], on=["outer_fold", "patient_id", "true_label", "true_class"],
            validate="one_to_one", suffixes=("_archive", "_replay"),
        )
        if len(replay) != len(archived) or len(replay) != 233:
            raise ValueError("The replay does not match the archived outer evaluation cohort.")
        api.write_json(root / "archived_slice_replay_check.json", {
            "archived_slice_selected": performance(replay.true_label, replay.predicted_label_archive),
            "rerun_slice_selected": performance(replay.true_label, replay.predicted_label_replay),
            "changed_patient_predictions": int((replay.predicted_label_archive != replay.predicted_label_replay).sum()),
        })
    print(aggregate.to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Explicitly start the 5x5 sensitivity run.")
    parser.add_argument("--run-name", default="res_epoch_selection_v1", help="Use the same name to resume completed fits.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_name):
        parser.error("Run name must use up to 80 letters, digits, underscores or hyphens.")
    if args.train and (not torch.cuda.is_available() or os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8"):
        parser.error("Training requires CUDA and CUBLAS_WORKSPACE_CONFIG=:4096:8 as in the archived run.")
    device = torch.device("cuda" if args.train else "cpu")
    api, datasets, lookup = archived_inputs(device)
    print("Verified the 25 inner splits, five development/test splits, and 2,931 slices from 233 patients.")
    if not args.train:
        print("Preflight only. Pass --train to start the comparison.")
        return None
    root = OUTPUT_ROOT / args.run_name
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".running"
    with lock.open("x", encoding="utf-8") as active:
        active.write(str(os.getpid()))
    try:
        protocol = {
            "configuration": TRAINING_CONFIG, "split_sha256": EXPECTED_SPLIT,
            "crop_sha256": EXPECTED_CROP, "rules": list(RULES),
            "training_notebook_sha256": sha256((PROJECT / "DSSE_Net_Nested_CV.ipynb").read_bytes()).hexdigest(),
            "comparison_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                         "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                         "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()},
            "device": torch.cuda.get_device_name(device),
        }
        config = root / "protocol.json"
        if config.is_file() and read_json(config) != protocol:
            raise RuntimeError("Protocol or runtime changed. Use a new run name.")
        if (root / "completed.json").is_file():
            print(f"Complete run already exists: {root}")
            return root
        api.write_json(config, protocol)
        results = [inner_fit(api, datasets, device, root, fold, subfold) for fold in FOLDS for subfold in FOLDS]
        plan = lock_epoch_plan(api, results, root)
        checkpoints = {row["outer_fold"]: refit(api, datasets, device, root, row) for row in plan}
        write_results(api, root, evaluate_refits(api, datasets, device, plan, checkpoints), lookup)
        api.write_json(root / "completed.json", {"patients": 233, "slices": 2931})
        print(f"Results saved to {root}")
        return root
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
