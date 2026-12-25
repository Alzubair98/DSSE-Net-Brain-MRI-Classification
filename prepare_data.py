"""Rebuild the archived input folders from the original Figshare v8 MATLAB files."""

import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import zlib

import cv2
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from notebook_tools import load_definitions


RAW_LABEL_TO_CLASS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def load_partitions(artifacts: Path):
    def read(name):
        return pd.read_csv(artifacts / f"{name}.csv", dtype={"patient_id": str})

    original = read("slice_manifest_before_manual_qc")
    retained = read("slice_manifest")
    excluded = read("manual_quality_exclusions")
    if (
        any(not frame["file_name"].is_unique for frame in (original, retained, excluded))
        or (len(original), len(retained), len(excluded)) != (3064, 2931, 133)
        or set(original["file_name"]) - set(excluded["file_name"]) != set(retained["file_name"])
        or retained["patient_id"].nunique() != 233
    ):
        raise ValueError("The supplied slice manifests do not reproduce the archived QC cohort.")
    outer_assignment = read("outer_fold_assignment")
    outer = read("outer_split_membership")
    inner = read("inner_split_membership")
    config = json.loads((artifacts / "split_config.json").read_text(encoding="utf-8"))
    # The archived split hash was computed with Windows CSV line endings.
    signature = outer_assignment.sort_values("patient_id").to_csv(index=False, lineterminator="\r\n")
    signature += inner.sort_values(["outer_fold", "inner_fold", "role", "patient_id"]).to_csv(
        index=False, lineterminator="\r\n"
    )
    if sha256(signature.encode("utf-8")).hexdigest() != config["assignment_sha256"]:
        raise ValueError("The archived fold assignments failed verification.")
    fold_map = outer_assignment.set_index("patient_id")["outer_test_fold"].to_dict()
    cohort = set(retained["patient_id"])
    if set(fold_map) != cohort:
        raise ValueError("The archived folds and retained patient IDs differ.")
    for fold in range(5):
        test = {patient for patient, held_out_fold in fold_map.items() if held_out_fold == fold}
        roles = outer.loc[outer["outer_fold"].eq(fold)].set_index("patient_id")["role"]
        expected_roles = {patient: ("outer_test" if patient in test else "development") for patient in cohort}
        if not roles.index.is_unique or roles.to_dict() != expected_roles:
            raise ValueError(f"Invalid outer partition {fold}.")
        for fold_inner in range(5):
            subset = inner.loc[inner["outer_fold"].eq(fold) & inner["inner_fold"].eq(fold_inner)]
            if (
                not subset["patient_id"].is_unique
                or set(subset["patient_id"]) != cohort - test
                or set(subset["role"]) != {"inner_train", "inner_tune"}
            ):
                raise ValueError(f"Invalid inner partition {fold}/{fold_inner}.")
    return original, retained, outer, inner


def write_png_if_missing(path: Path, pixels: np.ndarray) -> None:
    if path.exists():
        existing = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if not np.array_equal(existing, pixels):
            raise ValueError(f"Existing PNG differs from the reconstructed image: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded_ok, encoded = cv2.imencode(".png", pixels)
    if not encoded_ok:
        raise RuntimeError(f"Cannot encode {path}")
    with path.open("xb") as output:
        output.write(encoded.tobytes())


def reconstruct_crop(image: np.ndarray, bounds, encoded_delta: str | None) -> np.ndarray:
    if sha256(image.tobytes()).hexdigest() != bounds["source_sha256"]:
        raise ValueError("The normalized source pixels differ from the archived input.")
    crop = image[bounds["y1"]:bounds["y2"], bounds["x1"]:bounds["x2"]]
    if encoded_delta:
        delta = np.frombuffer(zlib.decompress(base64.b64decode(encoded_delta)), dtype=np.int8)
        corrected = crop.astype(np.int16) + delta.reshape(crop.shape)
        if corrected.min() < 0 or corrected.max() > 255:
            raise ValueError("Invalid archived crop delta.")
        crop = corrected.astype(np.uint8)
    if sha256(crop.tobytes()).hexdigest() != bounds["crop_sha256"]:
        raise ValueError("The crop pixels differ from the archived training input.")
    return crop


def materialize(patient_images: dict, groups, base: Path, roles: dict) -> int:
    written = 0
    for key, membership in groups:
        fold, *inner_and_role = key
        role = inner_and_role.pop()
        destination = base / f"outer_fold_{fold}"
        if inner_and_role:
            destination /= f"inner_folds/inner_fold_{inner_and_role[0]}"
        destination /= roles[role]
        images = [path for patient in membership["patient_id"] for path in patient_images[patient]]
        expected_paths = {destination / src.parent.name / src.name for src in images}
        if set(destination.glob("*/*.png")) - expected_paths:
            raise ValueError(f"The fold folder contains unexpected images: {destination}")
        for src in images:
            target = destination / src.parent.name / src.name
            if target.exists():
                if not target.samefile(src) and target.read_bytes() != src.read_bytes():
                    raise ValueError(f"Existing fold image differs: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, target)
            except OSError:
                if target.exists():
                    raise
                with src.open("rb") as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
            written += 1
    return written


def prepare(project: Path, raw_dir: Path, *, canonical_only: bool) -> None:
    artifacts = project / "nested_cv_artifacts"
    original, retained, outer, inner = load_partitions(artifacts)
    available = {path.name for path in raw_dir.glob("*.mat")}
    missing = set(original["file_name"]) - available
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} Figshare MAT files are missing in {raw_dir}. "
            f"Examples: {', '.join(sorted(missing)[:4])}"
        )
    retained_names = set(retained["file_name"])
    dimensions = pd.read_csv(artifacts / "cropping_manifest.csv").set_index("file_name", verify_integrity=True)
    bounds = pd.read_csv(artifacts / "retained_crop_bounds.csv").set_index("file_name", verify_integrity=True)
    deltas = json.loads((artifacts / "retained_crop_deltas.json").read_text(encoding="ascii"))
    if set(bounds.index) != retained_names or len(deltas) != 20 or not set(deltas).issubset(retained_names):
        raise ValueError("The archived crop provenance does not cover the expected retained slices.")
    funcs = load_definitions(project, (
        "decode_matlab_char_array", "normalize_to_uint8"
    ), {"np": np})
    full_root = project / "nested_cv_images/all_images"
    cropped_root = project / "nested_cv_cropped"
    canonical_root = cropped_root / "all_images"
    expected_crops = {canonical_root / row.class_name / Path(row.file_name).with_suffix(".png").name
                      for row in retained.itertuples(index=False)}
    if set(canonical_root.glob("*/*.png")) - expected_crops:
        raise ValueError(f"The cropped dataset contains images outside the archived QC cohort: {canonical_root}")
    patient_images = defaultdict(list)
    for row in tqdm(original.itertuples(index=False), total=len(original), desc="Figshare slices"):
        name = Path(row.file_name).with_suffix(".png").name
        with h5py.File(raw_dir / row.file_name, "r") as mat:
            data = mat["cjdata"]
            patient_id = funcs["decode_matlab_char_array"](data["PID"][()])
            label = int(np.asarray(data["label"][()]).squeeze())
            if patient_id != row.patient_id or RAW_LABEL_TO_CLASS.get(label) != row.class_name:
                raise ValueError(f"MATLAB metadata differs from the archived manifest: {row.file_name}")
            image = funcs["normalize_to_uint8"](data["image"][()])
        write_png_if_missing(full_root / row.class_name / name, image)
        if row.file_name not in retained_names:
            continue
        try:
            crop = reconstruct_crop(image, bounds.loc[row.file_name], deltas.get(row.file_name))
        except ValueError as error:
            raise ValueError(f"Cannot reconstruct {row.file_name}: {error}") from error
        expected = dimensions.loc[row.file_name]
        if crop.shape != (expected["cropped_height"], expected["cropped_width"]):
            raise ValueError(f"Reconstructed crop dimensions differ: {row.file_name}")
        path = canonical_root / row.class_name / name
        write_png_if_missing(path, crop)
        patient_images[row.patient_id].append(path)
    if not canonical_only:
        # The epoch-selection runner checks this marker before reading fold views.
        split = json.loads((artifacts / "split_config.json").read_text(encoding="utf-8"))
        crop = json.loads((artifacts / "cropping_config.json").read_text(encoding="utf-8"))
        marker = cropped_root / "split_and_crop_sha256.txt"
        signature = f"{split['assignment_sha256']}:{crop['config_sha256']}"
        if marker.exists() and marker.read_text(encoding="utf-8").strip() != signature:
            raise ValueError("The existing folds belong to a different split or crop configuration.")
        count = materialize(patient_images, outer.groupby(["outer_fold", "role"]), cropped_root,
                            {"development": "train", "outer_test": "test"})
        count += materialize(
            patient_images, inner.groupby(["outer_fold", "inner_fold", "role"]), cropped_root,
            {"inner_train": "train", "inner_tune": "validation"},
        )
        if not marker.exists():
            with marker.open("x", encoding="utf-8") as stream:
                stream.write(signature + "\n")
        print(f"Created {count:,} missing entries in the archived fold views.")
    print("Prepared 3,064 full-frame images and 2,931 retained crops for 233 patients.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--raw-dir", type=Path, help="Folder containing the 3,064 numbered .mat files.")
    parser.add_argument("--canonical-only", action="store_true", help="Skip materialized train/test fold folders.")
    args = parser.parse_args()
    prepare(args.project.resolve(), (args.raw_dir or args.project / "brainDataset").resolve(),
            canonical_only=args.canonical_only)


if __name__ == "__main__":
    main()
