"""Render Grad-CAM for a retained Figshare slice using its held-out residual refit."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch

from residual_checkpoint import CLASSES, EVALUATION_TRANSFORM, RESULTS, load_refit, residual_model


def render(project: Path, slice_number: int, output: Path) -> None:
    run = project / RESULTS
    archived = run / "oof_evaluation"
    slices = pd.read_csv(archived / "oof_slice_level_predictions.csv", dtype={"patient_id": str})
    rows = slices[slices["file_name"].eq(f"{slice_number}.mat")]
    if len(rows) != 1:
        raise ValueError(f"{slice_number}.mat is not unique in the retained held-out predictions.")
    row = rows.iloc[0]
    fold = int(row["outer_fold"])
    patients = pd.read_csv(archived / "oof_patient_level_predictions.csv", dtype={"patient_id": str})
    patient = patients.set_index("patient_id", verify_integrity=True).loc[row["patient_id"]]
    partition = pd.read_csv(project / "nested_cv_artifacts/outer_split_membership.csv",
                            dtype={"patient_id": str})
    role = partition.loc[partition["patient_id"].eq(row["patient_id"]) & partition["outer_fold"].eq(fold)]
    if len(role) != 1 or role.iloc[0]["role"] != "outer_test" or int(patient["outer_fold"]) != fold:
        raise ValueError("The patient is not in the archived test partition for this refit.")
    label = row["true_class"]
    if patient["true_class"] != label:
        raise ValueError("The reference labels for the patient and slice differ.")
    crop = project / "nested_cv_cropped/all_images" / label / f"{slice_number}.png"
    with Image.open(crop) as image:
        grayscale = image.convert("L")
        pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
        batch = EVALUATION_TRANSFORM(grayscale).unsqueeze(0)

    model = load_refit(residual_model(project), run, "DSSE_Net", fold, run)
    model.requires_grad_(False)
    with torch.inference_mode():
        probabilities = model(batch).softmax(dim=1).numpy()[0]
    archived_probs = row[[f"probability_{category}" for category in CLASSES]].to_numpy(dtype=float)
    print(f"Outer fold index: {fold}. Maximum slice probability difference versus the archive: "
          f"{float(np.abs(probabilities - archived_probs).max()):.6g}.")

    predicted = patient["predicted_class"]
    targets = [(f"Pooled prediction: {predicted}", predicted)]
    if predicted != label:
        targets.append((f"Reference class: {label}", label))
    figure, axes = plt.subplots(1, 1 + len(targets), figsize=(3.4 * (1 + len(targets)), 3.4))
    axes[0].imshow(np.rot90(pixels, k=-1), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Cropped MRI")

    layer = model.get_submodule("stage3.3.dwconv.0")
    with GradCAM(model=model, target_layers=[layer]) as method:
        for axis, (title, target) in zip(axes[1:], targets):
            cam = method(
                input_tensor=batch.detach().clone().requires_grad_(True),
                targets=[ClassifierOutputTarget(CLASSES.index(target))],
            )[0]
            cam = cv2.resize(cam, grayscale.size, interpolation=cv2.INTER_LINEAR)
            colors = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_TURBO)[..., ::-1] / 255.0
            opacity = 0.66 * cam[..., None]
            overlay = pixels[..., None] * (1 - opacity) + colors * opacity
            axis.imshow(np.rot90(overlay, k=-1))
            axis.set_title(title)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", dest="slice_number", required=True, type=int)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.project, args.slice_number, args.output)


if __name__ == "__main__":
    main()
