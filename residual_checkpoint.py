"""Load the original fold-matched DSSE-Net refits for research tools."""

import json
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

from notebook_tools import load_definitions


CLASSES = ("meningioma", "glioma", "pituitary")
INPUT_SHAPE = (1, 224, 224)
RESULTS = Path("nested_cv_results/split_554d062a5bd7")
EVALUATION_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize(INPUT_SHAPE[1:], interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
])


def residual_model(project: Path) -> nn.Module:
    definitions = load_definitions(project, ("SEBlock", "DSSE_Block", "DSSE_Net"), {"nn": nn})
    return definitions["DSSE_Net"](num_classes=len(CLASSES))


def load_refit(model: nn.Module, run: Path, architecture: str, fold: int, reference: Path) -> nn.Module:
    if fold not in range(5):
        raise ValueError("Outer-fold index must be between 0 and 4.")
    path = run / "models" / f"outer_fold_{fold}" / "final_refit/final_model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing final refit: {path}. See the checkpoint setup in README.md.")
    config = json.loads((reference / "experiment_config.json").read_text(encoding="utf-8"))
    expected = {
        "architecture": architecture,
        "checkpoint_type": "final_outer_development_refit",
        "outer_fold": fold,
        "input_shape": list(INPUT_SHAPE),
        "class_to_index": dict(zip(CLASSES, range(len(CLASSES)))),
        "split_assignment_sha256": config["split_assignment_sha256"],
        "crop_config_sha256": config["crop_config_sha256"],
    }
    if architecture != "DSSE_Net":
        baseline = json.loads((run / "experiment_config.json").read_text(encoding="utf-8"))
        expected.update(baseline_run_sha256=baseline["baseline_run_sha256"],
                        model_spec=baseline["model_spec"])
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Checkpoint field {key!r} differs from the archived settings: {path}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()
