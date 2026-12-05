"""Profile the frozen residual DSSE-Net and the three lightweight baselines."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
import torchvision

from notebook_tools import load_definitions
from residual_checkpoint import CLASSES, INPUT_SHAPE, EVALUATION_TRANSFORM, RESULTS, load_refit, residual_model


REFERENCE = "DSSE_Net"
BASELINES = ("shufflenet_v2_x0_5", "mobilenet_v3_small", "ghostnet_050")
WARMUP = 100
REPEATS = 500


def run_paths(project):
    lightweight = project / "nested_cv_baseline_results/split_554d062a5bd7_lightweight_from_scratch"
    return {REFERENCE: project / RESULTS, **{name: lightweight / name for name in BASELINES}}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_baseline_builder(project, configs):
    specs = {name: configs[name]["model_spec"] for name in BASELINES}
    return load_definitions(project, ("build_baseline_model",), {
        "nn": torch.nn, "torchvision": torchvision, "CLASS_NAMES": CLASSES,
        "BASELINE_MODEL_SPECS": specs, "LIGHTWEIGHT_BASELINE_MODEL_SPECS": specs,
    })["build_baseline_model"]


def load_oof(root):
    with (root / "oof_evaluation" / "oof_slice_level_predictions.csv").open(newline="", encoding="utf-8") as source:
        return {(int(row["outer_fold"]), row["file_name"]): row for row in csv.DictReader(source)}


@torch.inference_mode()
def measure(model, batch, prediction_row):
    expected = np.array([float(prediction_row[f"probability_{name}"]) for name in CLASSES])
    # Archived predictions used cuDNN's TF32 setting. Disable it for timing.
    torch.backends.cudnn.allow_tf32 = True
    try:
        probabilities = model(batch).softmax(dim=1).flatten().cpu().numpy()
    finally:
        torch.backends.cudnn.allow_tf32 = False
    # Batch 1 can use different kernels and rounding from archived batches.
    # This is a checkpoint identity check, not an equivalence test.
    np.testing.assert_allclose(probabilities, expected, rtol=0, atol=0.01)
    if probabilities.argmax() != int(prediction_row["predicted_label"]):
        raise ValueError("Checkpoint prediction differs from the archived OOF class.")
    max_oof_difference = float(np.abs(probabilities - expected).max())

    for _ in range(WARMUP):
        model(batch)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    torch.cuda.reset_peak_memory_stats()

    latency_ms = []
    for _ in range(REPEATS):
        start.record()
        model(batch)
        end.record()
        end.synchronize()
        latency_ms.append(start.elapsed_time(end))

    return latency_ms, torch.cuda.max_memory_allocated(), max_oof_difference


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("generated/benchmark"))
    args = parser.parse_args()
    project = args.project.resolve()
    run_roots = run_paths(project)
    output = args.output_dir.resolve()
    if output == project / "benchmark_records" or (output / "summary.json").exists():
        raise FileExistsError(f"Choose a new benchmark output directory: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    configs = {name: read_json(path / "experiment_config.json") for name, path in run_roots.items()}
    baseline_builder = load_baseline_builder(project, configs)
    oof = {name: load_oof(path) for name, path in run_roots.items()}
    if any(predictions.keys() != oof[REFERENCE].keys() for predictions in oof.values()):
        raise ValueError("The archived comparisons use different held-out slice assignments.")

    fold_rows = []
    sample_rows = []
    model_names = tuple(run_roots)
    for fold in range(5):
        # Use the same held-out slice for all models within each outer fold.
        sample_key = min(key for key in oof[REFERENCE] if key[0] == fold)
        sample_name = Path(sample_key[1]).with_suffix(".png").name
        sample_class = oof[REFERENCE][sample_key]["true_class"]
        sample_path = project / "nested_cv_cropped/all_images" / sample_class / sample_name
        with Image.open(sample_path) as image:
            batch = EVALUATION_TRANSFORM(image).unsqueeze(0).cuda()
        order_shift = fold % len(model_names)
        order = model_names[order_shift:] + model_names[:order_shift]
        for name in order:
            if name == REFERENCE:
                model = residual_model(project)
            else:
                model = baseline_builder(name, pretrained_override=False, input_channels=1)
            model = load_refit(model, run_roots[name], name, fold, run_roots[REFERENCE]).cuda()
            samples, peak_bytes, oof_error = measure(model, batch, oof[name][sample_key])
            row = dict(
                model=name,
                outer_fold=fold + 1,
                slice_file=sample_name,
                median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)),
                peak_bytes=peak_bytes,
                max_oof_probability_difference=oof_error,
            )
            fold_rows.append(row)
            print(row, flush=True)
            sample_rows.extend(
                dict(model=name, outer_fold=fold + 1, repeat=repeat, latency_ms=latency)
                for repeat, latency in enumerate(samples, start=1)
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        del batch

    summary = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "torchvision": str(torchvision.__version__),
        "timm": timm.__version__,
        "precision": "FP32, no AMP or TF32",
        "input_shape": [1, *INPUT_SHAPE],
        "warmup_per_refit": WARMUP,
        "repeats_per_refit": REPEATS,
        "outer_refits_per_model": 5,
        "measurement": "Single CUDA-event timed forward per repeat. Peak PyTorch allocated tensor memory.",
        "models": {},
    }
    for name in model_names:
        pooled = [row["latency_ms"] for row in sample_rows if row["model"] == name]
        peak_bytes = max(row["peak_bytes"] for row in fold_rows if row["model"] == name)
        summary["models"][name] = dict(
            median_ms=float(np.median(pooled)),
            p95_ms=float(np.percentile(pooled, 95)),
            peak_mib=peak_bytes / (1024 ** 2),
        )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_fold.csv", fold_rows)
    write_csv(output / "latency_samples.csv", sample_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
