# 🧠 DSSE-Net with residual connections

**Zenodo:** [v1.1.0 checkpoints for DSSE-Net with residual connections · DOI 10.5281/zenodo.24875748](https://doi.org/10.5281/zenodo.24875748)

DSSE-Net is a compact PyTorch classifier for meningioma, glioma, and pituitary tumors on contrast-enhanced T1-weighted MRI slices. This repository evaluates the architecture with residual connections under stratified, patient-disjoint 5×5 nested cross-validation.

## Model and evaluation

The network takes one grayscale 224 × 224 slice. It has three stages with widths 32, 96, and 192 and depths 2, 3, and 4. Each block mixes channels with pointwise convolution, filters spatially with depthwise convolution, and applies squeeze-and-excitation and spatial dropout before adding an identity shortcut. Strided projections connect the stages. The classifier returns logits. DSSE-Net has 287,881 parameters and 0.299 GMACs as estimated by THOP.

The model output order is 0 = meningioma, 1 = glioma, and 2 = pituitary tumor. The original Figshare labels for these classes are 1, 2, and 3, respectively.

The original Figshare v8 collection contains 3,064 slices from 233 patients. The archived quality-control exclusions leave 2,931 slices from those same 233 patients. Every outer fold holds out patients. Within each development set, five inner folds choose the training duration from the earliest epoch with the highest validation macro F1 in each fold. The median of those five epochs sets the duration of a fresh refit. The test fold evaluates that refit. We average slice softmax probabilities within each held-out patient, then select the class with the highest mean probability.

| Patient-level result | Value |
|---|---:|
| Pooled out-of-fold accuracy | **90.99% (212/233)** |
| 95% bootstrap interval for accuracy | 87.12–94.42% |
| Balanced accuracy | 91.56% |
| Macro F1 | 0.9073 |
| Macro one-vs-rest ROC-AUC | 0.9904 |

The bootstrap resamples patients conditional on the saved predictions. Slice-level accuracy is 91.71% (2,688/2,931). Patient-level recall is 84.15% for meningioma, 92.13% for glioma, and 98.39% for pituitary tumors. These results estimate performance within the Figshare cohort. DSSE-Net is for research use. [Saved metrics, per-class results, and predictions](nested_cv_results/split_554d062a5bd7/oof_evaluation) · [Fold counts and bootstrap intervals](nested_cv_results/split_554d062a5bd7/tables)

## 📊 Model comparisons

The eight from-scratch baselines use the same patient folds, cropped grayscale inputs, and refit rule. The five ImageNet-1K comparisons use three-channel normalized inputs and full fine-tuning at learning rate `1e-4`.

| Baseline | From-scratch accuracy | ImageNet fine-tuned accuracy |
|---|---:|---:|
| ShuffleNetV2 0.5× | 92.27% | — |
| EfficientNet-B0 | 89.27% | 95.28% |
| RegNet-Y-400MF | 87.55% | 94.42% |
| MobileNetV3-Large | 85.84% | 94.42% |
| MobileNetV3-Small | 85.84% | — |
| GhostNet 0.5× | 84.98% | — |
| ResNet-50 | 77.25% | 95.71% |
| DenseNet-121 | 76.82% | 95.28% |

The exact paired McNemar comparisons against DSSE-Net use one Holm family for all eight from-scratch baselines and a separate family for the five ImageNet baselines. ShuffleNetV2 0.5× had the highest from-scratch accuracy and a Holm-adjusted `p = 1.0000` against DSSE-Net. [From-scratch results](nested_cv_baseline_results/split_554d062a5bd7_from_scratch) · [Lightweight results](nested_cv_baseline_results/split_554d062a5bd7_lightweight_from_scratch) · [ImageNet results](nested_cv_baseline_results/split_baseline)

| Ablation or preprocessing comparison | Patient accuracy |
|---|---:|
| DSSE-Net with residual connections | **90.99%** |
| Remove residual shortcuts | 93.13% |
| Remove vertical flips | 91.85% |
| Remove SE attention | 90.56% |
| Use standard 3 × 3 convolution | 86.70% |
| Remove dropout | 84.98% |
| Remove all random augmentation | 90.56% |
| Remove cropping and all random augmentation | 90.13% |

The first five component contrasts form their own Holm family. The two later preprocessing runs are reported separately. The comparison that isolates cropping uses both runs with augmentation disabled. The ablations are exploratory. [Archived ablation runs](nested_cv_ablation_results/split_ablation)

## ⏱️ Desktop GPU benchmark

| Model | Median latency | p95 latency | Peak allocated GPU memory |
|---|---:|---:|---:|
| DSSE-Net with residual connections | **2.07 ms** | **2.59 ms** | 17.13 MiB |
| ShuffleNetV2 0.5× | 2.61 ms | 3.19 ms | 12.05 MiB |
| MobileNetV3-Small | 2.43 ms | 3.01 ms | 16.14 MiB |
| GhostNet 0.5× | 4.63 ms | 5.23 ms | 16.58 MiB |

Measurements used an RTX 5080, batch size one, FP32 with TF32 disabled during timing, and GPU-resident input. Each of five refits per model ran 100 warm-up forwards and 500 CUDA-event timings. Reported peaks are PyTorch allocated tensor memory. DSSE-Net had the lowest measured latency and the highest peak allocation among these four architectures on this setup. [Benchmark records](benchmark_records)

## 🚀 Setup and use

Install PyTorch and TorchVision for your CPU or CUDA environment. The recorded environment used Python 3.10.18, PyTorch 2.7.1+cu128, and TorchVision 0.22.1+cu128.

~~~sh
conda create -n dl python=3.10
conda activate dl
python -m pip install -r requirements.txt
python summarize_results.py
jupyter lab DSSE_Net_Nested_CV.ipynb
~~~

- **Inspect results.** Run **Imports** and **Saved results** in the notebook. These cells read archived metrics and predictions and require no MRI data or checkpoints. Run `python summarize_results.py --output-dir generated/results` for comparison CSVs. Run `python export_ablation_learning_curves.py` to regenerate plots from archived inner-fold histories.
- **Rebuild inputs.** Download Jun Cheng’s Figshare v8 dataset and place the 3,064 numbered `.mat` files directly in `brainDataset/`. Run `python prepare_data.py`. It applies the archived exclusions and restores the original patient assignments, inputs, and cropped fold folders. Add `--canonical-only` when you need the image caches without fold folders. The reconstruction uses recorded bounding boxes and lossless pixel deltas for 20 slices. It verifies every retained crop with a grayscale pixel hash. This procedure reproduces the archived Figshare inputs for this evaluation. The notebook also contains the generic contour-crop implementation. [Figshare v8 dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427/8) · [QC and fold manifests](nested_cv_artifacts)
- **Retrain.** In a separate working copy, run **Imports**, **Load the archived data and splits for a new experiment**, and Sections 10–17 in order. Enable `RUN_WITH_RESIDUAL_CONTROL` in Section 17 to start 25 inner fits and five refits. All training gates start disabled. Defaults are Adam, learning rate `0.001`, weight decay `0.0001`, batch size 32, and 50 inner epochs. Rotations within ±20° and independent horizontal and vertical flips with probability 0.5 apply only during training. Sections 18–22 cover ablations and baseline training.
- **Generate Grad-CAM.** Prepare the crops with `python prepare_data.py --canonical-only`, then extract the matching final-refit archive at the repository root. Run `python gradcam_oof.py --slice 49 --output generated/gradcam/49.png`. The script finds the slice’s held-out refit and uses the last depthwise convolution for the pooled patient prediction and, when different, the reference class. The display rotation applies to both MRI and overlays. Grad-CAM visualizes model activations.
- **Rerun the benchmark.** With CUDA, the prepared crops, and the four models’ five matching outer-fold refits at their original run paths, run `python benchmark_inference.py --output-dir generated/benchmark`. Baseline refits can be produced using the from-scratch notebook sections. New machine measurements are written separately from the archived records.

## 📦 Checkpoints and citation

[Zenodo v1.1.0](https://doi.org/10.5281/zenodo.24875748) hosts `DSSE-Net_with_residual_connections_outer_fold_checkpoints_v1.1.0.zip`, which contains the five original residual-model final refits. Extract it from the repository root. Checkpoint paths end in `models/outer_fold_<n>/final_refit/final_model.pt` under `nested_cv_results/split_554d062a5bd7/`. The earlier Zenodo v1.0 archive contains the **residual-free** checkpoints. [Earlier v1.0 checkpoint archive](https://doi.org/10.5281/zenodo.22713083)

Use [CITATION.cff](CITATION.cff) for the software citation. The source code is licensed under the [MIT License](LICENSE). The original MRI data are from Jun Cheng, *brain tumor dataset*, Figshare v8, DOI `10.6084/m9.figshare.1512427.v8`. Figshare-derived crop deltas and visualizations are adaptations of that data and carry the source’s [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). [Dataset record](https://doi.org/10.6084/m9.figshare.1512427.v8)
