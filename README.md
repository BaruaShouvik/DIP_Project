# Imbalance-Aware Thermal Imaging for Defect Detection in 3D-Printed Polymer Composites

Course project for **GACS-7205 Digital Image Processing**, University of Winnipeg (Fall 2026).

This repository classifies thermal (infrared) video frames of 3D printing into five classes —
**normal printing, over-extrusion, under-extrusion, layer shifting and warping** — and asks how
well such classifiers really work when defects are rare and the test is fair. It combines classical
digital image processing (overlay inpainting, median filtering, CLAHE, texture features) with
convolutional neural networks (a small CNN and a fine-tuned ResNet-18).

The full write-up is in [`report/DIP_FinalReport02.pdf`](report/DIP_FinalReport02.pdf).

---

## 1. Research objective

A published benchmark reports about **97% accuracy** on this dataset, but it was measured on a
class-balanced, heavily augmented set. Real defects are rare: in the original data, normal frames
outnumber warping frames about **135 : 1**.

**Hypothesis (from the project proposal):** under leak-free splits that keep the natural class
imbalance, imbalance-aware losses (class-weighted cross-entropy or focal loss) raise macro-F1 and
the recall of the rarest defects over plain cross-entropy, at a cost of at most about two
percentage points of accuracy.

Aims:

1. **Data and preprocessing:** audit the dataset, remove the camera's on-screen overlays, and build a
   leak-free cross-validation (consecutive video frames are near-copies, so they must not be split
   between training and test).
2. **Models and losses:** a classical baseline (27 hand-crafted features + Random Forest / SVM) and
   two CNNs, each trained with cross-entropy (CE), weighted CE (WCE) and focal loss, over 3 seeds.
3. **Evaluation:** macro-F1, per-class recall, 95% block-bootstrap confidence intervals, a balanced
   re-test, an overlay ablation, Grad-CAM, and a random-split reproduction.

---

## 2. Repository structure

```
DIP_Project/
├── README.md                 this file
├── environment.yml           conda environment (pinned package versions)
├── .gitignore                excludes the dataset, system files and local notes
├── notebooks/                the whole workflow, run in numerical order (00 → 08)
│   ├── 00_setup_check.ipynb
│   ├── 01_explore.ipynb
│   ├── 02_preprocess.ipynb
│   ├── 03_features.ipynb
│   ├── 04_classify.ipynb
│   ├── 05_cnn.ipynb
│   ├── 06_train_cnn.ipynb
│   ├── 07_evaluate.ipynb
│   └── 08_improve.ipynb
├── data/                     NOT in the repository (see Section 4); created by you
│   ├── raw/thermal_dataset/      the downloaded images, one folder per class
│   └── processed/                written by notebook 02
├── results/                  tables (.csv) and arrays (.npz) written by the notebooks
│   └── cnn_runs/             test-set predictions of every CNN run (one .npz per fold)
├── figures/                  figures written by the notebooks (fig01 … fig13)
└── report/                   final report (PDF) and its LaTeX source (zip)
```

---

## 3. Requirements and installation

**Tested on:** macOS 26 with an Apple M4 (PyTorch on the Apple GPU, `mps`), Python 3.11.18,
conda (Miniforge), VS Code with the Jupyter extension.
Any OS with conda should work. Without a GPU, notebooks 01–05, 07 and 08 run fine, but the CNN
training in notebook 06 becomes very slow (see Section 5).

Main packages: numpy, pandas, scipy, matplotlib, seaborn, OpenCV, scikit-image, scikit-learn,
PyTorch, torchvision (exact versions in `environment.yml`).

**Important:** every notebook finds the project with `PROJECT = Path.home() / "DIP_Project"`.
Clone the repository **into your home folder, with the name `DIP_Project`**, or change that one
line at the top of each notebook.

```bash
# 1. Clone into your home folder
cd ~
git clone https://github.com/BaruaShouvik/DIP_Project.git DIP_Project
cd DIP_Project

# 2. Create and activate the environment (a few minutes)
conda env create -f environment.yml
conda activate dip

# 3. Register the environment as a Jupyter kernel
python -m ipykernel install --user --name dip --display-name "dip (Python 3.11)"
```

Open the folder in VS Code (or run `jupyter lab`), open a notebook and choose the **dip** kernel.

---

## 4. Data

| | |
|---|---|
| **Source** | Shah *et al.*, *Thermal imaging dataset for ML-based defect detection in 3D printed polymer composites*, Mendeley Data, version 2, 2025 |
| **Link** | <https://doi.org/10.17632/9f26y33jsx.2> |
| **Size** | about 300 MB (zip), 5,781 PNG images |
| **Licence** | see the dataset page; the images are **not** redistributed here |

**Format.** 200 × 200 px colour-mapped PNG frames from a Fluke RSE600 infrared camera (60 Hz).
Colour encodes *relative* temperature (purple = cool, yellow = hot), not calibrated degrees. Labels
are given only by the folder name. File names follow `frame_<recording>_<frame number>.png`,
which reveals three video recordings (`DS_10hBN_1`, `Test 20_11_28_23`, `bad_printing`).

**Setup.**

1. Download the zip from the link above and unzip it.
2. Copy the five class folders into `data/raw/thermal_dataset/`, so that you have:

```
data/raw/thermal_dataset/
├── Normal Print/
├── Over Extrusion/
├── Under Extrusion/
├── Layer Shifting/
└── Warping/
```

3. Notebook 01 checks that all 5,781 images are found. Two byte-identical frames with conflicting
   labels (frames 2012 and 2013 of `bad_printing`) are excluded automatically, leaving **5,779**.

| Class | Frames |
|---|---:|
| Normal Print | 5,118 |
| Over Extrusion | 371 |
| Under Extrusion | 153 |
| Layer Shifting | 99 |
| Warping | 38 |

---

## 5. How to run

Run the notebooks **in order**, each from top to bottom (*Run All*). Each notebook reads the
outputs of the earlier ones.

| # | Notebook | What it does | Main outputs | Time* |
|---|---|---|---|---|
| 00 | `00_setup_check` | Checks packages and the compute device | — | < 1 min |
| 01 | `01_explore` | Indexes all images, finds duplicates, counts frames per recording and class | `results/file_index.csv`, `results/table_recording_by_class.csv`, `fig01` | 1 min |
| 02 | `02_preprocess` | Overlay masks, Telea inpainting + 5×5 median filter, greyscale check, CLAHE | `data/processed/images_preprocessed.npz`, `data/processed/processed_index.csv`, `results/overlay_*.npz`, `fig02`–`fig06` | 2–5 min |
| 03 | `03_features` | 27 hand-crafted features (heat, GLCM, LBP, edges) and their effect sizes | `results/features.csv`, `results/feature_effect_sizes.csv`, `fig07`–`fig08` | 2–5 min |
| 04 | `04_classify` | Leak-free blocks; Random Forest and SVM; leakage and recording-confound tests | `results/features_with_groups.csv`, `results/classification_*.csv`, `fig09`–`fig10` | 2–5 min |
| 05 | `05_cnn` | Frozen ImageNet ResNet-18 features + Random Forest / SVM | `results/cnn_features.npz`, `results/classical_vs_cnn.csv`, `fig11` | 5 min |
| 06 | `06_train_cnn` | Trains SmallCNN and ResNet-18 with CE, WCE and focal loss (3 seeds × 5 folds); random-split reproduction; overlay ablation; Grad-CAM; temporal input and seed ensemble | `results/cnn_folds.csv`, `results/cnn_runs/*.npz`, `results/cnn_results_seed0.csv`, `results/reproduction_random_vs_leakfree.csv`, `results/overlay_ablation.csv`, `results/extension_temporal_ensemble.csv`, `results/extension_temporal_3seeds.csv`, `fig13` | **many hours** (about 15 min if all runs are already saved) |
| 07 | `07_evaluate` | Pools the predictions of the five folds, bootstrap CIs and paired differences against CE, balanced re-test, 3-seed summary | `results/cnn_confidence_intervals.csv`, `results/cnn_differences_vs_ce.csv`, `results/cnn_balanced_retest.csv`, `results/cnn_results_3seeds.csv`, `fig12` | 2–5 min |
| 08 | `08_improve` | Exploratory extensions on the saved predictions: five-frame smoothing and cross-fitted threshold tuning; prints the values of the report's Table IV | `results/extension_smoothing_tuning.csv` | 2–5 min |

\*Approximate times on an Apple M4.

**About notebook 06 (CNN training).**

- One ResNet-18 epoch takes about 30 s on the Apple M4 GPU; one fold of 5 takes about 5–10 min.
  All runs together take many hours, so run it overnight with the computer kept awake
  (on macOS: `caffeinate -dimsu` in a separate Terminal window).
- Every finished fold is saved at once to `results/cnn_runs/<model>__<loss>__s<seed>__f<fold>.npz`,
  and finished folds are **skipped** when the notebook is run again, so an interrupted run can be
  resumed. Because all 130 runs are included in this repository, *Run All* skips the training runs;
  it still needs the preprocessed images from notebook 02, and it still does a one-epoch timing test
  and retrains one ResNet-18 on fold 0 for the Grad-CAM figure (about 15 min in total).
- **Quick check without the dataset:** notebooks 07 and 08 read only `results/` (the saved
  predictions and `cnn_folds.csv`), so they reproduce the reported tables without downloading the
  images or training anything.
- To retrain everything from scratch, delete (or rename) the folder `results/cnn_runs/` first.
- Without a GPU, training on a CPU is possible but very slow.

---

## 6. Important parameters

| Step | Parameter | Value | Where |
|---|---|---|---|
| Overlay removal | mask threshold / dilation | overlay colour in > 20% of frames, dilated by 2 px | 02 |
| | inpainting | OpenCV Telea | 02 |
| | thin overlays | 5 × 5 median filter (3 × 3 left lines, 7 × 7 blurred the print) | 02 |
| Contrast | CLAHE | clip limit 2.0, 8 × 8 tiles (used for texture features only) | 02 |
| Leak-free split | blocks | new segment when the class changes or the frame number jumps by > 5; blocks of ≤ 20 frames → 610 blocks | 04, 06 |
| | cross-validation | `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, grouped by block | 04, 06 |
| Classical models | Random Forest / SVM | 300 trees / RBF kernel; `class_weight="balanced"` | 04 |
| CNNs | SmallCNN | 4 conv blocks (32–256 ch.), 0.39 M parameters, 128 × 128 input, lr 1e-3 | 06 |
| | ResNet-18 | ImageNet weights, fully fine-tuned, 224 × 224 input, lr 1e-4 | 06 |
| | training | Adam, batch 64, ≤ 20 epochs, early stopping (patience 4) on validation macro-F1 | 06 |
| | augmentation | random shift ± 8 px, brightness × 0.9–1.1 (training images only) | 06 |
| | losses | CE; WCE with w_c = N / (C · n_c); focal loss with γ = 2 (chosen from {1, 2} on validation) | 06 |
| | seeds | 0, 1, 2 | 06 |
| Evaluation | confidence intervals | block bootstrap, 1,000 resamples | 07 |

---

## 7. Expected results

Main metric: **macro-F1** (every class counts equally). For reference, a model that always predicts
"normal" reaches 88.6% accuracy but a macro-F1 of only 0.19.

**CNNs, leak-free split, mean over 3 seeds** (`results/cnn_results_3seeds.csv`):

| Model | Loss | Macro-F1 | Balanced acc. | Accuracy | Warping recall |
|---|---|---:|---:|---:|---:|
| SmallCNN | CE | 0.315 | 0.331 | 0.848 | 0.00 |
| SmallCNN | WCE | 0.285 | 0.534 | 0.517 | 0.61 |
| SmallCNN | Focal | 0.274 | 0.513 | 0.475 | 0.68 |
| ResNet-18 | CE | 0.477 | 0.485 | 0.879 | 0.15 |
| ResNet-18 | WCE | 0.466 | 0.669 | 0.799 | 0.63 |
| ResNet-18 | Focal | 0.445 | 0.633 | 0.783 | 0.59 |

**Same ResNet-18 (CE, seed 0), only the split changed** (`results/reproduction_random_vs_leakfree.csv`):

| | Leak-free block split | Random frame split |
|---|---:|---:|
| Accuracy | 0.889 | 0.941 |
| Macro-F1 | 0.483 | 0.743 |

**Main findings**

- A random frame split inflates scores (classical Random Forest macro-F1 0.36 → 0.62; ResNet-18
  0.48 → 0.74), and the hand-crafted features identify the *recording* with 99.9% accuracy.
- Imbalance-aware losses raise warping recall about 4× (0.15 → 0.63) but do not improve macro-F1 and
  cost about 8 points of accuracy, so the hypothesis is only partly supported.
- ImageNet pre-training matters more than the choice of loss.

Example figures (all in `figures/`):

| Preprocessing | ResNet-18, CE vs. WCE |
|---|---|
| ![Preprocessing pipeline](figures/fig06_preprocessing_pipeline.png) | ![Confusion matrices](figures/fig12_resnet_confusion_ce_vs_wce.png) |

Because of GPU non-determinism, retrained CNNs can differ slightly (in the second or third decimal)
from the numbers above.

---

## 8. Limitations and special considerations

- The frames are colour-mapped images, so only **relative** temperature is available.
- Each class is concentrated in particular recordings (camera set-ups). All three recordings appear
  in both training and test sets, so no result measures generalisation to a new printer set-up.
- Defect episodes are very short (1–3 frames), so labels at episode boundaries are uncertain, and
  the rarest class (warping, 38 frames) has wide confidence intervals.
- The random-split reproduction, the overlay ablation and Grad-CAM were each run once (one seed or
  one fold).
- The paths assume the repository is at `~/DIP_Project` (Section 3).

---

## 9. Author and acknowledgements

**Shouvik Barua** — Applied Computer Science, University of Winnipeg — barua-s@webmail.uwinnipeg.ca

- Dataset: S. Shah, S. M. Reza, S. F. Ferdous, M. A. R. B. A. Salam and A. Ashraf,
  Mendeley Data, V2, 2025, doi:10.17632/9f26y33jsx.2.
- Benchmark: S. Shah *et al.*, "Comparative analysis of deep learning models for defect detection in
  additive manufacturing using thermal imaging," *Results in Engineering*, vol. 28, 2025.
- Methods: Telea inpainting, CLAHE, GLCM and LBP texture features, ResNet-18, focal loss and
  Grad-CAM; full references are in the report.
