> **End of every session:** in Terminal run
> `cd ~/DIP_Project` → `git add .` → `git commit -m "what I did"` → `git push`

# Project log

## Oct 27, 2026: Setup and dataset
- Set up Mac: conda environment "dip" (Python 3.11.18), OpenCV 5.0.0, scikit-image 0.26.0, scikit-learn 1.9.1, VS Code with Jupyter.
- Copied dataset to data/raw/thermal_dataset (original zip kept in Downloads).
- 5,781 PNG images in 5 classes:
  - Normal Print: 5,119
  - Over Extrusion: 372
  - Under Extrusion: 153
  - Layer Shifting: 99
  - Warping: 38
- Severe class imbalance (Normal is about 135x larger than Warping). Use macro-F1, per-class recall, and the confusion matrix, not plain accuracy.
- Three filename prefixes = different recordings: frame_bad_printing, frame_DS_10hBN_1, frame_Test 20_11. Numbers in filenames are video frame numbers, so neighbouring frames are near-duplicates. Split by recording/frame blocks to avoid leakage.
- Images are colour-mapped PNGs with camera overlays (temperature text, dashed box). Brightness = relative temperature, not exact degrees. Need to crop/mask overlays.
- No metadata file in the download, only PNGs (plus a hidden macOS .DS_Store file, which must be ignored when loading). Labels = folder names.
- Sample image is 200x200 px (camera is 640x480, so frames were cropped/resized by the dataset authors). Need to verify all images are 200x200.

## Oct 27, 2026: Stage 1 exploration (part 1)
- All 5,781 images readable, all 200x200x3, all filenames parsed (frame_<recording>_<frame>.png).
- 3 recordings: DS_10hBN_1 (3,746), Test 20_11_28_23 (1,341), bad_printing (694). Table saved: results/table_recording_by_class.csv
- CONFOUNDING: Under Extrusion only in bad_printing; 30/38 Warping from Test 20_11_28_23. A model could learn the recording/setup instead of the defect. Must test for this.
- Cannot split by whole recording (classes would disappear from training). Plan: split by blocks of consecutive frames within each recording.
- Duplicate: frame_bad_printing_02012 (Over Extrusion) and _02013 (Normal Print) are identical files with different labels. Decision: exclude both -> 5,779 images.
- Fig 1 saved: figures/fig01_samples_per_class.png (6 random images per class, seed 42). After exclusion: Normal 5,118, Over Ext 371, Under Ext 153, Layer Shift 99, Warping 38 = 5,779.
- Each recording has a distinct view AND overlay style: DS_10hBN_1 = wide grid view + red arrow + small box; bad_printing = nozzle close-up + temperature text + large dashed rectangle; Test 20_11_28 = dashed circle. Overlays are a "recording fingerprint", which strengthens the confounding risk. Overlay removal/masking is essential in Stage 2.
- Defects are visually subtle within a recording (Normal vs Under Ext vs Layer Shift look similar), which justifies quantitative texture/thermal features.

## Oct 27, 2026: Stage 2 preprocessing (part 1)
- Overlay detection by colour frequency (grey/white/black/red pixels across 300 frames per recording) was tested and REJECTED: the camera palette shows the hottest areas as near-white (same as the overlay text), black dashes resemble the coldest colour, and nozzle edges move. Masks either missed overlays or flagged real hot spots. Fig saved: figures/fig02_overlay_maps.png
- Median filter test (3x3, 5x5, 7x7): 5x5 chosen. It removes the dashed lines, circle, and "1" marker while keeping print structure. 7x7 too blurry. Limitation: slight softening of fine texture (applied equally to all classes). 
- Overlay masks defined from coordinate maps: DS_10hBN_1 arrowhead (x 50-72, y 68-90), bad_printing temperature text (x 0-52, y 64-124), Test 20_11_28_23 none. Inside each box: pixels overlay-coloured in >20% of frames, dilated 2 px. Coverage: 0.6%, 4.2%, 0%.
- Cleaning = cv2.inpaint (Telea, radius 3) on the mask, then 5x5 median filter. Fig saved: figures/fig03_overlay_cleaning.png. Masks saved: results/overlay_masks.npz
- Result: >95% of overlays removed. Minor residuals: faint arrow-shaft trace (DS), faint "1" trace (Test), smooth/wavy inpainted area (bad_printing). Inpainted area is recording-specific, which adds to the confounding risk -> test in Stage 4.
- Preprocessing applied to all 5,779 images in about 7 s: inpaint + median 5x5 -> greyscale -> CLAHE. Saved to data/processed/images_preprocessed.npz (240 MB; arrays "gray" and "clahe") with index data/processed/processed_index.csv (row k = image k). Not on GitHub (data/ is ignored); the notebook recreates it in about a minute.
- Fig 6 (figures/fig06_preprocessing_pipeline.png): pipeline on one example per class. Shows each class mostly comes from one recording, and Under Ext vs Layer Shift look nearly identical within bad_printing.

## Oct 27, 2026: Stage 3 feature extraction
- 27 features per image (results/features.csv, 5,779 x 31): heat on greyscale (mean, std, p05, p95, hot_fraction >200, cold_fraction <50, largest_hot_area); GLCM on CLAHE (32 levels, d=1,3, 4 angles averaged: contrast, homogeneity, energy, correlation); uniform LBP P=8 R=1 (10 bins); edges on CLAHE (Canny 50/150 density, mean Sobel gradient). About 13 s total.
- Class averages (all recordings): Normal/Over Ext look very different from Under/LayerShift/Warping, but this mirrors the recordings (DS_10hBN_1 grid view vs nozzle close-ups).
- Fig 7 (figures/fig07_class_comparison.png): box plots, all recordings vs within bad_printing (only recording with all 5 classes; Warping n=6 there). Within one recording, boxes overlap heavily; only modest shifts.
- Fig 8 (figures/fig08_feature_effect_sizes.png, results/feature_effect_sizes.csv): Kruskal-Wallis effect size eps2. Intensity features roughly halve within bad_printing (confounded with recording). Texture/edge features hold up or increase (GLCM contrast 0.098 -> 0.139, edge density 0.076 -> 0.108, gradient 0.066 -> 0.100), so they carry real defect-related signal. All effects small-moderate (max ~0.14). lbp_2/3/6 ~0 within. P-values optimistic (consecutive frames not independent); report effect sizes.
- Stage 3 done = fallback classical comparison study complete.

## Oct 27, 2026: Stage 4 classification
- Blocks for leakage-safe split: segments break on recording/class change or frame gap >5; blocks of <=20 frames. 434 segments, 610 blocks. Defect episodes are very short (avg frames per segment: Normal ~23, Under ~8, LayerSh ~4, Over ~2.4, Warping ~1.8), i.e. defects are mostly 1-3 frame moments between near-identical Normal frames -> fuzzy labels, accuracy ceiling.
- 5-fold CV, class_weight balanced. Macro-F1: baseline 0.188; RF random split 0.618 vs block split 0.364; SVM random 0.388 vs block 0.322. Leakage inflates RF by ~0.25 (~70%). Accuracy misleading (baseline 0.886). results/classification_summary.csv
- Fig 9 (confusion matrices): RF sends most defects to Normal (Over 50%, LayerSh 43%, Warp 71%); Under and LayerSh confused with each other; SVM catches more defects but many false alarms (16% of Normal -> Warping). Warping F1 0.06-0.08.
- Confound test: features predict the RECORDING with accuracy 0.999. Within bad_printing (4 classes, no Warping): macro-F1 RF 0.289, SVM 0.314 vs baseline 0.179 (balanced acc 0.29/0.34, chance 0.25). 737 of 804 SVM Normal->Warping false alarms (92%) from Test recording = model learned camera setup.
- Conclusion: small real defect signal in texture/edge features, but performance largely driven by recording-specific factors and inflated by near-duplicate frames.


## Oct 27, 2026: Optional CNN comparison
- Restore point before CNN: git tag "classical-complete" (commit 36ddffd), pushed to GitHub.
- PyTorch 2.14.1 on Apple GPU (mps). Pretrained ResNet18 (ImageNet) as FROZEN feature extractor: preprocessed greyscale -> 3 channels -> 224x224 -> ImageNet normalization -> 512 features. 12 s for all images. results/cnn_features.npz
- Identical evaluation to Stage 4 (same block split, RF/SVM, confound tests). results/classical_vs_cnn.csv, Fig 11.
- Macro-F1 classical vs CNN: leaky RF 0.618 vs 0.684; fair RF 0.364 vs 0.435; fair SVM 0.322 vs 0.438; recording 0.998 vs 1.000; within bad_printing RF 0.289 vs 0.423, SVM 0.314 vs 0.424.
- Conclusion: CNN features better in every fair test, biggest gain within one recording (more real defect info). But equally confounded (recording 1.000) and equally inflated by leakage (~0.25). Dataset limits set the main ceiling. Caveats: not fine-tuned; single CV run per setting.


## Oct 27, 2026: Stage 5 CNN training (proposal A2), seed 0
- 2 models x 4 losses (CE, weighted CE, focal g=1, g=2), same 5 block folds as Stage 4; validation = 1/6 of training folds by block; Adam (SmallCNN lr 1e-3 @128px, ResNet-18 lr 1e-4 @224px, ImageNet-pretrained, fully fine-tuned); early stopping patience 4, max 20 epochs; train-only augmentation (shift +/-8 px, brightness x0.9-1.1). SmallCNN 21 min, ResNet-18 86 min on M4 (mps). results/cnn_runs/, results/cnn_results_seed0.csv
- Focal gamma chosen by mean val F1: g=2 for both models.
- Macro-F1: SmallCNN CE 0.322 / WCE 0.294 / focal 0.275; ResNet CE 0.483 / WCE 0.472 / focal 0.434. Balanced acc ResNet CE 0.466 -> WCE 0.684.
- Rare-class recall up strongly with imbalance-aware losses (ResNet Warping 0.13 -> 0.66-0.68; LayerSh 0.39 -> 0.47-0.49; SmallCNN Warping 0.00 -> 0.61-0.79). Accuracy cost: ResNet 8.6-11 pts, SmallCNN 33-38 pts (hypothesis said <=2).
- Hypothesis: recall part SUPPORTED, macro-F1 part NOT supported, accuracy-cost part NOT supported. Lightweight CNN NOT competitive with ResNet-18.
- Best model overall: fine-tuned ResNet-18 CE 0.483 > frozen ResNet-18 0.44 > classical RF 0.36 > baseline 0.19. Caution: may partly use recording shortcut -> check with Grad-CAM.
- To do: bootstrap CIs, extra seeds, balanced re-test, overlay ablation, Grad-CAM.


## Oct 27, 2026: Stage 6 evaluation (proposal A3)
- 95% CIs by BLOCK bootstrap (1000 resamples; frames not independent). results/cnn_confidence_intervals.csv, cnn_differences_vs_ce.csv
- Hypothesis test (imbalance-aware minus CE): Warping recall reliably higher in all 4 cases (e.g. ResNet WCE [+0.29, +0.75]); LayerSh recall reliable only for SmallCNN focal [+0.06, +0.63]; macro-F1 no reliable gain (all CIs cross 0); accuracy reliably lower by >=6 pts (ResNet WCE [-0.11, -0.06]). -> Hypothesis PARTIALLY supported (recall yes; macro-F1 and <=2-pt accuracy cost no).
- Wide CIs, e.g. ResNet focal Warping recall 0.68 [0.43, 0.89] (only 38 images).
- Balanced re-test (38 per class, 1000 draws): best ResNet WCE 0.683 accuracy vs published ~97% [5]. Ranking flips: CE best on natural accuracy (0.889) but worst on balanced (0.466). results/cnn_balanced_retest.csv
- Fig 12: ResNet CE sends 68% of Warping to Normal; WCE puts 66% on diagonal, Over/Under 0.73; Normal 0.95 -> 0.82. Under vs LayerSh still confused (0.28).
- Overlay ablation (ResNet CE, unmasked raw greyscale): no reliable difference (macro-F1 0.483 vs 0.489, CI [-0.05, +0.05]). Overlay shortcut ruled out; masked results stay the headline. results/overlay_ablation.csv
- Grad-CAM (Fig 13, ResNet WCE fold 0): mostly focuses on nozzle tip / fresh bead (physically meaningful); some decisions use background (bed reflection, corners). Errors follow the recording's typical class (bad_printing -> Under, DS_10hBN_1 -> Over, Test -> Normal) = recording confound inside the CNN. Limitation: 7x7 CAM resolution.
- Remaining: multi-seed runs (seeds 1, 2) running overnight.


## Oct 28, 2026: Multi-seed runs (proposal complete)
- Seeds 1, 2 for all 6 configs (2 models x CE/WCE/focal g2); same folds. Note: Mac slept 02:28-10:34 (lid/sleep), resumed automatically; total wall time ~11 h. results/cnn_results_3seeds.csv
- Mean +/- SD macro-F1: SmallCNN CE 0.315+/-0.009, WCE 0.285+/-0.019, focal 0.274+/-0.002; ResNet CE 0.477+/-0.059, WCE 0.466+/-0.012, focal 0.445+/-0.020.
- Warping recall: SmallCNN 0.00 -> 0.61/0.68; ResNet 0.15+/-0.13 -> 0.63/0.59. LayerSh: SmallCNN 0.01 -> 0.23/0.30; ResNet 0.36 -> 0.50/0.49. Accuracy: SmallCNN 0.85 -> 0.52/0.48; ResNet 0.88 -> 0.80/0.78.
- Per-seed: rare-class recall and balanced acc UP and accuracy DOWN in all 3 seeds for every imbalance-aware loss; SmallCNN macro-F1 DOWN in all 3 seeds; ResNet macro-F1 differences within seed variation.
- New: WCE stabilises ResNet (macro-F1 SD 0.059 -> 0.012; CE warping recall very seed-dependent).
- FINAL: hypothesis partially supported (recall + stability yes; macro-F1 no; accuracy cost 8-37 pts, not <=2). All proposal items (A1-A3) complete.


## Oct 28, 2026: Extension - temporal input + seed ensemble (exploratory, not in proposal)
- Temporal input: ResNet-18 with 3 channels = frame t-3, t, t+3 from the same recording (K=3 fixed in advance), same folds/settings. Neighbour frames are input only; a few may come from adjacent blocks (minor limitation).
- Seed 0: CE 0.483 -> 0.538 macro-F1 (CI [-0.00, +0.12]); WCE 0.472 -> 0.488 (CI [-0.02, +0.05]), WCE accuracy reliably up +0.03 (CI [+0.01, +0.05]).
- Seed ensemble (avg of 3 seeds' probabilities, single frame): CE 0.518, WCE 0.489 macro-F1; WCE best balanced acc 0.697.
- Confirmation, temporal CE seeds 0-2: macro-F1 0.513 +/- 0.022 vs single 0.477 +/- 0.059; per-seed diff +0.055, +0.078, -0.027 -> gain NOT consistent. More stable (SD 0.059 -> 0.022). LayerSh recall up in all 3 seeds (+0.01/+0.06/+0.08). Warping recall 0.237 in all seeds.
- Conclusion: promising future-work direction, report as exploratory extension, not a main result. results/extension_temporal_ensemble.csv, extension_temporal_3seeds.csv


## Nov 3, 2026: Extension - prediction smoothing + threshold tuning (no training)
- Notebook 08_improve.ipynb. Reuses saved test predictions of ResNet-18 CE and WCE, seeds 0-2. results/extension_smoothing_tuning.csv
- Smoothing: average class probabilities over a centred 5-frame window (fixed in advance) within continuous video stretches (same recording, frame gap <=5; labels never used).
  - WCE: macro-F1 0.466 -> 0.494 +/- 0.008, balanced acc 0.669 -> 0.707, accuracy 0.799 -> 0.807, Warping recall 0.632 -> 0.693. Gain in ALL 3 seeds (+0.024, +0.027, +0.033). Removes isolated false alarms.
  - CE: macro-F1 0.477 -> 0.448, worse in all 3 seeds; Warping recall 0.149 -> 0.088. Short (1-3 frame) defect detections get averaged away.
- Threshold tuning: one log-bias per defect class, coordinate search maximizing macro-F1, learned on the OTHER 4 folds only (cross-fitting), applied to the held-out fold.
  - CE tuned 0.490 (+0.027, +0.023, -0.011); WCE tuned 0.487 (+0.049, +0.020, -0.005): small, inconsistent. Moves both models to the middle (CE more detections, WCE fewer false alarms).
  - Smoothed + tuned: CE 0.486, WCE 0.483: no better than WCE smoothed alone.
- Best overall single-frame result: ResNet-18 + weighted CE + 5-frame smoothing (macro-F1 0.494, balanced acc 0.707, Warping recall 0.693). Report as an extension, not the main result.

