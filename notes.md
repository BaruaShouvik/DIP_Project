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