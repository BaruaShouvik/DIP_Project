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