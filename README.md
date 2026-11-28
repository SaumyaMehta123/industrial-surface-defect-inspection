---
title: Industrial Surface Defect Inspection
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
short_description: PyTorch CNN that classifies six steel surface defects
---

# Industrial Surface Defect Inspection

A custom PyTorch CNN (three convolutional layers, 37,126 trainable parameters) that classifies
steel surface images into six NEU-DET defect classes: crazing, inclusion, patches,
pitted surface, rolled-in scale and scratches.

- Input: 64 × 64 grayscale (images are converted and resized automatically)
- Test accuracy: 86.30% on 270 held-out NEU-DET test images
- Upload your own image, or click one of six real NEU-DET test-split sample images
- Probabilities are softmax confidence scores, not guaranteed certainty

Sample images are the first test-split image (by filename) of each class, with no cherry-picking.
Dataset: NEU-DET (Northeastern University surface defect database).
