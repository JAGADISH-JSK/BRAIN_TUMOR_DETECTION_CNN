# Phase 6 · High-resolution MRI experiment

## Results

**Keep the Phase 5 ensemble as the research baseline.** We trained EfficientNetV2-B0 on the RTX 2050 across all five folds. All 120 sampled predictions matched after reloading the checkpoints. The [paired report](../results/phase6/report.json) covers 2,919 held-out development slices.

| Configuration | Correct | Accuracy | Macro F1 | Tumor labeled no tumor | Shared errors corrected out of 141 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 5 ensemble | 2,644 | **90.58%** | **90.80%** | 19 | 0 |
| EfficientNetV2-B0, 224 px | 2,598 | 89.00% | 89.17% | 22 | 0 |
| EfficientNetV2-B0, 320 px | 2,584 | 88.52% | 88.75% | 31 | 23 |
| Replace the 224 px model with 320 px | 2,636 | 90.30% | 90.52% | 21 | 2 |
| Average all four models | 2,641 | 90.48% | 90.58% | 21 | 0 |

![Shared error matrix and five-fold validation scores](../results/phase6/comparison.png)

The new model alone recovered 10 glioma, 7 meningioma, 4 no-tumor and 2 pituitary slices from the shared errors. Across the full dataset it corrected 112 errors made by the 224 px model and introduced 126. The new model's scores did not outweigh the other three models on any of the 141 cases when averaged equally.

The four-model average corrected 35 other Phase 5 errors and introduced 38. Its accuracy changed by −0.10 percentage points (paired grouped bootstrap 95% interval −0.76 to +0.54). This gives no clear evidence of improvement. Reaching 95% on this validation set would take at least 2,774 correct predictions, 130 more than Phase 5. The dashboard model remains unchanged.

The next experiment should separate the effects of resolution, cropping and contrast by varying one at a time with a fixed training schedule. Prioritize reviewing the labels and source records for the 82 glioma–meningioma mix-ups. Keep the designated test partitions reserved while selecting the model.

## Why change the inputs?

We reproduced all four historical confusion matrices from saved [Phase 5](ENSEMBLE.md) fold predictions before analyzing errors. All three individual models missed the same 141 slices from 80 groups. Their top choices were identical for 117 of those slices. The old ensemble missed all 141. It made another 134 errors on images where at least one model got the label right.

| Dataset label | Shared errors | Most common wrong ensemble label | Count |
| --- | ---: | --- | ---: |
| Glioma | 62 | Meningioma | 57 |
| Meningioma | 45 | Glioma | 25 |
| No tumor | 17 | Meningioma | 7 |
| Pituitary | 17 | Meningioma | 10 |

Shared errors affected 33 of 186 SARTAJ/untraced slices (17.74%), 91 of 2,300 Figshare slices (3.96%) and 17 of 433 Br35H slices (3.93%). Source and class are linked. These differences cannot establish a specific cause. Errors refer to disagreement with the dataset label. No clinical re-annotation was performed.

The [input audit](../results/phase6/errors.json) compares the shared errors with the other 2,778 validation slices on the original 224 × 224 pipeline. The foreground threshold is 9% of each image's 99.5th intensity percentile. Median foreground area was 52.8% versus 51.9%. Median foreground intensity standard deviation relative to the upper percentile plus one was 0.187 versus 0.180. Relative edge strength, measured as the standard deviation of the Laplacian on the same scale, was 0.113 versus 0.121. There is little evidence of a general contrast deficit.

## Protocol

1. Use the same 2,919 Kaggle development slices across five folds. Reconstruct the 594 linked groups from the [grouped pilot](DATASET_PILOT.md), matching every row and checksum. Neither reserved test set is used. Patient identifiers are incomplete. The previous validation errors influenced the design, so a fresh patient-separated evaluation is still needed.
2. Verify each original JPEG by SHA-256. Convert to grayscale and correct EXIF orientation. A foreground pixel exceeds 6.5% of the slice's 99.5th intensity percentile. Bound that foreground, preserve a 3.5% margin when possible, and cap trimming at 12% on each side. This is a dark-border crop without anatomical segmentation. Some dark tissue could be affected. Scale intensities using the upper percentile, preserve aspect ratio and pad to 320 × 320. Mix 35% contrast-limited adaptive histogram equalization (CLAHE, clip limit 1.5, 8 × 8 tiles) with 65% original normalized intensity, preserving black background. This trimmed 2,231 images, with median area removed of 11.34% across all slices.
3. Start from ImageNet EfficientNetV2-B0 for each fold. Cache frozen features through `block6f_add` for original, mirrored and two seeded augmented views. Augmentations vary framing, gamma, gain, offset, noise and blur. Train the four-class head for ten epochs at 0.003, batch 128. Fine-tune the last two residual blocks and top layers for five epochs at 0.00007, batch 48. Batch normalization stays frozen. Use the Phase 5 mixed-precision AdamW training loop with inverse square-root class weighting and reset trainable weights and optimizer state between folds. This tests the whole recipe. Higher resolution, crop, contrast treatment, augmentation and training depth changed together.
4. Score each held-out image using mean original and mirrored logits, followed by softmax. The primary comparison uses an equal probability average of the previous three models and the new model. The two EfficientNet versions receive half the combined weight. Also evaluate replacing the old EfficientNet and the new model alone. Only corresponding held-out folds can contribute to the average. Grouped bootstrap intervals use 5,000 resamples of fixed paired predictions and do not include uncertainty from retraining or model selection.

## Reproduction

Run after [Phase 5](ENSEMBLE.md#reproduction) with its local fold artifacts and the Kaggle archive. The Windows virtual environment needs OpenCV from `requirements.txt`. Use the WSL GPU environment for feature extraction and training.

~~~powershell
.\venv\Scripts\python -m training.phase6_data
.\venv\Scripts\python -m training.phase6_report --audit-only
wsl.exe -d Ubuntu --exec bash training/gpu.sh training.phase6_gpu
wsl.exe -d Ubuntu --exec bash training/gpu.sh training.phase6_train
.\venv\Scripts\python -m training.phase6_report
.\venv\Scripts\python -m training.plot_phase6
.\venv\Scripts\python -m unittest discover -s tests -p test_phase6.py -v
~~~

Each preparation step protects its completed local cache. Resume at the first unfinished step. Completed training folds are verified and skipped. Each saved weights file under `weights/phase6/fold-*/model.weights.h5` loads into the full network returned by `training.phase6_gpu.network()`. Each fold's reload check compares 24 image predictions against cached feature predictions. The local `prepared/phase6/review_after.csv` lists all 141 cases and the before/after predictions. Scans, image-level records, feature caches and weights stay out of Git.
