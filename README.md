# NeuroLens

A local research workspace for exploring four-class brain MRI slice classifiers. Upload a single de-identified JPEG or PNG or open a sample from the testing folder. Inspect the scores, compare the original and Grad-CAM views, download a text report and explore the confusion matrix.

**Research and education only.** An arbitrary image can receive a confident prediction. The model cannot diagnose a tumor, rule one out or establish its boundaries. Results are per image. Patient-level independence has not been verified.

## Final training · Higher-resolution attention

**94.69% grouped validation accuracy** (2,764 of 2,919 slices) using an equal blend of the prior 224 px predictions and the fine-tuned 320 px ensemble. This is 21 additional correct predictions over 93.97%. Reaching 95% on these folds would require another 10. At 320 px alone, accuracy stayed at 94.21% after deeper fine-tuning. Both designated test sets remain reserved and the dashboard remains unchanged.

See the [training design and limitations](docs/FINAL_TRAINING.md), [comparison chart](results/final-regions/comparison.png) and [paired results](results/final-regions/report.json).

## Phase 7 · Tumor-region supervision and ensemble weights

The three region-focused models reached **93.97% grouped validation accuracy** with equal weights (2,743 of 2,919). The previous ensemble scored 90.72%. Learning weights inside each training split gave 93.87%, with 14 tumor slices labeled no tumor compared with 16 for equal weights. The planned blend of the previous and learned ensembles reached 92.29%.

We matched 2,295 training annotations across the development folds. Inference requires only an image. The 95% target remains unmet. Neither reserved test set was evaluated, and the dashboard still serves its earlier model. See the [experiment and limitations](docs/REGIONS.md), [comparison chart](results/regions/comparison.png) and [full report](results/regions/report.json).

## Phase 7 · Medical pretraining and preprocessing

Adding a [RadImageNet](https://github.com/BMEII-AI/RadImageNet) DenseNet121 to the Phase 5 ensemble reached **90.72% grouped validation accuracy** (2,648 of 2,919 slices). The gain of four correct predictions is uncertain. Tumor slices classified as no tumor rose from 19 to 21. Phase 5 remains the research reference. The dashboard and both reserved test sets are unchanged.

We traced 82 shared glioma–meningioma errors, checked linked source records and trained five DenseNet121 configurations across five folds each. Increasing resolution alone had the strongest preprocessing result. See the [analysis and reproduction steps](docs/PHASE7.md), [comparison chart](results/phase7/comparison.png) and [validation report](results/phase7/report.json).

## Phase 6 · Higher-resolution MRI preprocessing

**Phase 5 led the Phase 6 comparison at 90.58% grouped validation accuracy.** All three Phase 5 models missed 141 of the same slices. The ensemble confused glioma and meningioma on 82 of them. We retrained EfficientNetV2-B0 at 320 × 320 on the GPU with limited border trimming and local contrast enhancement. On its own it recovered 23 of the 141 cases. Adding it to the ensemble recovered none of those cases and scored 90.48% across 2,919 slices.

See the [error analysis and decision](docs/PHASE6.md), [comparison chart](results/phase6/comparison.png) and [validation report](results/phase6/report.json). Both reserved test sets and the dashboard remain unchanged.

## Phase 5 · Ensemble results

**90.58% grouped validation accuracy** across 2,919 development slices. Equal averaging of DenseNet121, EfficientNetV2-B0 and ConvNeXt-Tiny improved on DenseNet121 + specialist by 1.85 percentage points. Tumor slices predicted as no tumor fell from 26 to 19. Adding the specialist to the ensemble reduced accuracy to 90.07%.

See the [experiment and limitations](docs/ENSEMBLE.md), [class and fold comparison](results/phase5/ensemble/comparison.png) and [validation report](results/phase5/ensemble/report.json). Both designated test sets remain reserved. The 95% target remains unmet, and the dashboard still uses its earlier model.

## Phase 5 · Grouped GPU training

Across 2,919 validation slices in five folds, the frozen DenseNet121 feature SVM scored 88.11%, fine-tuned DenseNet121 scored 88.22% and adding a glioma–meningioma specialist scored **88.73%**. The combined model correctly classified 18 more slices than the baseline and labeled 26 tumor slices as no tumor, down from 39. The estimated gain remains uncertain. Some patient identifiers are missing, and both designated test partitions remain reserved. The dashboard still serves its earlier model.

See the [training protocol](docs/PHASE5.md), [accuracy and recall chart](results/phase5/comparison.png) and [paired validation report](results/phase5/report.json).

## Dataset audit and grouped pilot

**The historical test split contains likely patient overlap.** A public study manifest matched all 7,200 Kaggle files by checksum and linked 837 of the old 1,187 test slices to 204 inferred patients also represented in training. The figures below for the older splits describe historical experiments. They cannot establish accuracy on unseen patients.

We [screened four external MRI collections](docs/DATASET_PILOT.md) and tested BrTCMI in five grouped validation folds. Kaggle alone achieved 88.11% accuracy. Adding BrTCMI directly gave 85.92%. Accounting for differences between sources gave 87.98% and reduced false “no tumor” predictions from 39 to 30. These are validation results on a redesigned split. Both designated test partitions were reserved during the pilot. The 95% test target remains unverified.

## New GPU experiments

The GPU input loader defaults to `prepared/kaggle-v2`, built from [Masoud Nickparvar's Brain Tumor MRI Dataset, version 2](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2). The [source comparison](results/kaggle-v2-comparison.json) records the archive hash, local overlap and the checksums of the prepared files. The scans and derived image data stay out of Git.

Use the [GPU and dataset guide](docs/TRAINING_SETUP.md) to prepare Kaggle v2, fine-tune EfficientNet-B0, DenseNet121 and EfficientNetV2-B0, and select a checkpoint. The WSL2 training environment and versioned dataset are separate from the Windows dashboard. The original local image folders and prepared v1 copy were removed after verifying every image and split against Kaggle.

### DenseNet121 retraining on Kaggle v2

The [second run](results/transfer-v2/report.json) correctly classified **1,023 of the same 1,187 test slices**. It corrected 42 errors and introduced 25, a net gain of 17 correct classifications. Both runs include every prediction, even when flagged for review.

| Metric | DenseNet121 v1 | DenseNet121 v2 |
| --- | ---: | ---: |
| Validation accuracy | 95.96% | 94.70% |
| Test accuracy | 84.75% | 86.18% |
| Test macro F1 | 83.36% | 84.77% |
| Glioma recall | 80.22% | 85.52% |
| Meningioma recall | 65.60% | 67.73% |
| No-tumor recall | 97.16% | 95.45% |
| Pituitary recall | 97.84% | 96.49% |
| Tumor slices predicted as no tumor | 75 | 70 |

The [baseline audit](results/transfer-v2/baseline.json) found a gap in source coverage. For glioma and meningioma slices with original dimensions other than 512 × 512, correct classifications rose from 48 to 60 out of 166. These groups still account for 106 of 164 errors. The training split has only 23 examples across these two groups, all meningioma. Original dimensions can be a proxy for several differences in how images were produced.

The [v2 training guide](docs/TRAINING_SETUP.md#6-densenet121-retraining-and-error-analysis) explains the normalization, augmentation, weighting, selection and prediction commands. See the [paired comparison chart](results/transfer-v2/comparison.png). The v1 test errors informed this redesign, so confirmation requires a new patient-separated evaluation. The Windows dashboard still uses the historical model.

### First Kaggle v2 experiment

We trained on 1,978 images, selected by macro F1 on 396 validation images and calibrated DenseNet121 on 263 separate images. Macro F1 gives equal weight to each of the four classes. The [selection record](results/transfer-v1/selection.json) identifies each saved checkpoint.

| ImageNet model | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: |
| DenseNet121 | 95.96% | 95.42% |
| EfficientNetV2-B0 | 94.70% | 94.04% |
| EfficientNet-B0 | 94.19% | 93.35% |

DenseNet121 classified **1,006 of 1,187 held-out slices correctly (84.75% accuracy, 83.36% macro F1)**. This includes all 172 images flagged for review. Meningioma had the lowest recall at 185 of 282 (65.60%). The model predicted “no tumor” for 32 glioma, 42 meningioma and one pituitary image. See the [test report](results/transfer-v1/report.json) and [validation curves and confusion matrix](results/transfer-v1/evaluation.png).

Test accuracy was 11.21 percentage points below validation accuracy. The old dashboard benchmark used different test images, so these scores do not establish an improvement. The dataset lacks patient identifiers. A future evaluation should use an independent patient cohort. The Windows dashboard still serves ResNet50V2 + SVM. See [local prediction instructions](docs/TRAINING_SETUP.md#5-inspect-the-results-and-score-a-slice-locally) to try DenseNet121 separately.

## Start on Windows

With this workspace's existing environment and trained files, run the following from the project root.

~~~powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
~~~

Open [NeuroLens](http://127.0.0.1:5000) after the server prints Ready. Keep the terminal open. Ctrl+C stops it. The launcher builds the React app and runs Flask locally. Add -Legacy to load the original Keras checkpoint for comparison.

## Fresh checkout

Install Python with a compatible TensorFlow build and Node.js 20 or newer. The local Windows run used Python 3.14 with TensorFlow 2.22.0rc0. For a fresh environment, Python 3.12 with a compatible stable TensorFlow wheel is an option.

~~~powershell
py -3.12 -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
~~~

The dataset and weights are excluded from Git. Follow the GPU guide above for training. For the Windows dashboard, supply its saved inference weights before running the following commands.

~~~powershell
.\venv\Scripts\python -m unittest discover -s tests -v
powershell -ExecutionPolicy Bypass -File .\start.ps1
~~~

For inference alone, supply encoder.weights.h5, head.npz and report.json under weights/research/. To use the legacy fallback, supply weights/brain_tumor_model.keras and weights/class_names.json. Samples appear only when their corresponding dataset files exist. Use npm.cmd --prefix frontend run dev for a Vite development server with a local API proxy.

## Historical dashboard evaluation

The [ResNet50V2 + SVM report](results/research.json) comes from the earlier 7,013-image dataset. The audit excluded 1,365 training images in similarity groups shared with testing, including 111 exact matches at model input resolution. It excluded another 13 images with conflicting group labels.

| Split | Images | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Validation, selected configuration | 409 | 93.89% | 94.05% |
| All test images | 1,584 | 88.95% | 88.76% |
| One image per test similarity group | 1,293 | 87.24% | 86.77% |

The fitted classifier uses features from two depths of an ImageNet ResNet50V2, four class-balanced support vector machines and a validation-derived temperature. It was selected from nine configurations, then refit on 4,051 eligible training images. See [methodology and limitations](docs/ARCHITECTURE.md).

The [historical report](results/metrics.txt) recorded 94.1% with the previous split and stochastic evaluation. The new result does not demonstrate an accuracy gain. The original split allowed related images on both sides. Screenshots, videos, archives and plots from the previous interface and model are historical.

The [direct comparison](results/comparison.json) uses the 527 test slices whose similarity groups have no matches anywhere in the original Training folder. Running both saved models deterministically on those slices gave 451 correct predictions for the original model (85.58%) and 447 for the research model (84.82%). This subset is imbalanced, with only 23 no-tumor images and 269 glioma images. Run `python -m training.compare` to reproduce the comparison with both checkpoints and the matching local dataset. The dashboard defaults to the research model because it has an audited training split and a linked evaluation report.

## Local API

- GET /health returns model availability, class order, available sample indices and the active evaluation report.
- POST /predict accepts a multipart field named image. Limits are 8 MB, one frame, at least 32 pixels along each axis and at most 16 megapixels. The response includes a label, model scores, normalized entropy, a review flag and a base64 PNG overlay when available.
- No uploaded images are written to the project by the API. The browser keeps the current scan and up to eight session results in memory. Downloaded reports and clipboard content are controlled by the user.

This is a loopback development server. Do not expose it to a public network. The repository's historical deployment files do not bundle the locally trained assets.

[MIT license](LICENSE)
