# MRI source audit and grouped validation

## What went wrong with the previous evaluation

The original preparation separated exact images, similar thumbnails and horizontal mirrors. Different slices of the same patient can pass those checks. A [published grouping manifest](https://doi.org/10.5281/zenodo.25648842) by Cmak Zeelan Basha contains a matching path, label and SHA-256 for all 7,200 files in the [Kaggle v2 release](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2). Its authors recovered Figshare patient groups for 4,996 images. These are inferred links. We have no hospital records to verify them independently.

| Historical partition | Slices | Linked to training patients | Patient unknown |
| --- | ---: | ---: | ---: |
| Validation | 396 | 330 | 66 |
| Calibration | 263 | 215 | 47 |
| Test | 1,187 | 837 | 345 |

The old train and test sets share 204 inferred patients. Only five old test slices have a recovered identifier absent from training. The previous 86.18% result remains an accurate count for that split, but cannot establish performance on unseen patients. The [group audit](../results/grouped-pilot/groups.json) also counts copy links. These counts overlap and should never be added together.

## Candidate datasets

All four Mendeley Data records list CC BY 4.0. We verified the publisher's inner ZIP checksums, decoded the labeled files and screened the complete Kaggle archive against all four collections. No external scans or per-image identifiers are included in this repository.

| Release | Labeled images read | Images in a group containing Kaggle data | Decision |
| --- | ---: | ---: | --- |
| [BrTCMI v1, Mia et al.](https://doi.org/10.17632/8kdbnj3gjb.1) | 4,745 | 0 | Pilot the deduplicated training partition |
| [BDNeuro-MRI v9, Hira et al.](https://doi.org/10.17632/zwr4ntf94j.9) | 5,941 | 4,485 | Exclude from this pilot. 3,315 files match Kaggle byte for byte |
| [Four-class v3, Jamil et al.](https://doi.org/10.17632/82mtzd8x72.3) | 1,137 | 737 | Exclude. Catalog advertises 1,200 images and the pituitary label is narrower |
| [PMRAM v2, Mannan et al., raw images](https://doi.org/10.17632/m7w55sw88b.2) | 1,505 | 844 | Exclude. No augmented copies were used |

The [source audit](../results/source-audit.json) records exact file and grayscale matches separately. Similarity groups connect grayscale 48 × 48 thumbnails by normalized correlation of at least 0.995, including horizontal mirrors and transitive links. This screen can miss rotations, crops and scans from the same patient. A match is a reason for caution and does not by itself prove identity.

BrTCMI contains four matching labels with 224 × 224 PNG images. All 4,745 publisher metadata hashes matched. The catalog reports patient-wise splitting. The supplied README and QC report explicitly say this could not be verified because a patient mapping is unavailable. We retained one representative per detected group, leaving 2,992 training images and 837 reserved test images. We did not score the reserved set.

## Controlled comparison

1. Connect known patient IDs, published copy and study groups, original Kaggle similarity groups, identical file hashes and pixel hashes before filtering. Reserve every component touching the published grouped test set. The merged train and validation pool is a new development benchmark. Some of its images belonged to earlier local test splits.
2. Drop publisher-excluded copies, known augmentations and conflicting labels. Select one representative per local similarity group. Assign 2,919 Kaggle slices from 594 components to five stratified group folds with seed 42. Patient IDs remain unavailable for some components.
3. Use frozen ImageNet DenseNet121 features from the end of the third and fourth dense blocks. Use the v2 per-image grayscale normalization. Average pooled features from the original and horizontal mirror, square-root and L2-normalize each block, then combine the blocks with equal weight. No fine-tuned MRI weights are reused.
4. Train a class-balanced radial basis SVM with C = 10 and gamma = 2 in each fold. Compare Kaggle alone with the same fold plus all 2,992 BrTCMI training images. Each Kaggle image contributes one validation prediction to each arm. The pooled metrics weight slices equally.
5. After observing a decline with direct pooling, run an exploratory variant with separate class balancing for each source and equal weights on shared and source-specific features. This halves the kernel similarity between images from different sources, following the feature augmentation idea of [Daumé, 2007](https://aclanthology.org/P07-1033/). The same validation folds informed this variant.

The pilot tests whether extra training images help this particular classifier. It does not measure a deployment model, a final test score or a 95% guarantee. Both image-level class recall and false “no tumor” counts matter. Reserve a new, independently sourced cohort with verified patient IDs for a final evaluation.

## Results and next experiment

| Training approach | Correct / 2,919 | Accuracy | Macro F1 | Glioma recall | Meningioma recall | Tumors predicted as no tumor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kaggle alone | 2,572 | 88.11% | 88.34% | 84.61% | 84.62% | 39 |
| Kaggle + BrTCMI, pooled | 2,508 | 85.92% | 86.21% | 84.17% | 75.85% | 37 |
| Kaggle + BrTCMI, source-aware | 2,568 | 87.98% | 88.46% | 83.38% | 85.69% | 30 |

Direct pooling reduced accuracy in every fold. The source-aware variant corrected 37 predictions and introduced 41 new errors relative to the baseline. A four-slice difference does not establish a reliable ranking. Keep BrTCMI separate for now. Its value for generalization to a different site remains an open question.

The Kaggle-only model confused glioma and meningioma in 199 of 347 mistakes. It correctly classified 111 of 186 SARTAJ/untraced images (59.68%) compared with 2,058 of 2,300 Figshare images (89.48%). Source and class are correlated, so this difference does not isolate a cause. On 2,919 validation images, reaching 95% would require at least 2,774 correct predictions, a net gain of 202. Correcting every glioma–meningioma swap alone would still fall short.

For the next experiment, start a fresh ImageNet backbone in every fold and compare fine-tuning against the frozen baseline. Test a second classifier trained only on glioma and meningioma within each training fold, with a prespecified rule for combining its scores. Report per-source recall and missed tumor counts alongside accuracy. Choose settings inside training folds. Freeze the method before evaluating any reserved test images. Seek verified patient mappings and a separate patient-level test cohort before claiming 95% on unseen patients.

## Reproduce locally

Start with the [GPU environment and Kaggle inputs](TRAINING_SETUP.md). Run in PowerShell from the project root. The download step fetches Mendeley release packages and the published study archive. It reads only the study CSV and never executes third-party notebooks, code or weights. Allow several GB for local inputs and intermediate files under `prepared/sources`.

~~~powershell
.\venv\Scripts\python -m training.audit_sources --download
.\venv\Scripts\python -m training.grouped_pilot
wsl.exe -d Ubuntu --exec bash training/gpu.sh training.pilot_features
.\venv\Scripts\python -m training.compare_sources
.\venv\Scripts\python -m unittest discover -s tests -p test_grouped_pilot.py -v
~~~

The first command accepts already downloaded archives. Omit `--download` for an offline rerun. The comparison produces [five-fold results](../results/grouped-pilot/comparison.json). The historical models and dashboard remain unchanged.
