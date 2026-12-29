# Phase 7 · Region supervision and ensemble weights

## Results

The equal-weight region ensemble scored **93.97%** across 2,919 development slices, a gain of **3.25 percentage points** over the prior DenseNet121, EfficientNetV2-B0, ConvNeXt-Tiny and RadImageNet ensemble. It corrected 138 previous errors and introduced 43 (net +95). Its paired group bootstrap interval for the gain was +1.77 to +4.86 percentage points. The original comparison combining the prior ensemble with the learned region ensemble reached 92.29%. The higher 93.97% result is a secondary comparison selected on validation performance.

| Configuration | Correct | Accuracy | Macro F1 | Corrected / 82 | Tumor labeled no tumor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous ensemble | 2,648 | 90.72% | 90.88% | 1 | 21 |
| DenseNet121 without mask loss | 2,658 | 91.06% | 91.00% | 30 | 27 |
| DenseNet121 with mask loss | 2,701 | 92.53% | 92.40% | 38 | 25 |
| EfficientNetV2-B0 with mask loss | 2,689 | 92.12% | 91.98% | 30 | 25 |
| ConvNeXt-Tiny with mask loss | 2,697 | 92.39% | 92.37% | 42 | 17 |
| Region models, equal weights | 2,743 | **93.97%** | **93.94%** | 37 | 16 |
| Region models, learned weights | 2,740 | 93.87% | 93.85% | 36 | **14** |
| Previous + equal regions | 2,693 | 92.26% | 92.30% | 3 | 18 |
| Previous + learned regions | 2,694 | 92.29% | 92.33% | 3 | 18 |

![Model accuracy and changes in errors](../results/regions/comparison.png)

**Effect of supervision.** In the matched DenseNet121 comparison the spatial loss corrected 90 errors and introduced 47. Accuracy rose by 1.47 percentage points (95% interval +0.57 to +2.44). The center of the highest-attention cell fell inside the source mask on 1,107 of 2,295 held-out annotated slices, up from 606 without mask loss.

**Effect of weighting.** Average learned shares were 27.58% DenseNet121, 33.77% EfficientNetV2-B0 and 38.64% ConvNeXt-Tiny. Weighting corrected six equal-weight errors and introduced nine. The difference of −0.10 percentage points (95% interval −0.39 to +0.17) gives no clear evidence of higher accuracy. The learned weights reduced tumor slices predicted as no tumor by two and increased no-tumor slices predicted as tumor by two. For the learned mixture, 2,169 peak cells overlapped an annotation, while only 1,160 peak cell centers landed inside it. A coarse grid cell can touch a mask without locating its center accurately.

**Next decision.** For an accuracy-first benchmark, keep equal weighting as the candidate for independent evaluation. It still swapped glioma and meningioma on 94 slices, down from 160. The SARTAJ/untraced subset had 145 correct out of 186 (77.96%) versus 2,182 out of 2,300 (94.87%) for Figshare. Image source and class composition are linked. Reaching 95% on these validation folds would require 2,774 correct predictions, another 31. A patient-separated assessment is needed before drawing conclusions about unseen patients. See the [paired results and confusion matrices](../results/regions/report.json).

## What the model sees

The classifier takes the same 224 × 224 MRI slice as the [Phase 5 ensemble](ENSEMBLE.md). It uses the original and mirrored views of each scan. Each of the three frozen ImageNet backbones provides a 7 × 7 feature grid and a global feature vector. Only the new attention and classification layers train on the GPU. Each prediction uses image features alone. No patient identifier, tumor mask, bounding box or source label enters the forward pass.

The attention network projects each grid location to 128 channels and learns a spatial softmax over 49 cells. The classifier combines the attention-weighted feature vector, the 49 attention values and a projection of the global features. This allows the classifier to use both local detail and global context. The maps have coarse spatial resolution and cannot establish tumor boundaries.

## Matching the annotations

We used the tumor masks in [Jun Cheng's Figshare collection, version 8](https://doi.org/10.6084/m9.figshare.1512427.v8). The source archives contain more scans than this experiment uses. Only source records linked to our 2,919 development slices are decoded. The [study manifest](https://doi.org/10.5281/zenodo.25648842) links 2,300 development scans to Figshare. The loader checks archive digests, the development inventory, the source label and the patient record.

For each linked slice, the loader compares 96 × 96 intensity thumbnails under eight rotations and reflections. It accepts a normalized correlation of at least 0.98 with a gap of at least 0.01 to the next orientation. The same transformation is applied to the source annotation. The [alignment report](../results/regions/masks.json) records 657 identity matches, 1,638 horizontal reflections and five ambiguous matches excluded from localization. The accepted masks cover 1,081 glioma, 546 meningioma and 668 pituitary slices. The remaining 624 images still train the four-class predictor. They contribute zero localization loss.

Mask area per grid cell is normalized to a distribution over cells. The auxiliary cross-entropy teaches attention to place mass inside the annotated tumor region. The mirrored view receives a mirrored training target. The spatial loss uses only accepted masks in the training batch. Outer validation masks are reserved for the separate localization check after prediction.

## Training and evaluation

- Reuse the same five folds and 594 linked groups as [Phase 7 steps 1–3](PHASE7.md). Every model resets its parameters and optimizer for each fit. Neither designated test set is evaluated. Patient identifiers are incomplete, and the development folds have informed multiple design choices.
- Train for 16 epochs with AdamW, batch size 128, cosine learning rate decay from 0.0015, dropout and class weights proportional to the training frequency raised to −0.35. Add 0.35 times the localization loss to the classification loss. Average original and mirrored logits, then apply softmax. Reverse the mirror transformation before averaging attention.
- Train five outer models per backbone. Save their heads and compare both scores and attention on 24 validation images per checkpoint after clearing and reloading the weights. As a separate check, use the same DenseNet121 architecture and training schedule with the mask loss disabled. This comparison was added after observing the first DenseNet121 results.
- Train ten additional models per backbone, each excluding a different pair of folds. For outer fold A and inner fold B, use the model trained without either A or B to predict B. Repeat across all four choices of B. A single pair model can serve both directions. This yields predictions for weight fitting on every outer training group without using outer validation labels or fitting an inner model on the groups it scores.
- Minimize multiclass log loss on these inner predictions plus 0.01 times squared distance to uniform weights. Each weight is nonnegative and the three sum to one. Apply the learned weights to the three outer models' probabilities. Compare against equal weights. Each outer fold gets independently learned weights. The average of the weights is descriptive.
- The predeclared primary blend assigns 75% to the earlier four-model ensemble and 25% to the learned region ensemble. This fixed split keeps the prior ensemble dominant while testing the contribution of region models. The region-only ensembles are also reported separately. No blend share was optimized on the held-out predictions.
- Paired 95% intervals use 5,000 bootstrap resamples of linked groups, with predictions fixed. They omit retraining and selection uncertainty. The 82 previously shared errors are a selected subset, so their recovery rate cannot estimate accuracy on new data.

## Reproduction

Keep the Phase 5 feature caches, the Phase 7 RadImageNet predictions and the underlying [grouped benchmark](DATASET_PILOT.md) available locally. Use the Windows environment with `requirements.txt` for annotation processing and evaluation and the project's WSL environment for GPU fitting.

~~~powershell
.\venv\Scripts\python -m training.region_sources
.\venv\Scripts\python -m training.region_masks
foreach ($name in 'densenet121','efficientnet_v2_b0','convnext_tiny','dense_without_masks') {
    wsl.exe -d Ubuntu --exec bash training/gpu.sh training.region_train $name
    if ($LASTEXITCODE) { throw "Training failed for $name" }
}
.\venv\Scripts\python -m training.region_report
.\venv\Scripts\python -m training.plot_regions
.\venv\Scripts\python -m unittest tests.test_regions -v
~~~

The trainer checks the recipe and digests before reusing a finished local split. The public `results/regions` directory contains aggregate measurements. The ignored `weights/regions` directory holds head checkpoints and per-image scores. The ignored `prepared/regions` directory holds the source ZIPs, alignment targets, `review_after.csv` for the 82 cases and `attention.png` for the first annotated slice in each fold. No dashboard model is replaced.
