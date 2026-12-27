# Phase 5 · EfficientNetV2-B0, ConvNeXt-Tiny and ensemble learning

## Results

The three-model average correctly classified **2,644 of 2,919 validation slices**. It improved on the previous DenseNet121 + specialist reference in four of five folds. The net change was 54 additional correct predictions (92 corrected, 38 newly wrong), or **+1.85 percentage points**. The 95% paired group bootstrap interval was +0.75 to +3.06 points.

| Method | Accuracy | Macro F1 | Tumors predicted as no tumor | Glioma–meningioma swaps |
| --- | ---: | ---: | ---: | ---: |
| DenseNet121 + specialist, previous reference | 88.73% | 88.89% | 26 | 184 |
| DenseNet121 | 88.22% | 88.41% | 26 | 199 |
| EfficientNetV2-B0 | 89.00% | 89.17% | 22 | 179 |
| ConvNeXt-Tiny | 87.91% | 88.15% | 26 | 221 |
| EfficientNetV2-B0 + ConvNeXt-Tiny | 90.10% | 90.26% | 20 | 170 |
| **Three-model average** | **90.58%** | **90.80%** | **19** | **163** |
| Three-model average + specialist | 90.07% | 90.37% | 19 | 178 |

Adding the specialist to the ensemble corrected 14 predictions and introduced 29 errors. Keep the three-model average as the development reference. See the [comparison chart](../results/phase5/ensemble/comparison.png) and [full report](../results/phase5/ensemble/report.json).

Of the 275 remaining errors, 163 were glioma–meningioma swaps. Recall was 89.62% for glioma, 86.15% for meningioma, 93.53% for no tumor and 94.42% for pituitary. Source performance was uneven, with only 130 of 186 SARTAJ/untraced slices correctly classified. Source and class are correlated. These counts cannot isolate a cause.

Reaching 95% on these validation rows requires 2,774 correct predictions, 130 more than the current ensemble. All three backbones individually missed the same 141 slices. Even a perfect selector limited to choosing among their top predictions would reach only 2,778 of 2,919. This bound applies to top-class selection alone. Prioritize reviewing shared errors and obtaining independently labeled examples from underrepresented sources before further changes to voting weights.

## Design

Use the [previous grouped experiment](PHASE5.md) as the reference. Keep its 2,919 Kaggle development slices, 594 connected groups and five validation folds. Match the manifest hash, class order and exact row indices of each model before combining scores. Each image contributes a prediction from a model trained without that fold. Members from different folds never vote on the same image. Both designated test partitions stay reserved.

The grouping uses available patient links and detected copies. Some patients cannot be identified, and previous development work used overlapping images in other partitions. This experiment cannot estimate performance on an independent hospital cohort.

### Training

Both networks start with Keras ImageNet weights. After the same image normalization as DenseNet121, pass three copies of the grayscale channel scaled to 0–255 to each network's built-in preprocessing. Cache the original, mirror and two training augmentations using frozen layers. The classifier and upper layers return to their initial weights before each fold. Reset AdamW state and use the same training rows, inverse square-root class weights and fixed schedule across folds.

| Parameter | EfficientNetV2-B0 | ConvNeXt-Tiny |
| --- | --- | --- |
| Last frozen layer | `block6a_project_bn` | `convnext_tiny_downsampling_block_2` |
| Classifier | Global pooling, 30% dropout, four logits | Global pooling and layer normalization, 30% dropout, four logits |
| Classifier training | 10 epochs, batch 128, LR 0.003 | 10 epochs, batch 128, LR 0.003 |
| Fine-tuning | 6 epochs, batch 48, LR 0.00007 | 6 epochs, batch 48, LR 0.00002 |

Batch normalization stays frozen. The mixed-precision training code checks GPU execution and finite losses. ConvNeXt uses native depthwise convolution for its one-channel groups. The kernel dimensions are transposed with the original coefficients unchanged. The verification command checks the parameter count and compares pretrained feature vectors on two deterministic synthetic inputs before training. On the RTX 2050 both cosine similarities exceeded 0.99999.

### Voting rules

Each model averages the logits from a normalized slice and its horizontal mirror. The main comparison gives equal weight to the four-class softmax vectors from DenseNet121, EfficientNetV2-B0 and ConvNeXt-Tiny. Highest average score wins. The method uses no learned ensemble weights and no extra calibration. Softmax scores are uncalibrated.

Two additional comparisons measure the effect of averaging just the new networks and the effect of the previous binary specialist on the three-model average. Only when the three-model winner is glioma or meningioma, renormalize the two subtype scores to sum to one and blend with the specialist's binary softmax (60% ensemble, 40% specialist). The specialist cannot change a pituitary or no-tumor winner. The historical DenseNet121 + specialist reference retains its original logit rule, verified against its recorded confusion matrix.

All paired changes are measured in percentage points against the same previous predictions. The 95% bootstrap intervals resample connected groups 5,000 times. This measures variation across groups while holding model predictions fixed. It omits refitting uncertainty and shared training data between folds.

## Reproduction

Complete the [grouped DenseNet121 workflow](PHASE5.md#reproduction) first. Keep the original fold checkpoints and scores in place. Run these commands from the project root in PowerShell with the existing WSL GPU environment. Keras downloads missing ImageNet weights on first use.

~~~powershell
wsl.exe -d Ubuntu --exec bash training/gpu.sh training.ensemble_models verify
if ($LASTEXITCODE) { throw "ConvNeXt verification failed" }
foreach ($name in @("efficientnet_v2_b0", "convnext_tiny")) {
    if (!(Test-Path "prepared/phase5/$name/ready.json")) {
        wsl.exe -d Ubuntu --exec bash training/gpu.sh training.ensemble_models $name
        if ($LASTEXITCODE) { throw "Cache failed for $name" }
    }
    wsl.exe -d Ubuntu --exec bash training/gpu.sh training.ensemble_train $name
    if ($LASTEXITCODE) { throw "Training failed for $name" }
    wsl.exe -d Ubuntu --exec bash training/gpu.sh training.check_ensemble $name
    if ($LASTEXITCODE) { throw "Reload check failed for $name" }
}
wsl.exe -d Ubuntu --exec bash training/gpu.sh training.ensemble_report
if ($LASTEXITCODE) { throw "Ensemble scoring failed" }
.\venv\Scripts\python -m training.plot_ensemble
.\venv\Scripts\python -m unittest discover -s tests -p test_ensemble.py -v
~~~

The local `weights/phase5/ensemble/<backbone>/fold-<index>/tuned.weights.h5` files contain the trainable portion of each model, including its classifier. To reconstruct a full network, use `training.ensemble_models.network` with the matching ImageNet prefix and load the fold weights into `tune` as in `training.check_ensemble`. It shares the upper layers with `full`. The reload check repeats predictions for the first 24 held-out rows per fold directly from packed images. The aggregate report uses all predictions. No website model is changed.
