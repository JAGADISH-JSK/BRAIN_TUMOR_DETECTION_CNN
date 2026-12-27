# Phase 5 · Grouped DenseNet121 fine-tuning and subtype classification

## Evaluation question

Does fine-tuning DenseNet121 on the Kaggle development folds improve on the frozen ImageNet feature SVM? Does a glioma–meningioma classifier improve that network further? These are paired comparisons on a development set. They cannot establish 95% test accuracy or performance on new patients.

## Protocol

1. **Grouping.** Rebuild the [pilot grouping](DATASET_PILOT.md) from the original Kaggle inventory and the published [Zenodo manifest](https://doi.org/10.5281/zenodo.25648842). Verify both the packed data and row manifest by SHA-256. Match the pilot labels and fold assignments exactly. The five folds contain 2,919 Kaggle development slices in 594 linked groups. Available patient IDs, copy groups and near-duplicates stay together. Missing patient IDs limit this guarantee. Exclude BrTCMI and the published grouped Kaggle test partition from fitting and scoring.
2. **Input processing.** Use 224 × 224 padded RGB inputs. Convert to grayscale, normalize by an approximate per-image 99.5th percentile, clip, replicate to three channels and apply Keras DenseNet preprocessing. Cache the original, a horizontal mirror and two seeded augmented views. Both augmented views vary rotation, scale, translation, mirror, gamma, intensity, blur and noise. One first applies mild unsharp masking using a 9 × 9 average filter and strength 0.45. Each slice stays in one fold across all views.
3. **Four-class GPU training.** Use a fixed ImageNet DenseNet121 prefix through `pool4_pool`. Cache its activations once. Fit a 30% dropout linear head on pooled ImageNet features for ten epochs, batch size 128 and learning rate 0.003. Fine-tune the head and last dense block for six epochs at 0.00007 with batch size 48. Batch normalization stays frozen. Loss is sparse softmax cross-entropy. AdamW uses weight decay 0.0001 and gradient clipping at norm 1. All training uses inverse square-root class frequency weights scaled to mean one on that fold's training examples.
4. **Binary specialist.** Select only glioma and meningioma rows from each training fold. Use the spatial mean and standard deviation of the frozen prefix plus the original ImageNet pooled output. Concatenate the 2,048 features, apply a nonnegative square root and L2 normalization, then multiply by 32. Fit a separate 256-unit GELU classifier with 25% input and 40% hidden dropout for 14 epochs at 0.001 with batch size 64. This classifier needs the original frozen ImageNet features, even when the primary model has been fine-tuned.

Model weights and optimizer state are restored to their initial values between folds. The schedule and fusion rule are fixed before the first fold is scored. The [recipe](../results/phase5/recipe.json) records the hyperparameters. All validation predictions use the mean logits of the unaltered and mirrored views. When the primary winner is glioma or meningioma, the final class is whichever of these two has the higher combined logit (60% primary, 40% specialist). All other predictions stay unchanged. These raw logits are uncalibrated, and their scales may differ between models.

## Interpreting the results

| Method | Correct | Accuracy | Macro F1 | Glioma–meningioma swaps | Tumors predicted as no tumor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen features + SVM | 2,572 | 88.11% | 88.34% | 199 | 39 |
| Fine-tuned DenseNet121 | 2,575 | 88.22% | 88.41% | 199 | 26 |
| DenseNet121 + specialist | 2,590 | 88.73% | 88.89% | 184 | 26 |

The specialist corrected 20 errors and introduced five compared with the fine-tuned model. Its net gain was 15 slices across five folds, improving accuracy in each. The combined model corrected 114 original baseline errors and introduced 96. Compared with the baseline, glioma recall increased from 84.61% to 88.04%. Recall fell for meningioma (84.62% to 83.69%), no tumor (93.07% to 91.69%) and pituitary (93.99% to 92.70%). See the [fold and class comparison](../results/phase5/comparison.png).

The combined accuracy change was +0.62 percentage points versus the baseline, with a 95% grouped bootstrap interval of −0.77 to +2.04 points. A consistent gain over the baseline is uncertain. For the specialist versus fine-tuning alone, the change was +0.51 points with an interval of +0.19 to +0.88. The combined model got 120 of 186 SARTAJ/untraced slices correct (64.52%). Further development should examine source differences and subtype confusion while keeping the reserved partitions separate.

The [report](../results/phase5/report.json) counts every development slice once. Confusion matrix rows represent dataset labels and columns represent predictions in the order glioma, meningioma, no tumor and pituitary. The specialist can change subtype errors but cannot recover a tumor that the main model classified as no tumor. Report such errors separately.

The percentage-point intervals use 5,000 paired bootstrap resamples of the 594 linked groups, keeping the predictions fixed. They describe variation in observed groups. They omit model refitting, dependence from shared training folds and uncertainty in the inferred groups. The 86.18% historical result used a different split with likely patient overlap. Use the 88.11% grouped baseline for this comparison.

## Reproduction

First complete the [grouped pilot](DATASET_PILOT.md#reproduce-locally). From PowerShell in the project root, use a fresh Phase 5 output location for a new run. The default paths protect an existing cache and skip completed folds.

~~~powershell
foreach ($step in @("training.phase5_data", "training.phase5", "training.phase5_report", "training.check_phase5")) {
    wsl.exe -d Ubuntu --exec bash training/gpu.sh $step
    if ($LASTEXITCODE) { throw "Failed at $step" }
}
.\venv\Scripts\python -m training.plot_phase5
.\venv\Scripts\python -m unittest discover -s tests -p test_phase5.py -v
~~~

After an interruption with an intact feature cache, start at `training.phase5`. Store features under `prepared/phase5` and model files under `weights/phase5/fold-0` through `fold-4`. The two Keras files in each directory are research checkpoints. Reproducing inference requires the preprocessing, original ImageNet feature extractor for the specialist and routing described above. The [reload check](../training/check_phase5.py) verifies labels for the first 12 validation slices of every fold directly from packed images. No production model is selected or deployed in this experiment.
