# Higher-resolution attention and deeper fine-tuning

## Results

The primary 320 px ensemble scored **94.21%**. The best secondary comparison combined 224 and 320 px predictions and reached **94.69%**, ten correct predictions short of 95%. Both figures measure grouped development validation. The 224 + 320 px model is a candidate for independent evaluation.

| Ensemble | Correct / 2,919 | Accuracy | Macro F1 | Tumor labeled no tumor | Glioma–meningioma swaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous 224 px | 2,743 | 93.97% | 93.94% | 16 | 94 |
| 320 px frozen | 2,750 | 94.21% | 94.12% | 17 | 83 |
| 320 px tuned | 2,750 | 94.21% | 94.12% | 17 | 83 |
| 224 + frozen 320 px | 2,763 | 94.66% | 94.61% | 14 | 80 |
| 224 + tuned 320 px | 2,764 | **94.69%** | **94.65%** | 14 | 80 |

![Frozen and fine-tuned validation results](../results/final-regions/comparison.png)

**Effect of fine-tuning.** On the 320 px ensemble it corrected six errors and introduced six (paired change 0.00 percentage points, 95% interval −0.23 to +0.24). The two-resolution blend gained one correct prediction from fine-tuning. The largest observed benefit came from combining the resolutions.

**Change from the previous benchmark.** The tuned two-resolution blend corrected 34 errors and introduced 13. Its net gain was 21 correct predictions (+0.72 percentage points, paired interval +0.26 to +1.22). Among the 82 historical glioma–meningioma errors, it correctly classified 43, up from 37. The SARTAJ/untraced subset remained challenging with 147 of 186 correct compared with 2,202 of 2,300 for Figshare and 415 of 433 for Br35H. These sources have different class compositions.

**Attention check.** The fine-tuned ensemble's peak cell overlapped a mask in 2,149 of the 2,295 annotated validation cases. The peak cell's center fell inside the mask in 1,505. These are coarse attention checks and cannot establish tumor boundaries. See the [paired measurements and confusion matrices](../results/final-regions/report.json).

## Design

Compare the [previous 224 px ensemble](REGIONS.md) with the same three ImageNet backbones at 320 px. Keep all 2,919 development slices, 594 linked groups and five grouped validation folds fixed. A slice only receives predictions from models trained without its entire group. Incomplete patient metadata and repeated development experiments limit what these results establish. Both designated test sets remain reserved.

**Images and supervision.** Use the original-scan, uncropped 320 × 320 inputs from the [Phase 7 resolution experiment](PHASE7.md), with grayscale conversion, intensity normalization at the 99.5th percentile and aspect-preserving padding. Recompute 10 × 10 area targets directly from the aligned Figshare source annotations. Check that each slice has the same total mask fraction as its previous 7 × 7 target. The 2,295 accepted annotations are available for supervision when their group belongs to training. The other 624 images contribute classification loss only. A held-out image needs no mask for prediction.

**First stage.** Cache original and horizontal mirror views of the frozen ImageNet network. The spatial branch now distributes attention across 100 cells instead of 49. The global branch uses the pooled final features. Learn the attention and classifier layers for 16 epochs with batch size 96, AdamW, a cosine learning rate starting at 0.0015, inverse class-frequency weights raised to 0.35 and mask-loss multiplier 0.35. Save this stage separately. Compared with the earlier 224 px model, the input processing and batch size also changed. The resulting difference cannot be attributed to resolution alone.

**Second stage.** Continue the trained head and enable gradients through the deep layers of the global branch for three more epochs, with a fresh AdamW optimizer and batch size 32. The cached spatial input stays fixed and its attention projection continues to learn. Keep batch normalization statistics and affine weights frozen. Run the tail in inference mode to disable stochastic depth while retaining gradients. Each fold starts with a reset head, ImageNet tail and independent optimizer state. This comparison measures the full second stage including the extra epochs.

| Backbone | Frozen feature tap | First trainable layer in the deep stage | Initial fine-tuning rate |
| --- | --- | --- | ---: |
| DenseNet121 | `pool4_pool` | `conv5_block9_1_conv` | 0.000025 |
| EfficientNetV2-B0 | `block6a_project_bn` | `block6e_expand_conv` | 0.000015 |
| ConvNeXt-Tiny | `convnext_tiny_downsampling_block_2` | `convnext_tiny_stage_3_block_1_depthwise_conv` | 0.000006 |

**Evaluation.** Average original and mirrored logits before softmax. The primary result averages the three fine-tuned 320 px class probabilities equally. The first-stage ensemble uses the same averaging rule. Two secondary comparisons average each 320 px ensemble equally with the previous 224 px ensemble. No blend weights are tuned on validation predictions. The [training plan](../results/final-regions/recipe.json) fixes these choices. Paired 95% intervals resample linked groups 5,000 times while keeping predictions fixed. They exclude training and model-selection uncertainty.

**Verification.** Check changes in a trainable backbone kernel for each fold. Reload each first-stage head and compare logits and attention on 24 rows. Reload the tuned head and tail and recompute predictions from 12 held-out input images per fold using the ImageNet prefix. Confirm agreement of predicted classes and bound numerical differences between cached-feature and full-image paths. Check all input digests, fold indices, saved scores, attention sums and checkpoint hashes before reporting.

## Reproduction

Run after the [region experiment](REGIONS.md#reproduction) and the [320 px preprocessing experiment](PHASE7.md#reproduction). Use the same Windows environment for data preparation and reporting and the WSL TensorFlow GPU environment for model fitting. Run from the repository root.

~~~powershell
.\venv\Scripts\python -m training.final_data
if ($LASTEXITCODE) { throw "Input verification failed" }
foreach ($stage in 'training.final_features','training.final_train') {
    foreach ($name in 'densenet121','efficientnet_v2_b0','convnext_tiny') {
        wsl.exe -d Ubuntu --exec env TF_GPU_ALLOCATOR=cuda_malloc_async bash training/gpu.sh $stage $name
        if ($LASTEXITCODE) { throw "Failed $stage for $name" }
    }
}
.\venv\Scripts\python -m training.final_report
if ($LASTEXITCODE) { throw "Evaluation failed" }
.\venv\Scripts\python -m training.plot_final
.\venv\Scripts\python -m unittest tests.test_final_regions -v
~~~

A rerun verifies the existing caches and completed folds before skipping them. Local model components live under `weights/final-regions/<backbone>/<fold>/`. Each fold uses the corresponding ImageNet prefix, saved `tail.weights.h5` and `head.weights.h5` for the tuned path. The first-stage path uses the original ImageNet tail and `frozen.weights.h5`. The files are fold-specific research checkpoints. The dashboard remains unchanged. Individual predictions and image paths stay in `prepared/final-regions/review.csv` outside Git.
