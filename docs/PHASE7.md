# Phase 7 · Glioma and meningioma error analysis

## Results

Adding RadImageNet to Phase 5 produced the highest observed grouped validation accuracy, **90.72%**. It corrected 21 errors and introduced 17. The change was +0.14 percentage points with a 95% paired group bootstrap interval of −0.29 to +0.58. This is too uncertain to establish an improvement. The new ensemble correctly classified one of the 82 shared errors and increased tumor slices labeled no tumor from 19 to 21. Keep Phase 5 as the research reference. No dashboard model was changed.

| Configuration | Correct / 2,919 | Accuracy | Macro F1 | Tumor labeled no tumor | Shared errors corrected / 82 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ImageNet control | 2,549 | 87.32% | 87.50% | 36 | 9 |
| Border crop only | 2,531 | 86.71% | 86.92% | 29 | 13 |
| CLAHE only | 2,548 | 87.29% | 87.29% | 36 | 14 |
| 320 px only | 2,557 | 87.60% | 87.74% | 30 | 10 |
| RadImageNet | 2,450 | 83.93% | 83.93% | 64 | 22 |
| Phase 5 ensemble | 2,644 | 90.58% | 90.80% | 19 | 0 |
| Phase 5 + RadImageNet | 2,648 | 90.72% | 90.88% | 21 | 1 |

![Accuracy, paired intervals and shared errors corrected](../results/phase7/comparison.png)

Higher resolution corrected 114 control errors and introduced 106. Its advantage of eight images is uncertain (−1.09 to +1.70 percentage points). Cropping and local contrast produced no overall gain. The medical model got 9 glioma and 13 meningioma cases right among the 82, but it lost 99 correct predictions overall compared with the control. The [full report](../results/phase7/report.json) gives confusion matrices and changes by fold and source.

Reaching 95% on these folds would require 2,774 correct predictions, 126 more than the new ensemble. Next, evaluate whether tumor-region supervision helps on the linked training scans. Validation predictions must use only information available at inference. A fresh patient-separated assessment is still needed before drawing conclusions about generalization.

## Which 82 scans?

All three Phase 5 models missed the dataset label on 141 slices. On **82** of those slices the ensemble interchanged glioma and meningioma. This subset accounts for about half of the 163 such swaps made by the ensemble. It contains 57 glioma and 25 meningioma slices. All three models chose the same wrong label on 71 of the 82. The mean softmax score for the wrong class reached 90% on 36 slices, so a high score alone did not flag many of the errors.

| Image source | Glioma labeled meningioma | Meningioma labeled glioma | Combined |
| --- | ---: | ---: | ---: |
| Figshare | 47 / 1,085 | 16 / 546 | 63 / 1,631 (3.86%) |
| SARTAJ / untraced | 10 / 52 | 9 / 104 | 19 / 156 (12.18%) |

These are shared swaps divided by **all development slices of that class and source**. Source, acquisition and class mix are associated, so this table cannot explain the difference on its own.

The [case audit](../results/phase7/audit.json) matched all 82 file paths, checksums and labels to the [study manifest](https://doi.org/10.5281/zenodo.25648842). In the accompanying Figshare index all 63 linked class and patient entries agreed. The other 19 have no Figshare link. This checks record consistency only. No clinical review or relabeling took place. Only one of the 82 had a prior crop warning.

There were **44 linked groups**. Thirteen groups accounted for 51 of the 82 errors. For 55 of the errors the ensemble correctly classified another slice from the same group with the same label. This motivates a future comparison of slice and patient-level prediction where trustworthy study identifiers are available. Groups include duplicates and inferred links, so their count cannot establish the number of unique patients.

## Experimental design

Each run uses the 2,919 development slices, 594 groups and five folds from [Phase 5](ENSEMBLE.md). No development group spans training and validation within a fold. The 82 cases receive no extra sampling or label changes. Repeated experiments on these folds make their results exploratory. Both reserved test sets stay untouched. Patient identity is incomplete.

For a controlled comparison all four ImageNet DenseNet121 runs start with the original verified JPEGs. They use the same grayscale conversion, orientation correction, scaling by each image's 99.5th percentile, aspect-preserving bicubic resize and black padding.

| Condition | Change from 224 × 224 control |
| --- | --- |
| Crop | Trim dark borders only, capped at 12% per side with a 3.5% margin. Changes 2,231 slices. |
| CLAHE | Blend 35% local contrast enhancement with 65% normalized intensity, preserving black pixels. Clip limit 1.5 and 8 × 8 tiles. |
| Resolution | Resize directly from the source to 320 × 320. |
| RadImageNet | Keep the control images and use the medical checkpoint with its associated input normalization. |

The medical arm loads [BMEII-AI's RadImageNet DenseNet121](https://github.com/BMEII-AI/RadImageNet) using the Keras weights loader. The [authors' TensorFlow example](https://github.com/BMEII-AI/RadImageNet/blob/main/acl/acl_train.py) applies Caffe preprocessing followed by scaling by 1/255. ImageNet runs use the standard Keras DenseNet normalization. The medical comparison measures the checkpoint together with this normalization. The published ZIP and selected HDF5 file are pinned by SHA-256 in `training/phase7_weights.py`. No other archive member is loaded.

Each GPU run caches three views per slice through `conv5_block12_concat` with fixed pretrained weights. Views are original, mirrored and a seeded geometric and intensity augmentation. The four-class head trains for ten epochs (AdamW, learning rate 0.003, batch 128). The final four dense blocks within the last stage and the head then train for five epochs (0.00007, batch 48). Batch normalization stays frozen. Every fold starts from the same initial weights with reset optimizers and inverse square-root class weights derived from its training rows. Held-out predictions average original and mirrored logits before softmax. For each fold we reload the saved network and check 24 labels against predictions from cached features.

The primary ensemble adds RadImageNet to the three Phase 5 backbones using equal probabilities. No weights were tuned on these predictions. Paired changes compare each single model with the Phase 7 control and the new ensemble with Phase 5. Intervals resample linked groups 5,000 times with fixed predictions. They exclude variation from retraining or selecting experiments.

## Reproduction

Start with the [Phase 6 prerequisites](PHASE6.md#reproduction) and its local review CSV. The model archive download is approximately 1.82 GB. Run from the repository root.

~~~powershell
.\venv\Scripts\python -m training.phase7_data
.\venv\Scripts\python -m training.phase7_audit
.\venv\Scripts\python -m training.phase7_weights
foreach ($condition in 'control','crop','clahe','resolution','rad') {
    if ($condition -eq 'resolution') {
        wsl.exe -d Ubuntu --exec env TF_GPU_ALLOCATOR=cuda_malloc_async bash training/gpu.sh training.phase7_train $condition
    } else {
        wsl.exe -d Ubuntu --exec bash training/gpu.sh training.phase7_train $condition
    }
    if ($LASTEXITCODE) { throw "Training failed for $condition" }
}
.\venv\Scripts\python -m training.phase7_report
.\venv\Scripts\python -m training.plot_phase7
.\venv\Scripts\python -m unittest tests.test_phase7 -v
~~~

The first 320 px run exceeded GPU memory during checkpoint verification. We restarted that condition using the CUDA asynchronous allocator and verified the same 24 images in pairs. Training batch sizes stayed fixed.

Skip input preparation if the verified cache exists. Restart training by repeating the command for an incomplete condition. The trainer verifies completed local fold artifacts before skipping them. Inputs and case-level CSVs are under `prepared/phase7`. The checkpoint and fold predictions are under `weights/phase7`. Both directories are ignored by Git.
