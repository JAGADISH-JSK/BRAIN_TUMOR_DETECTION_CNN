# GPU and dataset guide

Use PowerShell from the repository root. The Windows dashboard and the WSL2 training environment have separate artifacts. Sections 1 and 2 check the GPU and prepare inputs. Section 4 trains and evaluates the new models.

## 1. GPU environment

The training interpreter lives in Ubuntu WSL2 under `~/.venvs/neurolens-gpu`. The launcher sets CUDA library paths, memory growth, and CPU thread limits for its own process. It uses the NVIDIA driver already exposed by Windows. No system CUDA toolkit or driver replacement is required for this setup.

Run the check below on this machine. The first run with `--imagenet` needs network access for any missing official Keras weights. The local MRI inputs are never uploaded.

~~~powershell
wsl.exe -d Ubuntu --exec bash training/gpu.sh training.check_gpu --backbone all --imagenet --batch-size 4
~~~

The check requires a real GPU matrix multiplication and a finite convolution gradient for each backbone. It runs a batch of training slices through a temporary four-output head, without optimizer steps or checkpoint writes. Use `--backbone efficientnet_b0` for a shorter check. Omitting `--imagenet` uses random weights. A successful batch of four does not establish the maximum batch size for full fine-tuning.

On a new machine with Ubuntu 24.04 WSL2, Python 3.12, venv support, and NVIDIA GPU passthrough, first run the following commands.

~~~powershell
wsl.exe -d Ubuntu --exec nvidia-smi
wsl.exe -d Ubuntu --exec bash training/gpu.sh setup
~~~

For installation background see [TensorFlow's WSL2 instructions](https://www.tensorflow.org/install/pip). Keep the GPU environment separate from the Windows web server and run one model at a time on the 4 GB GPU.

## 2. Dataset for GPU training

The training loader and GPU check default to **prepared/kaggle-v2**. The source is [Brain Tumor MRI Dataset, version 2](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2) by Masoud Nickparvar, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local copy has been filtered, resized, padded, and split for research. See the [source comparison](../results/kaggle-v2-comparison.json) for counts and checksums.

The downloaded ZIP and metadata are in `prepared/kaggle/`. The extracted Kaggle tree is `prepared/kaggle/v2/`. The previous image folders under `data/` and the old `prepared/mri-v1/` build were retired after verifying all 7,013 original files had identical Kaggle copies and all four prepared binaries matched. This release does not add an independent evaluation cohort.

To verify the prepared inputs and run the tests, use the following commands in the Windows project root.

~~~powershell
.\venv\Scripts\python -m training.prepare --verify --output prepared/kaggle-v2
.\venv\Scripts\python -m unittest discover -s tests -p test_preparation.py -v
.\venv\Scripts\python -m unittest discover -s tests -p test_kaggle_v2.py -v
~~~

To reproduce the download on a fresh checkout, use the following commands. If the ZIP and metadata are already available, run just the final command. It checks the pinned archive and builds or verifies the versioned inputs. Without an original local reference it preserves the earlier comparison. With a reference in `data/` it also compares file hashes and writes `prepared/kaggle/differences.csv`. A changed Kaggle release or source mismatch requires review.

~~~powershell
New-Item -ItemType Directory -Force prepared/kaggle
curl.exe -fLsS "https://api.kaggle.com/v1/datasets/view/masoudnickparvar/brain-tumor-mri-dataset" -o prepared/kaggle/metadata.json
curl.exe -fLsS "https://api.kaggle.com/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset?datasetVersionNumber=2" -o prepared/kaggle/brain-tumor-mri-v2.zip
.\venv\Scripts\python -m training.kaggle_v2
~~~

For another dataset, pass explicit `--data-dir` and a fresh `--output` path to `training.prepare`, then pass that path as `--folder` to the GPU check. Packed file verification checks the snapshot. Rebuild if source files change.

### Audited split

| Class | Training | Validation | Calibration | Test |
| --- | ---: | ---: | ---: | ---: |
| Glioma | 828 | 166 | 110 | 359 |
| Meningioma | 413 | 83 | 55 | 282 |
| No tumor | 296 | 59 | 39 | 176 |
| Pituitary | 441 | 88 | 59 | 370 |
| Total | 1,978 | 396 | 263 | 1,187 |

- All 7,200 Kaggle files decoded successfully. Each of the 7,013 local files has a byte-identical counterpart at the same relative path. The 187 extra files (171 training and 16 test) repeat 153 distinct file hashes. Each copy retains the same class and source split. No exact file hash spans Training and Testing.
- Similarity grouping found 4,023 groups using a grayscale 48×48 thumbnail, normalized correlation of at least 0.995, horizontal mirror comparison and connected components. These groups are a conservative approximation. They may include genuinely different slices.
- Test groups always have priority. No training image from a group seen under Testing is usable in the other three splits. All 29 files from eight groups with inconsistent labels were excluded pending review. The audit found 1,423 training files similar to test images. Four already fell under conflicting labels, so the exclusive matches_test reason occurs 1,419 times.
- The 203 files marked as augmented have eight exact copies without a filename marker. Flag all 211 by content. Two were already excluded for matching test groups. The remaining exclusions are 209 pre-augmented files and 1,719 repeated or similar views. Exact copies are included in these exclusion categories, not counted again. The earlier [local report](../results/preparation-v1.json) counts 7,013 source files before Kaggle duplicates were restored for comparison.
- Keep one representative per eligible group, selected by source hash. Stratify the remaining Training groups within each class by a deterministic seeded hash (seed 42), targeting 75% training, 15% validation and 10% calibration. The test partition uses only eligible Testing images.
- These checks cannot establish patient independence or verify diagnosis labels. The data lacks reliable patient IDs. Unmarked augmentations, unrelated inputs and other slices from the same person may remain. The original test folder has been examined previously. A future external patient-separated cohort is needed for independent evaluation.

### Artifacts and verification

`manifest.csv` lists every source file with its class, dimensions, group, hashes, split and exclusion reason. `excluded.csv` is the review queue. The per-split CSV files preserve record order. Each fixed-length binary record is one unsigned class byte followed by 224 × 224 × 3 RGB bytes. EXIF orientation is applied, the aspect ratio is preserved and the remaining area is padded black. For any future serving path use `training.prepare.decode` and the same model-specific preprocessing. Keep the old dashboard preprocessing for old models.

`summary.json` contains SHA-256 checksums and split counts. Verification checks packed bytes and labels against each CSV, rejects duplicate groups and hashes across retained records, and ensures no test group is used to fit the model.

## 3. Training inputs

~~~python
from training.inputs import load_split, training_weights

name = "efficientnet_b0"
train = load_split("train", name, batch_size=4, augment=True)
validation = load_split("validation", name, batch_size=4)
weights = training_weights()
~~~

The loader returns float32 images and integer labels in the order glioma, meningioma, notumor, pituitary. Use sparse categorical loss. `efficientnet_b0` and `efficientnet_v2_b0` receive raw 0–255 values with their built-in preprocessing enabled. `densenet121` receives the Keras DenseNet transform. No second normalization is needed. Optional augmentation is on-the-fly for training only and includes mild rotations, zoom and horizontal flips. The optional class weights use training counts only.

Use validation for model selection, then freeze the chosen weights and use calibration for temperature and review thresholds. Evaluate once on the test partition after locking the procedure. Do not compare these scores directly to the old 1,584-image benchmark. The legacy modules `training.train`, `training.evaluate` and `training.rebuild` bypass the new loader.

## 4. Train the three candidates and evaluate the validation winner

On a fresh checkout, prepare the dataset first. Run one backbone per process to release GPU memory between candidates.

~~~powershell
foreach ($model in @("efficientnet_b0","densenet121","efficientnet_v2_b0")) {
    wsl.exe -d Ubuntu --exec bash training/gpu.sh training.finetune $model
    if ($LASTEXITCODE) { throw "Training failed for $model" }
}
wsl.exe -d Ubuntu --exec bash training/gpu.sh training.select_model
~~~

Completed checkpoints are protected against replacement. For a new experiment pass a new `--output` directory to each command and a new `--results` directory to the selection command. Keep the final test partition reserved for the locked experiment.

Each model starts with ImageNet weights. We cache features for one original and one randomly transformed view of each training slice in RAM. Both views carry the same label and belong to the training partition. The validation set has no augmentation. Caching saves repeated computation through frozen layers. The two views are reused throughout the run.

1. Fit a four-output classifier with 30% dropout on globally pooled features using AdamW, a learning rate of 0.003 and a batch size of 64.
2. Restore the best head, then update the head and upper convolutional layers after `block6a_project_bn` for the EfficientNets or `pool4_pool` for DenseNet121. Use AdamW with a learning rate of 0.00005. Batch normalization stays frozen. Both stages use inverse-frequency class weights, a 12-epoch limit and four-epoch patience.
3. Rank epochs and backbones by validation macro F1, breaking ties by glioma recall and then accuracy. Save a complete Keras model in `weights/transfer-v1/<backbone>/best.keras`. Reload it and check the validation score using raw prepared batches.
4. Record the selection before reading the calibration and test splits. Estimate temperature and the review threshold on the 263 calibration slices. Use the 90th percentile of their normalized entropy for review. Evaluate all 1,187 test predictions, including flagged outputs.

The saved model returns logits. Use the selected model's `scoring.json` for preprocessing, label order and temperature. Apply softmax to logits divided by temperature. The dashboard continues to serve its existing model until a separate integration and inference check.

## 5. Inspect the results and score a slice locally

From Windows, regenerate the chart from the recorded history and check the scores and model hashes. These commands do not run test inference.

~~~powershell
.\venv\Scripts\python -m training.plot_transfer
.\venv\Scripts\python -m unittest discover -s tests -p test_transfer_results.py -v
~~~

To check the selected model on a single example from the validation split, run the following command. You can substitute a local de-identified JPEG or PNG.

~~~powershell
.\venv\Scripts\python -m training.predict_transfer prepared/kaggle/v2/Training/pituitary/Tr-pi_1282.jpg
~~~

The command verifies the checkpoint hash, applies the same image padding and preprocessing used in training, then prints the predicted class, four calibrated scores, normalized entropy and review flag. The flag identifies high uncertainty relative to calibration images. Even an unflagged prediction can be wrong. The scores describe one slice and have no established diagnostic use.

## 6. DenseNet121 retraining and error analysis

The [v1 breakdown](../results/transfer-v2/baseline.json) groups slices by original dimensions. The network receives padded 224 × 224 pixels and never receives the file dimensions as input. Resolution may reflect differences in source, framing, contrast, sharpening, compression or scan protocol. This is an association. No scanner or patient identifiers are available to isolate the cause.

| Original dimensions other than 512 × 512 | Training | Validation | Test | v1 correct on test |
| --- | ---: | ---: | ---: | ---: |
| Glioma | 0/828 | 0/166 | 62/359 | 14/62 |
| Meningioma | 23/413 | 3/83 | 104/282 | 34/104 |
| No tumor | 296/296 | 58/59 | 174/176 | 169/174 |
| Pituitary | 25/441 | 5/88 | 8/370 | 8/8 |

The two hardest groups account for 118 of the original 181 errors. Of 75 tumor slices labeled “no tumor”, 73 came from these groups. The validation split includes only three examples across those two groups. The v1 model reached 100% training accuracy in its selected epoch. The combination of a narrow validation distribution and a model that could memorize training examples helps explain the gap.

### What changed in v2

1. Start again with ImageNet DenseNet121 and keep the same image manifest, class order and split assignments. Estimate an upper intensity bound from the 63rd brightest sample on each 112 × 112 subsampled grayscale grid. Scale and clip the image with this bound before standard DenseNet preprocessing. Training and prediction use the same normalization.
2. Cache the normalized view plus three seeded training views per slice. Vary flip, rotation, translation, zoom, gamma, gain, offset, blur and noise. The resulting 7,912 views represent 1,978 training slices.
3. Use inverse square-root class weights. Within each class, upweight rare source dimensions by the square root of the class-to-group count ratio capped at three, then normalize to preserve the class total. No weighting can create examples from an absent source.
4. Train the classifier with AdamW at 0.003 for up to 12 epochs, then fine-tune after `pool4_pool` at 0.00004 for up to 10 epochs. Freeze batch normalization. Both stages use patience four. Select by the mean of ordinary validation macro F1 and macro F1 on one fixed perturbed view of the same validation slices. Break ties by ordinary glioma recall and accuracy.
5. Reload the best model and verify its single-view validation performance. Average logits from the normalized slice and its horizontal mirror for final validation, calibration and testing. Fit temperature and the review threshold on the calibration split only. Keep every test prediction in the reported comparison.

### Reproduction

The following commands require the v1 DenseNet121 checkpoint, v1 report, prepared Kaggle v2 data and an empty v2 model output. Run from the repository root in PowerShell. Preserve completed results. The training and evaluation commands reject attempts to replace them.

~~~powershell
foreach ($step in @("training.shift", "training.robust", "training.evaluate_robust")) {
    wsl.exe -d Ubuntu --exec bash training/gpu.sh $step
    if ($LASTEXITCODE) { throw "Failed at $step" }
}
~~~

With completed results, these checks and the validation example can be run without retraining.

~~~powershell
.\venv\Scripts\python -m training.plot_robust
.\venv\Scripts\python -m unittest discover -s tests -p test_robust.py -v
.\venv\Scripts\python -m training.predict_transfer --version v2 prepared/kaggle/v2/Training/pituitary/Tr-pi_1282.jpg
~~~

The comparison reuses the benchmark whose errors motivated the design. Interpret it as a development result. For a fresh estimate, recruit or obtain a separately sourced dataset with patient identifiers, include varied image formats within each class and freeze the entire procedure before scoring it.
