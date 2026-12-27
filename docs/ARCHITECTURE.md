# NeuroLens architecture

The default Flask process serves the built React app and the API on loopback. During development Vite proxies the API paths to the same process. The frontend sends the selected file to /predict and keeps at most eight results in memory. The four sample routes expose only the files listed in backend/app.py if available locally. There is no database.

## Reproducing the research model

Run python -m training.rebuild from the root. The three phases can also be run separately with python -m training.dedupe, python -m training.extract and python -m training.fit, in that order. Run all phases again when image content changes, even if filenames stay the same. The default output folder is weights/research.

1. The audit reads grayscale thumbnails at 48×48. It connects pairs with normalized correlation of at least 0.995 in the original or horizontally mirrored orientation and takes connected components. Test groups have priority. All training members of those groups are excluded. Training groups with conflicting labels are also excluded. The audit does not edit the data.
2. Split the eligible groups within each class using seed 42. Select one representative from each validation group. The training side can keep multiple views, but the sum of their weights within a group is constant. Each binary SVM also balances its positive and negative groups.
3. Decode one RGB image, apply EXIF orientation and resize to 224×224. A frozen ImageNet ResNet50V2 processes pixels scaled to [-1, 1]. Cache globally averaged activations from conv4_block6_preact_relu and the final feature map. This step fits nothing on test images. The fit step checks both group IDs and SHA-256 hashes of the resized pixels across splits.
4. Take square roots of nonnegative features and L2-normalize each block separately. Compare three relative block weights with three kernel and regularization settings each. Select by validation macro F1 with accuracy as the tie breaker. Fit a temperature by minimizing validation log loss, and set the review threshold at the 90th percentile of validation entropy normalized by log(4).
5. Refit the selected four one-vs-rest SVMs on all eligible groups, including validation. Keep the previously estimated temperature and threshold fixed. Report all test images and a sensitivity analysis using the first sorted file per test group. The report includes every prediction, even when flagged.

## Inference

The API loads encoder.weights.h5, head.npz and report.json together. The head contains support vectors, coefficients, intercepts and calibration settings. Treat it as private derived data. The prediction path uses TensorFlow for both the encoder and differentiable SVM scores. Grad-CAM combines contributions from the two feature maps before clipping to positive values. A heatmap is omitted if there is no positive response. Its colors show relative model activations, not a tumor segmentation.

The legacy Keras model is available as a fallback. The API uses a deterministic forward pass and the configured entropy threshold in that mode. The historical training.train and training.evaluate modules are separate experiments with a different split and Monte Carlo dropout evaluation. Running the legacy trainer can overwrite the original Keras checkpoint.

## Limits

- Groups are a similarity heuristic. It can merge distinct slices and miss related ones. There are no verified patient or study IDs in this folder layout. Results are image-level estimates.
- The test folder includes augmented filenames. Keeping one representative per group cannot undo all augmentation or source bias.
- Model selection and temperature fitting use the same validation data. Refit changes the score distribution. The review flag is a heuristic and the model scores are not validated clinical probabilities.
- No input detector verifies whether a picture actually depicts brain MRI. Use only de-identified research slices. The app cannot diagnose or exclude any condition.
- For a future independent evaluation, acquire a new cohort with patient identifiers for grouping, split before augmentation, reserve a separate calibration set and keep the final test cohort untouched until the protocol is locked.
