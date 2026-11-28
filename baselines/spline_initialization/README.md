# Spline initialization baseline

This is the pre-joint-training pilot for AG-Meta-Multi-Anchor. Its code, notebook, configurations, checkpoint format, and results live separately from the soft-anchor experiments.

## Run in Colab

Push the local baseline to GitHub on `main`, then open `AG_Meta_6_Spline_Pilot.ipynb` in Colab and select a GPU. The setup cell clones `aligunduz/AG-Meta-6` into a fresh runtime directory and prints the commit used for training and outer testing. After a new push, rerun setup to select the new revision. The four snapshot cells are optional reference copies. Drive supplies the 128-pixel pickles and stores outputs.

From a checkout with PyTorch, torchvision and NumPy, the same pilot can be launched with:

```sh
python baselines/spline_initialization/run.py --data /path/to/album_128 --output /path/to/outputs_ag_meta_6 --fold 0 --shot 5 --seed 93
```

## Fold and episode protocol

The default catalog uses the 30 packed datasets present in the project's Drive folder. Dataset IDs follow the [Meta-Album domain table](https://meta-album.github.io/). The explicit domain order in `pilot.json` is independent of the training seed. Fold `f` rotates this order by `2*f` positions, reserves the first two domains for testing and the third for validation, and trains on the remaining seven.

| Fold 0 role | Domains |
| --- | --- |
| Training | Plants, Human Actions, Plant Diseases, Remote Sensing, Small Animals, Manufacturing, OCR |
| Validation | Vehicles |
| Test | Large Animals, Microscopy |

Within each source dataset, the class partition is fixed by seed 42 and saved before training. The diagnostic receives 20% of eligible classes, with a minimum of five. At least five must remain for training. Classes need enough images for five support and all query examples, so 1-shot and 5-shot share the same eligible classes. Source training samples a domain uniformly, then a dataset uniformly within that domain. Each five-way episode draws support and query from disjoint image indices. Validation and outer test episodes use all eligible classes from their respective domains.

## Training and evaluation

1. Train an unpretrained torchvision ResNet-18 with GroupNorm, a support-prototype linear head, and first-order inner-loop adaptation. Inputs are RGB in [0, 1]. Both inner and outer training update the backbone. The outer gradient includes the prototype initialization path. Fixed validation episodes select the universal root by post-adaptation accuracy.
2. Warm up one independent backbone copy of the selected root per source domain. Each anchor uses the same number of updates and starts with a fresh Adam optimizer. The frozen root produces a domain knot by averaging support-set means across training episodes.
3. For the training-budget control, initialize a separate backbone from the selected root. Use a fresh Adam optimizer and the same number of updates and episodes per update as one anchor, sampling across all seven source domains. Save this model as `root_matched.pt`. The selected root computes every support embedding and domain knot.
4. Evaluate all initializations on identical support and query images. For each source diagnostic, withhold the domain's entire knot–anchor pair from the candidate pool. Validation and test use all seven pairs. For each retained PCA dimension (by default 1 through 5), fit both models once per domain and reuse them across episodes.

| Arm | Backbone initialization |
| --- | --- |
| `root` | Selected universal checkpoint |
| `root_matched` | Universal checkpoint after the extra all-source training |
| `own` | Evaluated source domain's own anchor, available only for source diagnostics |
| `uniform` | Equal-weight average of the retained anchors |
| `nearest` | Anchor with the smallest Euclidean distance from the episode embedding to its knot in the original embedding space |
| `spline_d{D}` | Signed weights from a thin-plate spline with an affine tail in D-dimensional retained-knot PCA space |
| `affine_d{D}` | Signed least-squares affine weights in the same PCA space |

Each arm constructs its own prototype head and adapts on the support set. The pilot evaluates seven source diagnostics and one validation domain. The optional `--stage test` loads completed pilot checkpoints and evaluates the two outer domains. At D=5 the six source-diagnostic knots determine a unique affine fit when affinely independent. In that case spline and affine weights coincide up to numerical precision.

## Pilot defaults and outputs

The default budgets serve as a pipeline check. Final training budgets remain open. The pilot uses 1,000 root updates of two episodes each, five inner steps, 50 extra updates per anchor and matched root, 60 episodes per knot, and 100 paired episodes per evaluated domain. Validation uses the same 40 episodes at each 100-update interval.

Each fold, shot and seed has a dedicated directory below `outputs_ag_meta_6/spline_initialization`. The `protocol.json` file records the fold, seed, roles and training configuration. The evaluation keys are `spline_dimensions` and `evaluation_episodes`. All other config keys, including the root-validation schedule, are training keys. Changing either evaluation key reuses the saved root, matched root, anchors and knots and replaces that stage's evaluation outputs. Each summary records its evaluation settings. A change to training settings in the same directory raises an error. Use a fresh output location for a new training protocol or replacement datasets. Run one job at a time per output directory.

`root_curve.json` records every validation step and accuracy, the selected best step (earliest on a tie), and whether the final validation attained the best accuracy, including ties. The pilot summary repeats the best step and flag. Older checkpoints can be reused. Their intermediate validation accuracies may be unrecoverable and appear as `null`.

`pilot_episodes.csv` stores each arm's accuracy and loss, exact image indices, retained domains in weight order, nearest domain, and a JSON `weights` dictionary for every spline and affine arm. Validation rows have empty own-anchor fields. In `pilot_summary.json`, `domains` contains mean accuracies and paired percentage-point differences against each distinct root comparator, plus spline versus uniform and, on source domains, spline versus own. Each interval uses 2,000 bootstrap resamples of paired episode differences. Per dimension and fit, the summary records the condition number (spline system or affine design) and the episode means of minimum weight, maximum weight and L1 norm. The outer-test stage writes `test_episodes.csv` and `test_summary.json`. W&B logging is optional.
