# MNIST Class Unlearning Experiments

A PyTorch framework for studying **selective class unlearning and collateral forgetting** in an MNIST classifier. The project compares three unlearning methods starting from the same trained model, using class-excluded retraining as a reference for forgetting the target digit while preserving performance on the remaining digits.

The current experiments target **digit 3** and use a fixed source checkpoint, seed 42, and the complete MNIST test set. The pipeline includes baseline training, automated hyperparameter sweeps, and a Jupyter notebook for evaluating and visualizing the results. It does not implement certified forgetting or retained-data regularization.

## Model and data

`SimpleCNN` has the following architecture:

- `Conv2d(1, 32, 3, padding=1)` → ReLU → `MaxPool2d(2)`
- `Conv2d(32, 64, 3, padding=1)` → ReLU → `MaxPool2d(2)`
- Flatten → `Linear(64 * 7 * 7, 128)` → ReLU → `Linear(128, 10)`

The forward method returns raw logits. Training uses Adam and cross-entropy loss. All experiments retain the same 10-output architecture, including the class-excluded and unlearned models.

| Dataset | Composition | Samples (target = 3) |
| --- | --- | ---: |
| Full training set | Digits 0–9 | 60,000 |
| Forget set | Digit 3 only | 6,131 |
| Retain set | All digits except 3 | 53,869 |
| Test set | Digits 0–9 | 10,000 |

## Baselines

| Baseline | Description | Shared checkpoint |
| --- | --- | --- |
| Full model | Train on all ten digits; source of every unlearning run. | `checkpoints/baselines/mnist_full_seed_42.pt` |
| Class-excluded retraining | Train from scratch on the retain set; reference for unlearning. | `checkpoints/baselines/mnist_exclude_class_3_seed_42.pt` |

The test set remains complete for both baselines. The retraining reference is not used to initialize unlearning or to update the unlearning models.

## Unlearning methods

Each method initializes its model weights from the same full checkpoint and uses a fresh Adam optimizer. No experiment continues from another unlearning run.

| Method | CLI identifier | Update data | Update objective |
| --- | --- | --- | --- |
| Gradient Ascent (GA) | `gradient_ascent` | Forget set | Maximize cross-entropy loss on the original target labels (gradient descent on negative loss). |
| Random Relabeling (RR) | `random_relabel` | Forget set | Minimize cross-entropy loss after replacing target labels with randomly sampled incorrect labels. |
| Retained-Data Fine-Tuning (RFT) | `retain_finetune` | Retain set | Minimize standard cross-entropy loss on the original retained labels. |

GA and RR directly update the model using target-class examples. RFT does not access the forget set during its parameter updates; forgetting is an indirect consequence of fine-tuning on the retained classes. RR does not assign the original target label as a replacement. Evaluation always uses the original, correct test labels.

The goal is to compare the degree of target forgetting, preservation of retained knowledge, and update cost. These are experimental behavioral unlearning methods, not certified data-removal algorithms.

See [GRADIENT_ASCENT_REPORT.md](GRADIENT_ASCENT_REPORT.md) for the preliminary gradient-ascent experiments and retraining-baseline comparison.

## Experimental setup

The automated runner, `run_shared_unlearning.sh`, uses target class 3 and seed 42 throughout. The analysis notebook, `unlearning_methods_experiments.ipynb`, selects configurations from saved epoch-level evaluations and generates the plan for the batch-size sweep.

### Part 1 — Preliminary comparison

Run all three methods under identical learning-rate, batch-size and epoch settings.

| Learning rate | Batch size | Epochs |
| ---: | ---: | ---: |
| `1e-5` | 64 | 10 |

Compare target accuracy, retained accuracy, and collateral forgetting at each epoch, as well as the final endpoints and both baselines. Equal epochs do not imply equal numbers of optimizer updates because the retain set is considerably larger than the forget set.

### Part 2A — Learning rate × epoch tuning

Fix the batch size at 64 and sweep method-specific learning rates. Treat every evaluated epoch within each trajectory as a candidate stopping point.

| Method | Candidate learning rates | Candidate epochs |
| --- | --- | --- |
| GA | `5e-6`, `1e-5`, `2e-5` | 1–10 |
| RR | `1e-5`, `5e-5`, `1e-4`, `5e-4`, `1e-3` | 1–10 |
| RFT | `1e-5`, `1e-4`, `5e-4`, `1e-3` | 1–20 |

The preliminary GA and RR trajectories at `1e-5` are reused. RFT at `1e-5` is run for 20 epochs from the full model; the notebook prefers the longer trajectory and warns if overlapping results differ. One trajectory supplies all of its intermediate epoch evaluations, so separate training runs for every epoch count are unnecessary.

After the LR sweep is complete, the notebook exports one selected learning rate per method to `analysis/batch_plan.tsv`.

### Part 2B — Batch size × epoch tuning

For each method, fix the learning rate selected in Part 2A and compare batch sizes **32, 64, and 128**. Retune the stopping epoch within the same method-specific horizon (10 epochs for GA/RR, 20 for RFT).

The batch-64 trajectory is reused from Part 2A; only batch sizes 32 and 128 require new runs at the selected learning rate. Compare trajectories both by epoch (data passes) and optimizer steps (parameter updates).

The procedure is a conditional two-stage search, not an exhaustive learning rate × batch size × epoch grid. The final comparison selects from the union of Part 2A and Part 2B configurations.

If needed, the runner also produces a separate `ga_report/` run to preserve the preliminary GA report's batch-size comparison. This run is not part of the conditional tuning pool.

### Hyperparameter selection

Successful behavioral forgetting is operationalized as **target-class accuracy ≤ 5%**, half of the 10% uniform random-guessing accuracy for a ten-class classifier. The threshold is configurable in the notebook (`THRESHOLD`).

Within each selection group, choose the configuration that maximizes retained-class accuracy subject to the target accuracy threshold. Equivalently, minimize collateral forgetting while satisfying the threshold.

For qualifying configurations, ties are resolved in this order: lower target accuracy, fewer optimizer steps, lower learning rate, then fewer epochs. If no configuration qualifies, report the lowest target accuracy (ties favor higher retained accuracy, then fewer steps, lower learning rate and fewer epochs) as an explicitly marked **fallback**, not as successful unlearning.

Changing the threshold does not require rerunning the LR sweep. It can, however, change the learning rate chosen for Part 2B. Rerun the notebook to regenerate the batch plan and run only any missing batch configurations.

## Evaluation metrics

All accuracy metrics use the complete test set and are reported as percentages. Changes in accuracy are reported in percentage points (pp).

| Metric | Definition |
| --- | --- |
| Target accuracy | Correct predictions among test samples of the target digit. Lower values indicate greater behavioral forgetting. |
| Target forgetting (pp) | Full-model target accuracy minus unlearned target accuracy. |
| Retained accuracy | Correct predictions among all non-target test samples, divided by their total count (sample-weighted). |
| Collateral forgetting (pp) | Full-model retained accuracy minus unlearned retained accuracy. Positive values indicate damage; negative values indicate improvement. |
| Overall accuracy | Correct predictions across the complete test set. |
| Per-class forgetting (pp) | Full-model per-class accuracy minus unlearned per-class accuracy. |
| Worst retained digit | Retained digit with the largest positive accuracy loss, if any. |
| Mean / SD of retained-class loss | Unweighted mean and standard deviation across retained classes. |
| Distance from retraining (pp) | Mean absolute difference in per-class accuracy from the class-excluded reference across all ten digits. |
| Optimizer steps | Epoch × ceil(update-set size / batch size) for the current MNIST experiment. |

At batch size 64, GA and RR use 96 optimizer steps per epoch, whereas RFT uses 842. Step counts quantify update budgets, not wall-clock time or FLOPs.

Confusion matrices are evaluated with the original test labels. For confusion-change figures, each row is normalized to percentages and the corresponding full-model matrix is subtracted. A positive cell indicates an increased prediction frequency, not necessarily an improvement in classification. The retained-only view removes the target row but keeps all ten prediction columns to expose collateral effects.

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

MNIST is downloaded automatically into the configured data directory. CPU, CUDA, and Apple MPS devices are selected automatically by the training framework.

## Running the experiments

### 1. Prepare the shared baselines

**Use the existing shared checkpoints for reproducing the current experiments.** Do not overwrite them with newly trained weights. Both the runner and notebook verify the baseline file hashes recorded in `checkpoints/baseline_identity.txt`.

To create fresh baselines for a separate experiment, the following commands train the full and class-excluded models (e.g., excluding digit 3) in five epochs:

```bash
python main.py train --experiment full --epochs 5 --batch-size 64 --learning-rate 0.001 --seed 42

python main.py train --experiment exclude --target-class 3 --epochs 5 --batch-size 64 --learning-rate 0.001 --seed 42
```
The training set for class-excluded models excludes the selected class, but the test loader always includes classes 0–9. Both experiments instantiate the same 10-logit architecture.

With the default output directory, checkpoints are saved under `checkpoints/baselines/` and training JSON files under `results/`. If training fresh baselines while preserving the current experiments, run these commands in a separate repository/workspace or use a separate `--output-dir` and configure its experiment runner and notebook accordingly.

### 2. Run the automated sweeps

```bash
# Part 1: preliminary comparison
bash run_shared_unlearning.sh preliminary

# Part 2A: LR × epoch sweep
bash run_shared_unlearning.sh lr
```

Open `unlearning_methods_experiments.ipynb` in Jupyter. Set `ROOT` in its initialization cell to your local repository path (or use `Path.cwd()` if the kernel starts in the repository root).

Run the notebook through the Part 2A selection cell to generate `analysis/batch_plan.tsv`. The plan contains the selected methods and learning rates, maximum epoch counts, and hashes of both shared baselines. It is generated only when the planned LR sweep is complete.

```bash
# Part 2B: batch size × epoch sweep
bash run_shared_unlearning.sh batch
```

Restart the notebook kernel and run all cells to reload the results and generate the final comparisons. The expected completion message is `Batch sweep complete: True`. The notebook performs analysis of existing records, not training.

The runner skips a configuration when its `.complete` marker, result JSON and checkpoint are present. Existing matching runs can therefore be reused without retraining. If a batch sweep finishes while the notebook is open, rerun the loading and metric-computation cells before analyzing it; otherwise the in-memory data will be stale.

### 3. Run an individual unlearning experiment

Use `--method` to specify `gradient_ascent`, `random_relabel`, or `retain_finetune`. For example:

```bash
python main.py unlearn \
  --checkpoint checkpoints/baselines/mnist_full_seed_42.pt \
  --method gradient_ascent \
  --target-class 3 \
  --epochs 1 \
  --batch-size 64 \
  --learning-rate 1e-5 \
  --seed 42 \
  --output-dir checkpoints/manual/ga_example
```

This standalone command saves its checkpoint under the specified output directory's `checkpoints/` subfolder and its JSON under `results/`. It does not create the runner's `.complete` marker or automatically enter the notebook's sweep analysis. Use the runner for the reproducible automated sweeps.

Additional CLI options include `--data-dir` and `--num-workers`. View the complete argument list with:

```bash
python main.py train --help
python main.py unlearn --help
python main.py evaluate --help
```

### 4. Evaluate a saved model

```bash
python main.py evaluate --checkpoint checkpoints/baselines/mnist_full_seed_42.pt --data-dir ./data

python main.py evaluate --checkpoint checkpoints/baselines/mnist_exclude_class_3_seed_42.pt --data-dir ./data --output results/evaluation_exclude_3.json
```

The evaluator reports overall loss and accuracy, per-digit accuracy, and the 10×10 confusion matrix. Replace the checkpoint path with an unlearned checkpoint to evaluate that model.

## Analysis and outputs

The notebook reads the shared baseline checkpoints and completed experiment JSON files. It validates baseline hashes, source identity, target class, seed, and confusion matrix consistency. All analysis is saved to `analysis/`.

| Analysis stage | Main outputs |
| --- | --- |
| Epoch-level metrics | `hyperparameter_sweep.csv`, `per_class_forgetting_by_epoch_pp.csv`, `summary.csv` |
| Preliminary comparison | `preliminary_comparison.csv`, `preliminary_*.png` |
| LR × epoch tuning | `best_lr_epoch.csv`, `batch_plan.tsv`, `lr_tuned_*.png`, `part2a_curves_*.png`, `part2a_heatmap_*.png` |
| Batch size × epoch tuning | `best_by_batch_size.csv`, `part2b_curves_*.png`, `part2b_heatmap_*.png` |
| Final selected configurations | `best_hyperparameters.csv`, `best_per_class_forgetting_pp.csv`, `best_collateral_heatmap.png` |
| Forgetting–retention trade-off | `tradeoff_grouped.png`, `tradeoff_grouped_shared_axes.png` |
| Confusion change | `best_confusion_*.csv`, `best_confusion_grouped.png`, `best_confusion_retained_grouped.png` |

Part 2A and Part 2B use shared plotting helpers and consistent colors, labels, metric scales, reference lines, and selection markers. Each grouped metric figure contains one subplot per method (GA, RR, RFT). Heatmaps show observed values, with missing configurations marked gray and selected cells outlined. Stars indicate qualifying selections; crosses or dashed cell outlines indicate fallbacks. Plot formatting can be adjusted in the notebook's shared `STYLE` dictionary.

The final trade-off figures show each observed epoch as a point in target-accuracy/retained-accuracy space and include per-method Pareto frontiers (minimize target accuracy, maximize retained accuracy). The shared-axis figure supports direct comparison; the independent-axis figure reveals subtle within-method changes.

### Saved checkpoints versus selected epochs

Each training run saves its final model weights, optimizer state, configuration, seed, epoch-level evaluation history, and final metrics. Unlearning records additionally include the source checkpoint path, method, target class, before/after evaluations, and update-set details.

The notebook can select any evaluated epoch, but only the final epoch of each run has a corresponding saved model. The `Checkpoint saved` column identifies whether a selected epoch is the final epoch of its run. If intermediate weights are needed, repeat that configuration from the full model for exactly the selected number of epochs, using a separate output directory, and verify its metrics against the original history.

## Repository structure

```text
unlearning-project/
├── main.py                              # Train, unlearn, evaluate CLI
├── config.py                            # Experiment configuration
├── requirements.txt
├── README.md
├── GRADIENT_ASCENT_REPORT.md            # Preliminary GA analysis
├── run_shared_unlearning.sh             # Automated experiment runner
├── unlearning_methods_experiments.ipynb  # Analysis and visualization
├── models/                              # CNN architecture
├── data/                                # MNIST loading and class filtering
├── training/                            # Training, unlearning, evaluation
├── utils/                               # Checkpoint and reproducibility helpers
├── tests/
├── checkpoints/
│   ├── baselines/
│   │   ├── mnist_full_seed_42.pt
│   │   └── mnist_exclude_class_3_seed_42.pt
│   ├── baseline_identity.txt             # Shared baseline SHA-256 hashes
│   ├── preliminary/
│   │   └── gradient_ascent_lr1e-5_e10_bs64/  # Example completed run
│   │       ├── checkpoints/             # Final model .pt
│   │       ├── results/                 # Epoch-level and final metrics .json
│   │       ├── train.log
│   │       └── .complete
│   ├── lr_sweep/                        # Additional LR trajectories
│   ├── batch_sweep/                     # Additional batch-size trajectories
│   └── ga_report/                       # Optional preliminary-GA-report run
├── results/                             # Baseline / standalone evaluation JSONs
└── analysis/                            # Notebook CSVs, batch plan, and figures
```

Generated directories and files appear as the corresponding stages are run. Each automated experiment configuration uses its own run folder, named `<method>_lr<rate>_e<epochs>_bs<batch>`. Preserve the entire run directory when moving results, including the hidden `.complete` marker.

## Reproducibility and limitations

- Every automated unlearning run starts from the same source weights with a fresh optimizer and seed 42. Python, NumPy and PyTorch seeds are initialized; CUDA cuDNN is configured deterministically. The runner records baseline SHA-256 hashes and checks them before training.
- Record the Git commit, Python/PyTorch versions and device when reproducing experiments. Exact numerical reproducibility across hardware, libraries and versions is not guaranteed. Do not mix runs from materially different training implementations in the same experiment directory.
- The current sweep uses one seed and one source checkpoint. Repeat with multiple seeds and source checkpoints before generalizing method rankings.
- Hyperparameters are selected using the same test set used for reported performance. These comparisons are exploratory; formal experiments should tune on validation data and evaluate the final selections on an independent held-out test set.
- The 5% threshold measures behavioral suppression of the target label, not removal of stored information or certified machine unlearning. Low accuracy can reflect changed decision boundaries rather than erasure of representations.
- The search space is finite and conditional; LR and batch size may interact. Observed Pareto frontiers describe only the configurations actually evaluated.
- Equal epochs do not imply equal update budgets or compute. The current metrics do not establish wall-clock or FLOP-matched efficiency.
- The first MNIST download requires network access. Runtime depends on available hardware.

## Tests

```bash
python -m pytest -q
```

The lightweight tests cover class filtering, ten-logit model output, and checkpoint save/load behavior.
