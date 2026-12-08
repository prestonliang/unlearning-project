# Gradient-Ascent Digit-3 Unlearning Report

## Experiment setup

This report compares pure gradient-ascent unlearning against the original 10-digit MNIST CNN checkpoint. The source checkpoint was trained on all 60,000 MNIST training samples for 5 epochs with seed 42, batch size 64, and learning rate `1e-3`. It achieved 98.99% test accuracy.

For each unlearning run:

- The source was `checkpoints/baselines/mnist_full_seed_42.pt`.
- Forget samples were MNIST training images labeled digit 3; there were 6,131 such samples.
- The test set remained the complete 10,000-sample MNIST test set.
- Adam used the experiment learning rate and the model was updated to maximize CrossEntropyLoss on digit-3 samples.
- Every run used seed 42 and a 10-logit `SimpleCNN` architecture.
- All non-digit-3 test accuracy is computed across the 8,990 MNIST test samples labeled 0–2 or 4–9.

The retraining-from-scratch digit-3-excluded baseline remains available at `checkpoints/baselines/mnist_exclude_class_3_seed_42.pt`. Its overall test accuracy was 88.95%, digit-3 accuracy was 0.00%, and non-digit-3 accuracy was 98.94%.

## Epoch sweep

All runs in this sweep used learning rate `1e-5` and batch size 64.

| Epochs | Digit-3 accuracy | Non-digit-3 accuracy | Overall test accuracy |
|---:|---:|---:|---:|
| 1 | 98.71% | 98.97% | 98.94% |
| 2 | 97.13% | 98.97% | 98.78% |
| 3 | 89.80% | 98.87% | 97.95% |
| 4 | 46.63% | 98.48% | 93.24% |
| 5 | 1.09% | 97.45% | 87.72% |
| 6 | 0.00% | 94.92% | 85.33% |
| 10 | 0.00% | 64.39% | 57.89% |

### Observations

- Forgetting began gradually: digit-3 accuracy fell from 99.41% in the source model to 98.71% after 1 epoch and 97.13% after 2 epochs.
- A substantial forgetting transition occurred between epochs 3 and 5.
- At 5 epochs, digit-3 accuracy fell to 1.09% while non-digit-3 accuracy remained 97.45%.
- At 6 epochs, digit-3 accuracy reached 0.00%, but non-digit-3 accuracy declined to 94.92%.
- At 10 epochs, pure ascent had lost selectivity and effectively damaged the classifier: only 64.39% of non-digit-3 samples remained correct.

## Learning-rate sweep

| Epochs | Learning rate | Batch size | Digit-3 accuracy | Non-digit-3 accuracy | Overall test accuracy |
|---:|---:|---:|---:|---:|---:|
| 3 | `5e-6` | 64 | 98.12% | 98.95% | 98.87% |
| 3 | `1e-5` | 64 | 89.80% | 98.87% | 97.95% |
| 3 | `2e-5` | 64 | 0.00% | 95.65% | 85.99% |
| 5 | `5e-6` | 64 | 94.46% | 98.91% | 98.46% |
| 5 | `1e-5` | 128 | 89.80% | 98.87% | 97.95% |
| 5 | `1e-5` | 64 | 1.09% | 97.45% | 87.72% |

### Observations

- Epoch count and learning rate jointly determine ascent strength.
- `5e-6` for 5 epochs was conservative and caused only moderate digit-3 forgetting while retaining 98.91% non-digit-3 accuracy.
- `2e-5` for 3 epochs drove digit-3 accuracy to zero but was more destructive than longer runs with a lower learning rate.
- Increasing batch size from 64 to 128 at `1e-5` and 5 epochs reduced the strength of updates. It behaved like 3 epochs at the same learning rate, ending at 89.80% digit-3 accuracy and 98.87% retained accuracy.

## Collateral forgetting

The largest per-digit accuracy decreases for representative runs are summarized below. Comparisons use the source full-model test accuracy as the baseline.

| Run | Digit-3 change | Largest retained-digit decreases |
|---|---:|---|
| 3 epochs, `5e-6` | 99.41% → 98.12% | Digit 9: −0.40%; digit 5: −0.11%; digit 6: −0.10% |
| 3 epochs, `1e-5` | 99.41% → 89.80% | Digit 9: −1.09%; digit 8: −0.62%; digit 6: −0.10% |
| 3 epochs, `2e-5` | 99.41% → 0.00% | Digit 9: −22.60%; digit 0: −3.16%; digit 6: −2.92% |
| 5 epochs, `1e-5`, batch 64 | 99.41% → 1.09% | Digit 9: −9.61%; digit 0: −1.74%; digit 6: −1.67% |
| 5 epochs, `1e-5`, batch 128 | 99.41% → 89.80% | Digit 9: −1.09%; digit 8: −0.51%; digit 6: −0.10% |
| 10 epochs, `1e-5` | 99.41% → 0.00% | Digit 0: −99.29%; digit 9: −98.12%; digit 6: −68.16% |

### Observations

- Mild gradient ascent was relatively selective.
- Digit 9 was the most common collateral casualty. This is plausible given its visual overlap with digit 3 and the shared representations learned by the CNN, although this result alone does not prove a representational cause.
- As ascent strength increased, collateral forgetting grew much faster than target forgetting for the highest-strength runs.
- The 10-epoch result is not targeted forgetting: it damages almost the entire classifier.

## Practical interpretation

### Three useful operating points

1. **Mild preservation:** 5 epochs at `5e-6` produced 94.46% digit-3 accuracy and 98.91% non-digit-3 accuracy. It demonstrated almost no useful forgetting and is not a strong unlearning candidate.
2. **Moderate forgetting:** 4 epochs at `1e-5` reduced digit-3 accuracy to 46.63% while preserving 98.48% non-digit-3 accuracy. This is an informative intermediate point.
3. **Strong forgetting:** 5 epochs at `1e-5` reduced digit-3 accuracy to 1.09% and preserved 97.45% non-digit-3 accuracy. It provides strong target reduction but noticeable collateral damage, especially for digit 9.

## Relevance to the retraining baseline

The class-excluded retraining baseline was 0.00% accurate on digit 3 and 98.94% accurate on the other nine digits. Pure gradient ascent can approximate that target-class reduction, but it does not provide the same class-selective behavior automatically.

The strongest destructive run at 10 epochs was far outside the behavior of retraining: it retained only 64.39% accuracy on non-forgotten classes. Even the 5-epoch run showed 97.45% retained accuracy rather than the 98.94% retained accuracy of retraining without digit 3.

## Limitations

- These experiments used MNIST and one fixed architecture and seed.
- Pure gradient ascent has no retained-data regularization and does not guarantee certified or complete forgetting.
- Accuracy alone does not establish membership removal, residual memorization, or robustness against audits.
- The retained-digit and overall metrics do not prove that other classes are independently unaffected across every model layer or representation.
- Further work should vary seeds, include a separate retain set or retain loss, measure membership-inference behavior, and evaluate confidence distributions and feature representations.

## Recommended next experiment

The next experiment should use a joint objective:

- Maximize CrossEntropyLoss on digit-3 forget samples.
- Minimize CrossEntropyLoss on non-digit-3 retain samples.

This should reduce pure-ascent collateral forgetting and provide a better approximation to retraining-from-scratch performance.
