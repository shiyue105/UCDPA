# Additional paper-reported results

[Back to README](../README.md) · [Camera-ready paper](UCDPA.pdf)

These tables reproduce the supplied manuscript, without rerunning experiments. Their scopes differ and must not be merged into a single evaluation protocol.

## Table 4 — Routing-score diagnostics

**Status: reported values, with an unresolved formula-to-result consistency issue.** See [reproducibility notes](REPRODUCIBILITY.md#evidence-mapping-and-routing-statistics).

| Prediction group | Mean routing weight | Reported routing behavior |
|---|---:|---|
| Correct | 0.7040 | More pseudo-labeling |
| Incorrect | 0.2692 | More conservative |

The manuscript reports **84.79% correctness-detection AUROC using the gate score**. Labels are used for this post-hoc analysis, not during adaptation. These values should not be described as reproduced from the written equations until the consistency issue is resolved.

## Table 5 — Loss-scale normalization

**Scope:** full ImageNet-C stream, seed 0. Accuracy, ECE, and AUROC are percentages.

| Variant | Accuracy | ECE | MI | AUROC |
|---|---:|---:|---:|---:|
| With normalization | 69.20 | 3.48 | 0.69 | 85.2 |
| Without normalization | 69.13 | 3.45 | 1.04 | 85.2 |

The reported effect on accuracy and AUROC is small; MI changes more substantially. Loss-value normalization is not gradient-norm normalization.

## Table 6 — Additional baselines

**Scope:** ImageNet-C, severity 3, seed 0, averaged over 19 corruptions. All metrics are percentages. This is not the all-severity, three-seed comparison in Table 1.

| Method | Accuracy | ECE | AUROC |
|---|---:|---:|---:|
| Source-only | 59.41 | 4.50 | 84.0 |
| FOA | 59.41 | 4.50 | 84.1 |
| CoTTA | 63.44 | 5.97 | 84.4 |
| POEM | 66.75 | 9.39 | 84.0 |
| MEMO | 67.32 | 8.77 | 83.8 |
| COME | 68.10 | 7.23 | 84.8 |
| Tent+COME | 65.35 | 6.54 | 84.2 |
| UCDPA | 70.83 | 3.27 | 85.4 |

## Table 7 — Gate-parameter sensitivity

**Scope:** one-parameter-at-a-time sweeps on five representative ImageNet-C corruptions, severity 3, seed 0.

Every numerical entry below is **accuracy (%)**, including the "At default setting" column. These are not the numerical values of the thresholds or temperatures.

| Parameter varied | At default setting | Observed accuracy range | Best observed accuracy |
|---|---:|---:|---:|
| $\tau_c$ | 67.11 | 65.45–67.64 | 67.64 |
| $\tau_u$ | 67.50 | 67.12–67.99 | 67.99 |
| $T_c$ | 67.72 | 67.63–67.80 | 67.80 |
| $T_u$ | 67.72 | 67.72–67.87 | 67.87 |

The manuscript's four reported default-setting accuracies are preserved rather than reconciled. Exact sweep configurations and logs are needed to explain any differences. The result is local sensitivity evidence, not proof of globally optimal hyperparameters.

## Table 8 — Batch-size sensitivity

**Scope:** ImageNet-C, severity 3, seed 0, as stated in the manuscript caption. The caption does not specify the exact corruption subset; do not assume it is identical to Table 6.

| Batch size | Accuracy (%) | ECE (%) | AUROC (%) | Time (s) |
|---|---:|---:|---:|---:|
| 1 | 73.01 | 18.95 | 83.2 | 1162.6 |
| 8 | 74.30 | 13.15 | 84.2 | 343.4 |
| 32 | 73.57 | 7.14 | 84.7 | 300.5 |
| 64 | 72.46 | 4.27 | 85.1 | 291.3 |

These results are separate from the headline batch-size-128 evaluation. The paper notes noisier batch-mean consistency estimates and higher ECE at small batch sizes.
