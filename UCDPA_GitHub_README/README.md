# UCDPA

## Uncertainty-Calibrated Dual-Path Test-Time Adaptation

**Yuehan Shi · Zhentong Ye · Yingda Yu · Guanchao Tong · Gaurav Gupta**  
Wenzhou-Kean University · Kean University · Northwestern University  
**ACML 2026 — camera-ready manuscript**

[Paper](docs/UCDPA.pdf) · [Framework](#framework) · [Results](#results) · [Additional results](docs/ADDITIONAL_RESULTS.md) · [Reproducibility notes](docs/REPRODUCIBILITY.md) · [Citation](#citation)

**UCDPA adapts the learning objective to each test sample's reliability, balancing conservative entropy minimization with stronger pseudo-label supervision.**

On ImageNet-C with ViT-B/16, the manuscript reports **69.20% mean top-1 accuracy**, **3.48% ECE**, and **85.22% error-detection AUROC**, compared with **66.13%**, **7.22%**, and **84.34%** for COME. The reported runtime overhead is **0.66%**.

> **Scope of this package:** paper documentation, original figures, and paper-reported results. Experimental code, checkpoints, and raw prediction logs are not included. The source archive also records unresolved formula-to-result consistency questions; see the [reproducibility notes](docs/REPRODUCIBILITY.md). The tables below are not independently reproduced results.

## Overview

Test-time adaptation (TTA) updates a pretrained model using unlabeled target data. Incorrect pseudo-labels can reinforce errors, while uniformly conservative updates may underuse reliable predictions.

UCDPA addresses this tension through **sample-wise objective allocation**:

- **Low confidence or weak evidential support:** give more weight to a label-free Tent+COME hybrid objective.
- **High confidence and high evidential certainty:** increase the contribution of pseudo-label cross-entropy.
- **Lightweight online updates:** compute both reliability signals in one forward pass and update only LayerNorm scale and bias parameters.

The classifier and all other backbone parameters remain frozen. Adaptation uses neither source data nor target labels, and requires no auxiliary teacher, augmentation ensemble, or memory bank.

## Framework

[![UCDPA framework: softmax confidence and Dirichlet evidential certainty jointly weight conservative adaptation and pseudo-label learning.](assets/framework.png)](assets/framework.pdf)

*Figure 1. Original framework from the supplied camera-ready manuscript. Click the image for the vector PDF.*

**Notation:** the original figure labels the conservative hybrid loss as `L_come`; the manuscript text and this README call it `L_hyb`. This is the **Tent+COME hybrid**, not pure COME. The Dirichlet strength is the sum of its concentration parameters, $S_i=\sum_k\alpha_{ik}$.

## Method

### 1. Confidence–certainty gate

For each sample, softmax confidence is $c_i=\max_k p_{ik}$. Evidential uncertainty is $u_i=K/S_i$, and evidential certainty is $1-u_i$.

A smooth sigmoid-product gate controls the pseudo-label weight:

$$
\gamma_i =
\sigma\!\left(\frac{c_i-\tau_c}{T_c}\right)
\sigma\!\left(\frac{1-u_i-\tau_u}{T_u}\right).
$$

The gate acts as a **soft logical AND**: both signals must be high to assign a large pseudo-label weight. Its inputs are detached when computing the routing weights. The routing weight increases with confidence and decreases with uncertainty, but these properties do not guarantee correct pseudo-labels.

### 2. Two adaptation objectives

The conservative path combines softmax entropy and evidential opinion entropy:

$$
\mathcal L_{\mathrm{hyb},i}
=(1-\lambda_{\mathrm{hyb}})H(p_i)
+\lambda_{\mathrm{hyb}}H_{\mathrm{op}}(o_i).
$$

The pseudo-label path uses the model's top-1 prediction:

$$
y_i^*=\arg\max_k p_{ik},
\qquad
\mathcal L_{\mathrm{pl},i}=-\log p_{i,y_i^*}.
$$

Pseudo-label losses are rescaled to approximately match the conservative path's batch-mean loss magnitude:

$$
\widetilde{\mathcal L}_{\mathrm{pl},i}
=\mathcal L_{\mathrm{pl},i}
\frac{\operatorname{sg}(\mathbb E_{\mathcal B}[\mathcal L_{\mathrm{hyb}}])}
{\operatorname{sg}(\mathbb E_{\mathcal B}[\mathcal L_{\mathrm{pl}}])+\epsilon}.
$$

Here, `sg` means stop-gradient. Loss-scale normalization does **not** imply equal gradient norms.

### 3. Class reweighting and consistency

EMA class counts and bounded inverse-frequency weights limit self-reinforcing predicted-class imbalance. A consistency penalty reduces the difference between batch-average confidence and evidential certainty:

$$
\mathcal L_{\mathrm{cal}}
=\left|\mathbb E_{\mathcal B}[c_i]
-\mathbb E_{\mathcal B}[1-u_i]\right|.
$$

The final objective is

$$
\mathcal L
=\frac{1}{B}\sum_{i\in\mathcal B}w_i^{\mathrm{cb}}
\left[(1-\gamma_i)\mathcal L_{\mathrm{hyb},i}
+\gamma_i\widetilde{\mathcal L}_{\mathrm{pl},i}\right]
+\lambda_{\mathrm{cal}}\mathcal L_{\mathrm{cal}}.
$$

Only LayerNorm affine parameters are updated. The consistency term enforces aggregate agreement, not sample-wise calibration.

*Source: manuscript Sections 3.2–3.7. Exact evidence mapping and its unresolved implementation consistency are discussed in the [reproducibility notes](docs/REPRODUCIBILITY.md).*

## Results

All values in this section are transcribed from the supplied manuscript. **pp** denotes percentage points; **↑** means higher is better, and **↓** means lower is better.

### Classification accuracy

**Protocol:** ImageNet-C, ViT-B/16, **19 corruptions × 5 severity levels × 3 seeds**. The 19 corruptions comprise the 15 standard corruptions and four additional benchmark corruptions.

| Method | Mean top-1 accuracy (%) ↑ | Adaptation signal |
|---|---:|---|
| Source-only | 57.26 | None |
| Tent | 63.03 | Softmax entropy |
| EATA | 62.84 | Reliable entropy |
| SAR | 61.90 | Sharpness-aware |
| COME | 66.13 | Opinion entropy |
| Tent+COME | 63.22 | Uniform hybrid |
| **UCDPA** | **69.20** | **Sample-wise routing** |

UCDPA improves over COME by **3.07 pp** under this protocol.

*Source: Table 1. `COME` denotes pure opinion-entropy minimization in this manuscript; `Tent+COME` denotes its fixed convex hybrid, not the official Tent–COME variant.*

### Calibration and error detection

| Method | ECE (%) ↓ | MCE (%) ↓ | Predictive entropy | Mutual information | Error-detection AUROC (%) ↑ |
|---|---:|---:|---:|---:|---:|
| Source-only | 4.82 | 8.52 | 2.4565 | 1.0990 | 83.97 |
| Tent | 7.93 | 14.28 | 1.4631 | 0.4771 | 83.55 |
| EATA | 7.41 | 13.79 | 1.5081 | 0.4919 | 84.06 |
| SAR | 7.20 | 13.24 | 1.5762 | 0.5127 | 84.37 |
| COME | 7.22 | 12.21 | 2.4656 | 1.3608 | 84.34 |
| Tent+COME | 7.74 | 14.06 | 1.4673 | 0.4839 | 83.60 |
| **UCDPA** | **3.48** | **7.53** | 1.5608 | 0.6943 | **85.22** |

**ECE** is expected calibration error; **MCE** is maximum calibration error. Error-detection AUROC evaluates separation of correct and incorrect predictions. Predictive entropy and mutual information are diagnostics without a universally preferred direction.

*Source: Table 2. The source row labeled `Source` is displayed as `Source-only` here; all numeric values are unchanged.*

### Component ablations

**Protocol:** 19 corruptions, five severity levels, and three seeds.

| Variant | Accuracy (%) ↑ | Change vs. full UCDPA (pp) |
|---|---:|---:|
| Full UCDPA | 69.20 | 0.00 |
| Fixed routing, $\gamma_i=0.5$ | 68.93 | −0.27 |
| No consistency term | 69.21 | +0.01 |
| No class balance | 68.72 | −0.48 |

The dynamic gate outperforms the fixed mixture in this comparison. Removing class balancing causes the largest decrease among these variants. Removing consistency regularization does not reduce accuracy, so it should not be presented as a principal accuracy driver. Component differences are not an additive explanation of the full 3.07-pp gain.

*Source: Table 3.*

### Robustness by severity and corruption family

[![Top-1 accuracy by corruption severity, averaged over 19 corruptions and three seeds.](assets/severity.png)](assets/severity.pdf)

*Figure 2. The manuscript reports a UCDPA–COME accuracy gap of 1.29 pp at severity 1 and 5.62 pp at severity 5.*

[![Top-1 accuracy by corruption family, averaged over five severity levels and three seeds.](assets/corruption_families.png)](assets/corruption_families.pdf)

*Figure 3. Results grouped by corruption family. The original plots label the uniform hybrid as `Tent-COME`; it corresponds to `Tent+COME` in the tables.*

### Efficiency

| Method | Runtime (s) | Optimizer steps |
|---|---:|---:|
| COME | 292.93 | 391 |
| UCDPA | 294.84 | 391 |

The manuscript reports **0.66% additional runtime** and approximately **1.6 MB additional peak GPU memory**. These are measurements for the reported run, not hardware-independent overhead guarantees.

*Source: Section 4.5. The percentage is preserved as reported; see the [timing note](docs/REPRODUCIBILITY.md#runtime-percentage) for the arithmetic based on the displayed timings.*

### Further analyses

[Additional results](docs/ADDITIONAL_RESULTS.md) reproduce the routing-score diagnostics, loss-scale normalization ablation, severity-3 baseline comparison, hyperparameter sensitivity, and batch-size study. Their experimental scopes are stated separately.

Machine-readable versions of **all eight manuscript tables** are included in [`results/`](results/).

## Reported experimental settings

| Setting | Value |
|---|---|
| Backbone | ImageNet-1k-pretrained ViT-B/16 |
| Target benchmark | ImageNet-C; 19 evaluated corruptions; five severity levels |
| Trainable parameters | LayerNorm scale and bias only |
| Optimizer | Adam |
| Learning rate | $2\times10^{-4}$ |
| Default batch size | 128 |
| Confidence threshold $\tau_c$ | 0.7 |
| Certainty threshold $\tau_u$ | 0.3 |
| Temperatures $T_c$, $T_u$ | 0.1, 0.1 |
| Hybrid coefficient $\lambda_{\mathrm{hyb}}$ | 0.03 |
| Consistency coefficient $\lambda_{\mathrm{cal}}$ | 0.02 |
| EMA coefficient $\beta$ | 0.99 |
| Loss-scale denominator stabilizer $\epsilon$ | $10^{-8}$ |
| Target labels | Evaluation only |

*Source: Sections 3–4.1. These reported settings do not replace an executable configuration. The supplied material does not specify all implementation details, including numeric class-weight clipping bounds.*

## Limitations and reproducibility

A prediction can be confident, evidentially certain, and still incorrect. The gate therefore does not guarantee correct pseudo-labels, convergence, or generalization. Batch-mean consistency does not guarantee sample-level calibration, and class-frequency safeguards do not establish robustness to arbitrary label shift.

The strongest evidence is for **ViT-B/16 on ImageNet-C**. The reported experiments do not isolate the dual-signal gate's benefit over separately tuned confidence-only and certainty-only gates.

**Important source issue:** the archive's audit flags a mismatch between the written evidence transformation/default gate parameters and the reported routing weights in Table 4, as well as the attribution of the evidence mapping to COME. This package preserves the paper and figures rather than silently changing either formulas or results. Resolving these questions requires the actual implementation, configuration, and logs. See [reproducibility notes](docs/REPRODUCIBILITY.md) and the [original supplied audit](docs/SOURCE_AUDIT.md).

An executable release requires the adaptation implementation, dependencies, checkpoints, and complete experiment configurations; these are not included in this documentation package.

## Citation

The entry below identifies the supplied camera-ready manuscript. It is not a verified final proceedings record.

```bibtex
@misc{shi2026ucdpa,
  title  = {{UCDPA}: Uncertainty-Calibrated Dual-Path Test-Time Adaptation},
  author = {Shi, Yuehan and Ye, Zhentong and Yu, Yingda and Tong, Guanchao and Gupta, Gaurav},
  year   = {2026},
  note   = {ACML 2026 camera-ready manuscript}
}
```
