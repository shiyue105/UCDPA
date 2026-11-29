# Reproducibility and source notes

[Back to README](../README.md)

## What was used

This documentation package was prepared from `ACML_Camera_ready_final (1).zip`, specifically its `UCDPA_ACML2026_CameraReady_Final/` directory. The primary sources were `main.tex`, the 16-page `main.pdf`, the three original figure PDFs, and the audit already included in that archive.

The supplied archive describes its TeX as a reconstruction of an earlier supplied PDF, not the original author implementation. The README does not imply that this source archive contains the adaptation software.

The manuscript PDF and vector figures are copied unchanged. PNGs are raster exports of the original figure PDFs, not newly generated or scientifically corrected diagrams. All eight tabular datasets were transcribed directly from `main.tex`; numeric precision was retained. A source manifest records file hashes.

## What has and has not been checked

The documentation work checked source-to-table transcription, local asset paths, and visual readability of the figure exports. It did **not** rerun model adaptation, validate raw prediction records, independently audit the original code, or resolve publication metadata against a live proceedings page.

No experimental implementation, checkpoint, raw logits, or executable experiment configuration is present in the supplied archive. Their absence from this package does not establish whether they are available elsewhere.

## Evidence mapping and routing statistics

The supplied `audit/REFERENCE_AUDIT.md`, retained as [SOURCE_AUDIT.md](SOURCE_AUDIT.md), flags two related questions in Section B1:

1. The manuscript attributes its specific evidence transformation to COME, but the archive's audit reports that this transformation differs from the COME source it inspected.
2. Applying the manuscript's written transformation, class count, and default routing parameters yields a gate bound incompatible with the Table 4 means.

For clarity, the **archive's existing analysis**, not an experimental finding from this README, is summarized below.

The manuscript writes

$$
\tilde z_k=\frac{z_k}{\|z\|_2+1},\qquad
e_k=\exp(\operatorname{ReLU}(\tilde z_k))-1.
$$

Under these equations, the audit bounds total evidence by

$$
E=\sum_k e_k < (\mathrm e-1)\sqrt K.
$$

For $K=1000$, this gives $1-u<0.05153652$. With $\tau_c=0.7$, $\tau_u=0.3$, and $T_c=T_u=0.1$, the audit obtains $\gamma<0.073294$, whereas Table 4 reports means of **0.7040** and **0.2692**.

These statements cannot all describe the same computation without additional clarification. Possible sources of the discrepancy include the written transformation, an unreported scaling step, implementation settings, or the definition of the reported statistic. This package does not select a correction without the actual code and logs. No allegation about how the experiments were conducted is implied.

The evidence transformation is therefore not turned into an executable "reference implementation" here. Reported metrics are retained and identified as manuscript values, rather than presented as verified outputs of that transformation.

The source audit also records bibliography questions. Its external citations and historical verification claims were not independently revalidated during README preparation.

## Runtime percentage

Section 4.5 reports COME runtime **292.93 s**, UCDPA runtime **294.84 s**, and additional runtime **0.66%** over the same 391 optimizer steps. The README preserves all three values as written.

Using the displayed timings gives

$$
100\left(\frac{294.84}{292.93}-1\right)\approx0.6520\%,
$$

which rounds to **0.65%** at two decimal places. The timing logs should be checked to reconcile this small discrepancy; this documentation does not silently replace the manuscript's 0.66% claim.

## Original-figure notation

The framework figure uses `L_come` and `lambda_come` for the conservative hybrid. The main text instead uses `L_hyb` and `lambda_hyb`. The README follows the main text and explicitly identifies the original-figure notation.

The plots use the legend `Tent-COME`, while the table names the fixed hybrid `Tent+COME`. The README retains the original plots and explains this naming difference. The hybrid must not be conflated with the official Tent–COME baseline variant.

## Interpretation limits

The main accuracy and component-ablation comparisons average 19 corruptions, five severities, and three seeds. Additional comparisons use different scopes, including severity 3 or seed 0. They are documented separately.

Calibration improvement is empirical, not a correctness or coverage guarantee. The current manuscript does not isolate the dual-signal gate against separately tuned confidence-only and certainty-only routers. Class balancing is not proven robust to arbitrary label shift, and loss-value normalization does not match gradient norms.

The numeric values of the class-weight floor, clipping bounds, and optional disable criterion are not fully specified in the supplied source. Do not infer them from the README.

## Citation and licensing

The citation identifies the supplied camera-ready manuscript and its author order. Unverified proceedings fields are omitted. No software license was supplied in the source archive, and this documentation package does not assign one; reuse must respect the rights attached to the manuscript and any underlying code or benchmark data.
