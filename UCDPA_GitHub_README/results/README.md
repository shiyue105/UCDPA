# Paper-reported result tables

[Back to README](../README.md)

Transcribed directly from the supplied `main.tex`; no experimental recomputation. Numeric precision is retained. CSV uses UTF-8.

- [Table 1: accuracy](table_01_accuracy.csv) — ImageNet-C, ViT-B/16, 19 corruptions, five severities, three seeds; accuracy in percent.
- [Table 2: calibration](table_02_calibration.csv) — Calibration and correct-versus-incorrect error detection, as reported in manuscript Table 2; ECE/MCE/AUROC in percent.
- [Table 3: ablation](table_03_ablation.csv) — 19 corruptions, five severities, three seeds; Change in percentage points relative to full UCDPA.
- [Table 4: routing](table_04_routing.csv) — Post-hoc routing diagnostics; unresolved formula-to-result consistency issue. See docs/REPRODUCIBILITY.md.
- [Table 5: normalization](table_05_normalization.csv) — Full ImageNet-C stream, seed 0; accuracy, ECE, and AUROC in percent.
- [Table 6: additional](table_06_additional.csv) — 19 corruptions, severity 3, seed 0; all metrics in percent.
- [Table 7: sensitivity](table_07_sensitivity.csv) — Five representative corruptions, severity 3, seed 0; ALL numerical columns contain accuracy, not parameter values.
- [Table 8: batch](table_08_batch.csv) — Severity 3, seed 0, as stated in caption; exact corruption subset is not specified. Time is seconds.

[Combined JSON](reported_tables.json) contains all eight tables with their source labels.
