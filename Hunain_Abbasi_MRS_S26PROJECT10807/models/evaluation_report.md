# v1.3.0 grouped synthetic holdout benchmark

## Dataset

- 64,744 synthetic/generated examples; 647 labels; 1,495 binary symptom features.
- 50 symptom vectors appear under multiple labels (108 rows in those conflicting groups).
- The archive has no row-level provenance. No patient-level outcomes or independent clinical validation are included.

## Benchmark protocol and results

The audit uses a per-label 20% holdout of unique symptom vectors and removes all rows sharing a held-out vector from training. It evaluates a bounded 40-tree Random Forest baseline (maximum depth 16, at most 256 leaves per tree, minimum leaf size 3), not the active calibrated Random Forest artifact.

| Measure | Result |
|---|---:|
| Training rows | 51,817 |
| Held-out unique patterns | 12,927 |
| Labels evaluated | 647 |
| Top-1 accuracy | 16.14% |
| Top-3 accuracy | 17.10% |
| Macro F1 | 0.1621 |
| Weighted F1 | 0.1622 |

These are internal results on generated data, not estimates of clinical accuracy, patient-level calibration, emergency sensitivity, or safety. The low top-1/top-3 separation is a warning that this archive provides weak class separation even on its own synthetic benchmark. Do not use these results to justify clinical use or treatment decisions.

Full per-label audit details are in `dataset_audit_report.json`; the reproducible command is `uv run python scripts/audit_dataset.py --evaluate`.
