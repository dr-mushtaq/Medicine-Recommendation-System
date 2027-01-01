# External validation plan

1. Assemble 300–500 de-identified cases with clinician gold labels (condition, urgency, serious-condition flag), sampled from the intended deployment population and with enough cases for serious-condition subgroup analysis. Use `validation/external_cases_TEMPLATE.csv`.
2. Run `python scripts/evaluate_external_validation.py cases.csv --out report.json`.
3. Report: top-1/top-3 on ranked cases, abstention rate, per-condition sensitivity/specificity/precision, Brier score, ECE, AUROC/AUPRC where evaluable, **sensitivity for serious conditions**, **false-reassurance rate among specific outputs**, serious-case abstention, and emergency-screen recall.
4. Break results down by age band and sex where numbers allow; record failure cases. The runner computes calibration metrics on raw calibrated-RF scores separately from the ensemble abstention policy.
5. Update `MODEL_CARD.md` with the real numbers and the dataset description. Until then, no real-world performance claim may be made.
6. Clinician review of each condition and its displayed support information before any clinical use. The 1.3.0 archive includes all 647 labels but supplies no clinical validation; source-review status remains in `models/condition_evidence.csv`.


The 1.3.0 training artifact uses grouped calibration folds that keep identical symptom vectors together. This addresses one form of data leakage only; it does not substitute for patient-level grouping (the bundled data has no patient identifiers) or external clinical validation. The 64,744-row archive is synthetic/generated and has 50 conflicting symptom-vector groups; the model must not be described as clinically valid on the basis of its balanced class counts.
