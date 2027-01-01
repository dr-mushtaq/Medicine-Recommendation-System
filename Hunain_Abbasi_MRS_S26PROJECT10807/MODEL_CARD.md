# MediGuide model card (release 1.3.0)

## Intended use

Educational symptom-pattern exploration and appointment preparation. MediGuide is not a diagnostic device, validated triage system, prescribing aid, or substitute for a licensed clinician.

## Data and current model

- Active training source: `models/Training_synthetic_augmented.zip`.
- 64,744 rows, 647 condition labels, and 1,495 symptom features. There are 100 rows for 603 labels and 101 rows for 44 labels.
- The archive has no per-row provenance fields. Given its supplied name, all rows are treated as synthetic/generated model-development examples, not patient records or verified clinical observations.
- Every label meets the configured five-row model-training floor. This makes each label available to the educational classifier; it does **not** make any condition clinically validated.
- There are 50 symptom vectors that appear under multiple condition labels (108 rows total). They remain a known ambiguity and are reported in `models/DATASET_AUDIT_REPORT.md`.
- Condition descriptions, precautions, diet and medication notes remain separate support data. They are not supplied by the training archive, and coverage is incomplete.

## Inference and safeguards

The default path is confirmed symptom extraction, calibrated Random Forest ranking, dataset-profile consistency screening, clinical/context filters, and emergency-pattern checks. Conflicting ranking methods may abstain. Results describe pattern overlap only; scores are not probabilities. Thresholds and internal calibration are engineering measures and are not clinical validation.

Dataset-sourced medicine notes are shown by default only when a specific, adequately supported adult, non-emergency result has matching notes. They remain hidden for children, emergency-pattern labels, low-evidence outputs, and conditions with no medicine notes. The notes do not provide dose, interaction, allergy, pregnancy, or suitability assessment. Set `MEDIGUIDE_SHOW_MEDICATIONS=0` to disable them.

## Performance and limitations

`models/evaluation_report.md` reports a grouped synthetic holdout baseline: top-1 16.14%, top-3 17.10%, macro F1 0.1621 across 647 labels. This bounded baseline is not the active calibrated artifact; its low scores indicate weak separation even within the supplied archive. These metrics measure internal dataset consistency only—not clinical accuracy, sensitivity for serious conditions, or false-reassurance risk. No independent patient-level validation, clinician adjudication, subgroup evaluation, or regulatory assessment is bundled.

Free-text extraction can miss or mis-map symptoms; similar conditions can share symptom patterns; source coverage and medicine notes are incomplete; the app is English-only. Do not use it to diagnose, rule out conditions, assess emergencies, or choose treatment.
