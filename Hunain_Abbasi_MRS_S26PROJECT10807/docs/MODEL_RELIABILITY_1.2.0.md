# MediGuide 1.2.0 — prediction reliability changes

> Historical model revision. The 1.2.0 counts and 114-label training scope were superseded in 1.3.0; see the current `MODEL_CARD.md` and dataset audit.

## Implemented

- The production Random Forest is now trained only on the 114 labels with at least five original, non-augmented examples. The other 533 catalogue labels remain reference-only and are not emitted as ML predictions.
- Random Forest probabilities are sigmoid-calibrated using three-fold `StratifiedGroupKFold`. Exact duplicate symptom vectors are grouped so the same vector cannot appear in both sides of a calibration fold.
- The RF artifact records its data fingerprint, feature schema, supported class set, training scope, calibration method, and the fact that its source examples are generated educational data.
- The ML abstention screen scales its minimum score and top-two margin to the number of eligible classes. This replaces a fixed 0.28 threshold that was inappropriate for a 114-class output space. These are conservative engineering gates, not clinically validated decision thresholds.
- The Random Forest and dataset-profile ranker are compared. A strong profile-only match may be shown only as an explicitly uncalibrated symptom-profile overlap. When both methods produce different specific top labels, MediGuide abstains and explains the disagreement.
- Added a profile-space novelty/ambiguity screen as a heuristic out-of-distribution proxy. Inputs with no recognized features or weak similarity to supported profiles are withheld; this is not a formally validated OOD detector.
- Nonspecific results retain non-ranked candidate patterns and explain why the system withheld a specific result.
- Follow-up questions now prioritize onset/continuity, severity, and symptom progression, in addition to condition-profile features.
- Result UI continues to distinguish overlap from likelihood and displays the reason when a result is withheld or comes from a profile-only fallback.
- Added an aggregate-only PSI feature-prevalence drift utility with a minimum sample-size guard; it stores no patient-level records.

## Important limitations

The bundled data contains generated/model-development examples and imported symptom profiles, not real patient outcomes. Sigmoid calibration and grouped cross-validation can improve internal consistency on this corpus, but cannot establish clinical calibration, diagnostic accuracy, sensitivity, or safety in patients. The profile ranker and Random Forest also share the same underlying data, so their agreement is not independent validation.

No external clinical validation, clinician review, or regulatory assessment is claimed. The drift utility is an offline operational signal and is not wired to automatically retrain or alter deployed models. Do not use this release to diagnose, triage, or guide treatment. Before any clinical deployment, evaluate a sufficiently sized, de-identified, clinician-labelled external cohort and complete condition-level clinical governance. See `VALIDATION_PLAN.md` and `PRODUCT_CLAIM.md`.
