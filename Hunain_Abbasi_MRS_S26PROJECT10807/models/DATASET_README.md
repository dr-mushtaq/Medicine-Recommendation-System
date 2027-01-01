# Active MediGuide training data

## Runtime corpus

The app reads `Training_synthetic_augmented.zip`, a compressed archive containing one CSV. The archive has 64,744 rows, 647 condition labels, and 1,495 binary symptom features. Counts are 100 examples for 603 labels and 101 examples for 44 labels. All 647 labels meet the configured five-row model-training floor.

The archive has no per-row provenance columns. Because it was supplied as a synthetic-augmented file, the project treats every row as synthetic/generated model-development data. Row counts do not indicate patient frequency, clinical validity, or diagnostic performance. Fifty symptom vectors appear with conflicting labels (108 rows total); see `DATASET_AUDIT_REPORT.md`.

## Separate condition-support files

`description.csv`, `medications.csv`, `precautions_df.csv`, `diets.csv`, `workout_df.csv`, and `condition_evidence.csv` remain separate from the classifier archive. The medication table now has entries for all 647 condition labels, based on the user-supplied `medications.csv`; 533 labels gained entries while 114 existing entries matched and were preserved. Some entries are general care guidance or clinician-directed cautions, not specific medicine names. They are informational references, not prescriptions or independently validated treatment guidance. Medication notes remain subject to the app’s age, emergency, and evidence safeguards. Descriptions, precautions, and diet data retain their existing incomplete coverage.

## Previous sources

`Training.csv` and `diseases_and_symptoms.csv` are retained for provenance/recovery only. They are not loaded by the active runtime. The older extracted synthetic CSV was removed; the supplied ZIP is the sole active balanced training corpus.

## Training and evaluation

The app does not train at startup. Rebuild the calibrated Random Forest with `uv run python scripts/train_reliable_model.py`. `uv run python scripts/audit_dataset.py --evaluate` regenerates the grouped synthetic holdout report. Neither generated-data metrics nor internal calibration establish patient-level clinical validity; independent, clinician-labeled validation is still required.
