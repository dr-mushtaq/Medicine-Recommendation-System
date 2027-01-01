# Legacy synthetic training augmentation (pre-1.3.0)

> This describes the superseded 13,925-row CSV generated from the old merged corpus. It is no longer the app's active training source. See `DATASET_README.md` for the active archive.

This page documents an earlier generated CSV and is retained only as historical provenance. It is not the active training source and is not consumed by the runtime. The current source is `Training_synthetic_augmented.zip`, documented in `DATASET_README.md`.

It preserves the current merged rows and adds deterministic symptom-subset variants for labels with fewer than five unique records. Every row has an `_record_origin` field:

- `existing_merged_record`: row already present in the current merged catalog.
- `synthetic_symptom_subset`: a generated subset of symptoms from the same label's existing profile.

The synthetic rows are **not observed patient records, not clinical evidence, and not validated diagnostic training data**. The old CSV described here was formerly loaded by the app. Release 1.3.0 supersedes it with the user-supplied balanced archive and a newly trained calibrated Random Forest.

Some labels cannot reach five unique rows because their source profile contains too few distinct symptoms. The companion `synthetic_augmentation_metadata.json` records the exact per-label outcome and source provenance.

Historical regeneration command (for the old corpus only):

```bash
PYTHONPATH=. python3 scripts/build_synthetic_training.py
```
