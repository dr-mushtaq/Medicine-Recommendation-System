# Model card — MediGuide 1.3.0 (KB 2026.11-r1)

See the current [model card](../MODEL_CARD.md) for intended use, data counts, training provenance, safeguards, and limitations.

The 1.3.0 archive has 64,744 synthetic training rows across 647 condition labels (100 rows for 603 labels; 101 for 44), with 1,495 symptom features. All labels are available to the educational model, but none is clinically validated by this change. The archive has no row-level provenance and is treated as synthetic based on its supplied filename. Fifty feature vectors have conflicting condition labels; see `../models/DATASET_AUDIT_REPORT.md`.
