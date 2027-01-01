# 647-Label Catalog Coverage Audit (v1.3.0)

Generated from the active balanced archive and separate condition-support tables.

- Catalog labels: **647**
- Active synthetic training rows: **64,744**
- Labels with 100 training examples: **603**
- Labels with 101 training examples: **44**
- Labels meeting the model-training floor: **647**
- Normalized symptom features: **1,495**

## Separate content coverage

| Field | Labels populated | Labels missing |
|---|---:|---:|
| Description | 114 | 533 |
| Precautions | 114 | 533 |
| Diet | 7 | 640 |
| Medication reference | 647 | 0 |

The full row-level export is in `catalog_coverage_audit.csv`. The medication reference table was expanded from the user-supplied `medications.csv` (647 conditions, 873 listed entries); the 114 prior condition entries were unchanged and 533 conditions gained references. Some entries are generic care guidance or clinician-directed cautions rather than named medicines. They are displayed as supplied, are not independently clinically validated by this change, and must not be interpreted as prescriptions. Age, emergency, and low-evidence display safeguards remain in effect. The supplied training archive contains symptom features and labels only; it does not add descriptions, precautions, diet, or medication evidence. All training rows are treated as synthetic and are not patient outcomes or clinical evidence.
