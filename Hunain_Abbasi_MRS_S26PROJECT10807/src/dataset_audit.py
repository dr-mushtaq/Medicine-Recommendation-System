"""Transparent audit metrics for the merged educational training corpus."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd


def audit_bundle(data) -> dict[str, Any]:
    """Summarize label coverage, exact duplicates, and conflicting symptom vectors."""
    counts = data.targets.value_counts()
    # Hash rows as a vectorized DataFrame operation rather than materializing a
    # Python tuple for every feature in every row. This keeps audits practical
    # for the balanced 64k-row corpus. Hashes are audit identifiers, not model keys.
    signatures = pd.util.hash_pandas_object(data.features, index=False)
    patterns = pd.DataFrame({"signature": signatures, "target": data.targets.astype(str)})
    grouped = patterns.groupby("signature", sort=False).agg(
        row_count=("target", "size"),
        labels=("target", lambda values: sorted(set(values))),
    )
    conflict_rows = grouped[grouped["labels"].map(len) > 1]
    conflicts = int(len(conflict_rows))
    duplicate_patterns = int((grouped["row_count"] > 1).sum())
    conflict_examples = [
        {
            "pattern_sha256": __import__("hashlib").sha256(int(signature).to_bytes(8, "big")).hexdigest()[:16],
            "labels": labels,
            "row_count": int(row_count),
        }
        for signature, row_count, labels in conflict_rows.head(20).itertuples(index=True, name=None)
    ]
    single_example_conditions = int((counts == 1).sum())
    multi_example_conditions = int((counts >= 2).sum())
    profile_only = int((counts == 1).sum())
    return {
        "training_rows": int(len(data.features)),
        "condition_count": int(data.targets.nunique()),
        "symptom_feature_count": int(len(data.feature_names)),
        "unique_symptom_patterns": int(len(grouped)),
        "duplicate_pattern_groups": int(duplicate_patterns),
        "duplicate_rows_beyond_first": int((grouped["row_count"] - 1).clip(lower=0).sum()),
        "conflicting_pattern_groups": int(conflicts),
        "rows_in_conflicting_groups": int(conflict_rows["row_count"].sum()),
        "conflicting_pattern_examples": conflict_examples,
        "conditions_with_one_example": single_example_conditions,
        "conditions_with_two_or_more_examples": multi_example_conditions,
        "conditions_with_100_examples": int((counts == 100).sum()),
        "conditions_with_101_examples": int((counts == 101).sum()),
        "minimum_examples_per_condition": int(counts.min()),
        "maximum_examples_per_condition": int(counts.max()),
        "conditions_not_evaluable_in_a_holdout_split": profile_only,
        "clinical_validation_status": "No independent patient-level clinical validation cohort is bundled.",
        "evaluation_caveat": "A held-out split of generated or imported symptom profiles measures dataset consistency, not clinical diagnostic accuracy.",
    }


def audit_frame(audit: dict[str, Any]) -> pd.DataFrame:
    # This is a display table. Make every Value a string so list-valued detail
    # rows (for example conflicting-pattern examples) serialize cleanly to Arrow
    # alongside numeric and text metrics.
    rows = []
    for key, value in audit.items():
        display_value = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)
        rows.append({"Audit item": key.replace("_", " ").title(), "Value": display_value})
    return pd.DataFrame(rows, columns=["Audit item", "Value"])
