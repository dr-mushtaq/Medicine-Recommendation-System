"""Score MediGuide against a clinician-labelled, de-identified case set.

Usage:  python scripts/evaluate_external_validation.py validation/my_cases.csv [--out report.json]

CSV columns: see validation/external_cases_TEMPLATE.csv. `clinician_label` is the gold condition,
`clinician_urgency` is one of emergency/same_day/routine/monitor, `serious_condition` is 1 when the
gold condition is one that must never be falsely reassured about.

Reports top-1/top-3 on cases the tool chose to rank, eligible-case abstention, per-condition sensitivity/specificity,
Brier score, ECE, AUROC/AUPRC where evaluable, serious-condition coverage, false reassurance among specific outputs,
emergency-screen recall, and age/sex subgroup summaries. The repository ships NO real cases; results are only as
good as the independent clinician-labelled set you supply (aim for 300-500 cases).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline import load_data_bundle, normalize_key  # noqa: E402
from src.ensemble import EnsemblePredictor  # noqa: E402
from src.kb_predictor import KnowledgeBasePredictor  # noqa: E402
from src.nlp import SymptomMapper  # noqa: E402
from src.profile_predictor import DatasetProfilePredictor  # noqa: E402
from src.safety import TriageLevel, triage_message  # noqa: E402
from src.evaluation import brier_score, expected_calibration_error  # noqa: E402


def build_predictor(data):
    rf = None
    try:
        from src.rf_predictor import RandomForestPredictor
        rf = RandomForestPredictor.load()
        rf.validate_compatibility(data)
    except Exception:
        rf = None
    support = data.targets.value_counts().to_dict()
    return EnsemblePredictor(rf=rf, kb=KnowledgeBasePredictor(), profile=DatasetProfilePredictor(data), class_support=support), rf


def evaluate(cases: pd.DataFrame) -> dict:
    data = load_data_bundle()
    predictor, rf = build_predictor(data)
    mapper = SymptomMapper(data.feature_names)
    rows = []
    calibration_truth: list[str] = []
    calibration_probabilities: list[np.ndarray] = []
    calibration_classes = [str(value) for value in rf.model.classes_] if rf is not None else []
    calibration_class_lookup = {normalize_key(value): value for value in calibration_classes}
    for _, case in cases.iterrows():
        text = str(case["symptoms"])
        mapped, _ = mapper.map_text(text)
        triage = triage_message(text, mapped)
        gold = normalize_key(case["clinician_label"])
        item = {"case_id": case.get("case_id", str(len(rows) + 1)), "gold": gold, "serious": int(float(case.get("serious_condition", 0) or 0)),
                "gold_urgency": str(case.get("clinician_urgency", "")), "emergency_flagged": triage.level is TriageLevel.EMERGENCY,
                "ranked": False, "top1": False, "top3": False, "abstained": False,
                "emergency_blocked": bool(triage.level is TriageLevel.EMERGENCY),
                "rank_eligible": False, "predicted": ""}
        if not item["emergency_flagged"] and len(mapped) >= 2:
            item["rank_eligible"] = True
            pred = predictor.predict(
                mapped, age_group=case.get("age_group") or None, sex=case.get("sex") or None,
                pregnancy=case.get("pregnancy") or None, duration_days=case.get("duration_days") or None,
                severity=case.get("severity") or None, apply_clinical=True,
            )
            item["abstained"] = bool(getattr(pred, "forced_nonspecific", False))
            names = [normalize_key(data.canonical_disease(n)) for n, _ in pred.alternatives if n]
            item["predicted"] = normalize_key(data.canonical_disease(pred.disease)) if not item["abstained"] else ""
            if not item["abstained"]:
                item.update(ranked=True, top1=bool(names) and names[0] == gold, top3=gold in names[:3])

            # Evaluate calibrated RF probabilities separately from the ensemble's
            # abstention policy. This exposes calibration drift on an independent
            # labelled cohort; it does not make the scores clinical probabilities.
            if rf is not None and gold in calibration_class_lookup:
                probabilities = np.asarray(rf.model.predict_proba(rf.vectorize(mapped))[0], dtype=float)
                calibration_truth.append(calibration_class_lookup[gold])
                calibration_probabilities.append(probabilities)
        elif not item["emergency_flagged"]:
            item["abstained"] = True
        rows.append(item)
    df = pd.DataFrame(rows)
    ranked = df[df.ranked]
    eligible = df[df.rank_eligible]
    serious = df[df.serious == 1]
    serious_eligible = serious[serious.rank_eligible]
    serious_resolved = serious[~serious.abstained & ~serious.emergency_flagged]
    emergencies = df[df.gold_urgency.str.lower() == "emergency"]

    classwise = []
    if calibration_truth and calibration_classes:
        predicted = [calibration_classes[int(np.argmax(row))] for row in calibration_probabilities]
        for label in sorted(set(calibration_truth) | set(predicted)):
            tp = sum(t == label and p == label for t, p in zip(calibration_truth, predicted))
            fn = sum(t == label and p != label for t, p in zip(calibration_truth, predicted))
            fp = sum(t != label and p == label for t, p in zip(calibration_truth, predicted))
            tn = len(calibration_truth) - tp - fn - fp
            classwise.append({
                "condition": label, "support": tp + fn,
                "sensitivity": tp / (tp + fn) if tp + fn else None,
                "specificity": tn / (tn + fp) if tn + fp else None,
                "precision": tp / (tp + fp) if tp + fp else None,
            })

    probability_metrics = {"n": len(calibration_truth), "brier_score": None, "expected_calibration_error": None,
                          "macro_auprc": None, "note": "Requires a real independent clinician-labelled cohort; omitted when no supported labels are available."}
    if calibration_truth and calibration_classes:
        matrix = np.vstack(calibration_probabilities)
        probability_metrics["brier_score"] = brier_score(calibration_truth, matrix, calibration_classes)
        probability_metrics["expected_calibration_error"] = expected_calibration_error(calibration_truth, matrix, calibration_classes)
        encoded = np.asarray([[int(label == cls) for cls in calibration_classes] for label in calibration_truth], dtype=int)
        aps = []
        aucs = []
        for index in range(len(calibration_classes)):
            if encoded[:, index].min() != encoded[:, index].max():
                aps.append(float(average_precision_score(encoded[:, index], matrix[:, index])))
                aucs.append(float(roc_auc_score(encoded[:, index], matrix[:, index])))
        probability_metrics["macro_auprc"] = float(np.mean(aps)) if aps else None
        probability_metrics["macro_auprc_classes"] = len(aps)
        probability_metrics["macro_auroc_ovr"] = float(np.mean(aucs)) if aucs else None
        probability_metrics["macro_auroc_classes"] = len(aucs)

    subgroup_metrics = {}
    for field in ("age_group", "sex"):
        if field in cases.columns:
            for value, subset in df.join(cases[[field]].reset_index(drop=True)).groupby(field):
                if str(value).strip() and len(subset) >= 10:
                    subgroup_metrics[f"{field}:{value}"] = {
                        "n": int(len(subset)),
                        "abstention_rate": float(subset.loc[subset.rank_eligible, "abstained"].mean()) if subset.rank_eligible.any() else None,
                        "top3_on_ranked": float(subset.loc[subset.ranked, "top3"].mean()) if subset.ranked.any() else None,
                    }

    return {
        "n_cases": int(len(df)),
        "ranked_cases": int(len(ranked)),
        "rank_eligible_cases": int(len(eligible)),
        "abstention_rate_among_rank_eligible": float(eligible.abstained.mean()) if len(eligible) else None,
        "top1_on_ranked": float(ranked.top1.mean()) if len(ranked) else None,
        "top3_on_ranked": float(ranked.top3.mean()) if len(ranked) else None,
        "per_condition_metrics": classwise,
        "probability_metrics_on_supported_labels": probability_metrics,
        "serious_cases": int(len(serious)),
        "serious_sensitivity_top3_or_emergency_flag": float((serious.top3 | serious.emergency_flagged).mean()) if len(serious) else None,
        "serious_case_abstention_rate_among_rank_eligible": float(serious_eligible.abstained.mean()) if len(serious_eligible) else None,
        "unsupported_gold_label_count": int(sum(normalize_key(value) not in calibration_class_lookup for value in cases["clinician_label"].astype(str))) if rf is not None else None,
        "false_reassurance_rate_among_specific_non_emergency_outputs": float((~serious_resolved.top3).mean()) if len(serious_resolved) else None,
        "emergency_screen_recall": float(emergencies.emergency_flagged.mean()) if len(emergencies) else None,
        "subgroup_metrics": subgroup_metrics,
        "note": "Use only independent clinician-labelled patient cases. Calibration metrics assess raw RF scores; the model and bundled training data are not clinically validated.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases")
    parser.add_argument("--out")
    args = parser.parse_args()
    report = evaluate(pd.read_csv(args.cases, dtype=str).fillna(""))
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
