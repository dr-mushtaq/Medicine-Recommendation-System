"""Train the supported-label calibrated RF artifact for MediGuide.

The bundled data is generated educational data, not patient-level clinical
evidence. This command improves software/model consistency only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rf_predictor import train_on_data_bundle  # noqa: E402


def main() -> int:
    metadata = train_on_data_bundle()
    print(json.dumps({
        "model_name": metadata["model_name"],
        "supported_classes": metadata["class_count"],
        "excluded_low_support_classes": metadata["excluded_low_support_count"],
        "training_rows": metadata["train_rows"],
        "calibration": metadata["calibration"],
        "clinical_status": metadata["clinical_status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
