from src.monitoring import feature_prevalence_drift


def test_feature_drift_flags_large_prevalence_shift():
    report = feature_prevalence_drift(
        {"cough": 0.10, "fever": 0.20},
        {"cough": 0.80, "fever": 0.20},
        current_sample_size=500,
    )
    assert report["status"] == "evaluated"
    assert report["features"][0]["feature"] == "cough"
    assert report["features"][0]["band"] == "significant"


def test_feature_drift_withholds_small_sample_interpretation():
    report = feature_prevalence_drift(
        {"cough": 0.10}, {"cough": 0.80}, current_sample_size=20, minimum_sample_size=100
    )
    assert report["status"] == "insufficient_data"
    assert report["features"] == []
