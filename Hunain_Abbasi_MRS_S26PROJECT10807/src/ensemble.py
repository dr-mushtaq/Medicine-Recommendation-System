"""Conservative multi-route prediction with explicit disagreement abstention.

The RF and dataset-profile rankers share the bundled corpus. Their agreement is
only an internal consistency check, never independent clinical validation.
"""
from __future__ import annotations

from typing import Any

from .kb_predictor import DiseasePrediction, KnowledgeBasePredictor
from .clinical_filters import NONSPECIFIC_LABEL
from .data_pipeline import normalize_key
from .ops import track_event


class EnsemblePredictor:
    """Use route agreement as a consistency gate; abstain on material disagreement."""

    def __init__(self, rf=None, tensorflow=None, kb: KnowledgeBasePredictor | None = None, profile=None, class_support=None, min_class_support: int = 5):
        self.rf = rf
        self.tensorflow = tensorflow
        self.profile = profile
        self.kb = kb or KnowledgeBasePredictor()
        self.class_support = {normalize_key(k): int(v) for k, v in (class_support or {}).items()}
        self.min_class_support = int(min_class_support)
        if tensorflow is not None and not getattr(tensorflow, "is_fallback", False):
            self.model_name = "TensorFlow + Random Forest + dataset-profile consistency-gated ranker"
        elif rf is not None:
            self.model_name = "Random Forest + dataset-profile consistency-gated ranker"
        elif profile is not None:
            self.model_name = "Support-filtered dataset-profile fallback → KnowledgeBase"
        else:
            self.model_name = "KnowledgeBase (fallback; trained ML models unavailable)"
        self.is_fallback = tensorflow is None or bool(getattr(tensorflow, "is_fallback", False))

    @staticmethod
    def _with_route(pred, route: str):
        try:
            object.__setattr__(pred, "route", route)
        except Exception:
            pass
        return pred

    @staticmethod
    def _is_specific(pred) -> bool:
        return bool(pred is not None and not getattr(pred, "forced_nonspecific", False)
                    and normalize_key(getattr(pred, "disease", "")) != normalize_key(NONSPECIFIC_LABEL))

    @staticmethod
    def _abstain(candidates, reasons, **context):
        names = []
        for prediction in candidates:
            if prediction is None:
                continue
            disease = str(getattr(prediction, "disease", ""))
            if disease and normalize_key(disease) != normalize_key(NONSPECIFIC_LABEL):
                names.append(disease)
            for name, _score in getattr(prediction, "alternatives", ())[:3]:
                if name and normalize_key(name) != normalize_key(NONSPECIFIC_LABEL):
                    names.append(str(name))
        unique = []
        seen = set()
        for name in names:
            key = normalize_key(name)
            if key not in seen:
                seen.add(key)
                unique.append(name)
        alternatives = ((NONSPECIFIC_LABEL, 0.0),) + tuple((name, 0.0) for name in unique[:5])
        return DiseasePrediction(
            disease=NONSPECIFIC_LABEL, confidence=0.0, alternatives=alternatives,
            forced_nonspecific=True, route="consistency-gate abstention",
            uncertainty_reasons=tuple(reasons), abstained=True, **context,
        )

    def _has_minimum_support(self, prediction) -> bool:
        if not self.class_support or getattr(prediction, "forced_nonspecific", False):
            return True
        label = normalize_key(getattr(prediction, "disease", ""))
        return self.class_support.get(label, 0) >= self.min_class_support

    def _check_rf_profile(self, rf_pred, symptoms, top_k, kwargs):
        """Require same top label from two different algorithms over the same corpus."""
        if self.profile is None:
            return self._with_route(rf_pred, "random-forest only (profile check unavailable)"), False
        profile_pred = self.profile.predict(symptoms, top_k=top_k, **kwargs)
        if not self._is_specific(rf_pred) and self._is_specific(profile_pred):
            reasons = tuple(getattr(profile_pred, "uncertainty_reasons", ()) or ()) + (
                "The Random Forest route withheld a top label, so this shows the closest dataset symptom-profile overlap.",
            )
            try:
                object.__setattr__(profile_pred, "uncertainty_reasons", reasons)
            except Exception:
                pass
            return self._with_route(profile_pred, "dataset-profile fallback after RF abstention (uncalibrated)"), False
        if not self._is_specific(profile_pred):
            if self._is_specific(rf_pred):
                reasons = tuple(getattr(rf_pred, "uncertainty_reasons", ()) or ()) + (
                    "The symptom-profile check found limited overlap; showing the Random Forest ranking with caution.",
                )
                try:
                    object.__setattr__(rf_pred, "uncertainty_reasons", reasons)
                except Exception:
                    pass
                return self._with_route(rf_pred, "random-forest ranking (weak profile overlap)"), False
            return self._abstain(
                [rf_pred, profile_pred],
                ["The symptom-profile method did not find a sufficiently specific pattern.",
                 "The system needs more clinical information before showing a specific pattern."],
                age_group=kwargs.get("age_group"), sex=kwargs.get("sex"), pregnancy=kwargs.get("pregnancy"),
            ), True
        if normalize_key(rf_pred.disease) != normalize_key(profile_pred.disease):
            reasons = tuple(getattr(rf_pred, "uncertainty_reasons", ()) or ()) + (
                f"The dataset-profile method ranked {profile_pred.disease} highest while Random Forest ranked {rf_pred.disease} highest.",
                "Adding more specific symptoms can help narrow these candidates.",
            )
            try:
                object.__setattr__(rf_pred, "uncertainty_reasons", reasons)
            except Exception:
                pass
            return self._with_route(rf_pred, "random-forest ranking (profile disagreed)"), False
        return self._with_route(rf_pred, "random-forest + profile concordance (same corpus)"), False

    def predict(self, symptoms, top_k: int = 3, **kwargs) -> DiseasePrediction:
        # Neural inference is optional. When enabled, require agreement with the
        # production RF/profile routes before returning a specific prediction.
        if self.tensorflow is not None and not getattr(self.tensorflow, "is_fallback", False):
            try:
                tf_pred = self.tensorflow.predict(symptoms, top_k=top_k, **kwargs)
                if self.rf is not None and self.profile is not None:
                    rf_pred = self.rf.predict(symptoms, top_k=top_k, **kwargs)
                    checked_rf, abstained = self._check_rf_profile(rf_pred, symptoms, top_k, kwargs)
                    if abstained:
                        return checked_rf
                    if self._is_specific(tf_pred) and self._has_minimum_support(tf_pred):
                        if normalize_key(tf_pred.disease) == normalize_key(rf_pred.disease):
                            return self._with_route(tf_pred, "tensorflow + RF + profile concordance (same corpus)")
                        reasons = tuple(getattr(tf_pred, "uncertainty_reasons", ()) or ()) + (
                            f"TensorFlow ranked {tf_pred.disease} highest while Random Forest ranked {rf_pred.disease} highest.",
                            "Showing the top neural candidate alongside an uncertainty note; add more symptoms to narrow this down.",
                        )
                        try:
                            object.__setattr__(tf_pred, "uncertainty_reasons", reasons)
                        except Exception:
                            pass
                        return self._with_route(tf_pred, "tensorflow ranking (RF disagreed)")
                    # A nonspecific or under-supported neural result does not
                    # block a separately checked classical route.
                elif self._is_specific(tf_pred) and self._has_minimum_support(tf_pred):
                    return self._with_route(tf_pred, "tensorflow primary")
                if self._is_specific(tf_pred) and self._has_minimum_support(tf_pred):
                    return self._with_route(tf_pred, "tensorflow primary")
            except Exception as exc:
                track_event("prediction_route_failed", route="tensorflow", error_type=type(exc).__name__)

        if self.rf is not None:
            try:
                rf_pred = self.rf.predict(symptoms, top_k=top_k, **kwargs)
                if self._has_minimum_support(rf_pred):
                    checked, abstained = self._check_rf_profile(rf_pred, symptoms, top_k, kwargs)
                    if not abstained:
                        return checked
                    return checked
                return self._abstain([rf_pred], [
                    "The leading condition does not meet the minimum training-support requirement.",
                    "The system is withholding a specific result because the available examples are too limited."
                ], age_group=kwargs.get("age_group"), sex=kwargs.get("sex"), pregnancy=kwargs.get("pregnancy"))
            except Exception as exc:
                track_event("prediction_route_failed", route="random_forest", error_type=type(exc).__name__)

        if self.profile is not None:
            try:
                pred = self.profile.predict(symptoms, top_k=top_k, **kwargs)
                return self._with_route(pred, "expanded-dataset profile fallback (uncalibrated)")
            except Exception as exc:
                track_event("prediction_route_failed", route="dataset_profile", error_type=type(exc).__name__)

        pred = self.kb.predict(symptoms, top_k=top_k, **kwargs)
        return self._with_route(pred, "knowledge-base fallback (heuristic)")

    def validate_compatibility(self, data: Any = None) -> None:
        """Fail closed when a loaded prediction route disagrees with the active dataset."""
        if data is None:
            return
        if self.rf is not None:
            validator = getattr(self.rf, "validate_compatibility", None)
            if callable(validator):
                validator(data)
        expected_features = list(getattr(data, "feature_names", []) or [])
        expected_classes = sorted(str(value) for value in getattr(data, "targets", []).unique()) if hasattr(getattr(data, "targets", None), "unique") else []
        if self.tensorflow is not None and not getattr(self.tensorflow, "is_fallback", False):
            if list(getattr(self.tensorflow, "feature_names", [])) != expected_features:
                raise ValueError("TensorFlow feature space does not match the active dataset.")
            actual_classes = sorted(str(value) for value in getattr(self.tensorflow, "class_names", []))
            if expected_classes and actual_classes != expected_classes:
                raise ValueError("TensorFlow classes do not match the active dataset.")
        if self.profile is not None and expected_features:
            if list(getattr(self.profile, "feature_names", [])) != expected_features:
                raise ValueError("Dataset-profile feature space does not match the active dataset.")
