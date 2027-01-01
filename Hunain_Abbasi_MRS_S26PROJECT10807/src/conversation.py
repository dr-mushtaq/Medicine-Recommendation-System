"""Multi-turn conversational policy for the Streamlit medical-assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import (
    CONFIDENCE_THRESHOLD,
    LOW_EVIDENCE_LABEL,
    MEDICATION_DATASET_WARNING,
    MEDICATION_DISPLAY_WARNING,
    MIN_SYMPTOMS_FOR_PREDICTION,
    SHOW_MEDICATIONS,
)
from .clinical_filters import (
    NONSPECIFIC_LABEL,
    should_show_lifestyle,
    should_show_medications,
)
from .data_pipeline import DataBundle, display_symptom, normalize_key
from .nlp import ExtractionResult, HuggingFaceSymptomExtractor
from .predictor import DiseasePrediction
from .enhancements import interaction_warnings
from .evidence import (
    TIER_LOW_EVIDENCE,
    TIER_NONSPECIFIC,
    evidence_tier,
    relative_phrase,
    strength_label,
    tier_explanation,
    tier_heading,
)
from .explain import explain_condition


EMERGENCY_FEATURES = {
    normalize_key(feature)
    for feature in (
        "chest pain",
        "breathlessness",
        "slurred speech",
        "weakness of one body side",
        "weakness in limbs",
        "coma",
        "coughing up blood",
        "vomiting blood",
        "loss of consciousness",
        "facial drooping",
        "severe chest pressure",
    )
}

EMERGENCY_PHRASES = (
    "severe chest pressure", "blue lips", "sudden confusion", "facial drooping",
    "seizure", "uncontrolled bleeding", "suicidal thoughts", "suicide",
    "severe allergic reaction", "sudden vision loss", "cannot breathe",
    # Neurological / Stroke / Meningitis
    "worst headache of my life", "thunderclap headache", "cannot speak",
    "slurred speech", "loss of consciousness", "passed out", "blacked out",
    "stiff neck with high fever", "sudden numbness", "weakness on one side",
    # Respiratory / Cardiac
    "coughing up blood", "coughing blood", "blood in sputum", "gasping for air",
    "stridor", "crushing chest pain", "chest pain radiating to arm",
    "chest pain radiating to jaw", "throat closing", "tongue swelling", "swollen tongue",
    # Hemorrhage / Acute Abdomen / Sepsis
    "vomiting blood", "throwing up blood", "black tarry stools", "black sticky stool",
    "non blanching rash", "purple rash with fever", "sudden severe testicular pain",
    # Additional high-risk presentations
    "going to die", "impending doom", "sudden severe abdominal pain", "rigid abdomen",
    "chest pain with sweating", "pain spreading to my arm", "pain spreading to my jaw",
    "unable to wake", "cannot wake", "difficulty breathing", "struggling to breathe",
)

CRISIS_PHRASES = (
    "suicide", "suicidal thoughts", "want to die", "kill myself", "end my life",
    "harm myself", "self harm", "don't want to live", "dont want to live",
    # Additional phrasing variants
    "want to hurt myself", "hurting myself", "hurt myself", "injure myself",
    "not worth living", "life is not worth living", "no reason to live",
    "better off dead", "better off without me", "can't go on", "cant go on",
    "give up on life", "ending it all", "end it all", "take my own life",
    "overdose on purpose", "cut myself",
)

CRISIS_MESSAGE = (
    "### Immediate safety support\n\n"
    "If you may act on thoughts of harming yourself, or cannot stay safe, contact local emergency services "
    "or go to the nearest emergency department now. If possible, stay with someone you trust and use "
    "[Find A Helpline](https://findahelpline.com) to locate crisis support in your country. "
    "This application cannot provide crisis care."
)


@dataclass(frozen=True)
class ConversationTurn:
    reply: str
    extraction: ExtractionResult
    accumulated_symptoms: tuple[str, ...]
    prediction: DiseasePrediction | None
    recommendation_shown: bool
    suggested_symptoms: tuple[str, ...] = ()
    # --- safety / flow state -------------------------------------------------
    emergency: bool = False              # conversation must lock into the safety message
    crisis: bool = False                 # emergency is a self-harm crisis, not a medical one
    awaiting_confirmation: bool = False  # symptoms extracted but not yet confirmed by the user
    needs_red_flag_check: bool = False   # higher-risk cues: checklist required before ranking
    follow_up_questions: tuple[str, ...] = ()
    evidence_tier: str | None = None


class ConversationEngine:
    """Keeps context while delegating NLU and disease inference to separate layers.

    Policy (see docs/LIMITATIONS.md):
      1. An emergency or crisis cue locks the conversation; nothing is ranked.
      2. Extracted symptoms must be confirmed (and may be edited) by the user
         before any ranking is computed.
      3. Higher-risk cues require the red-flag checklist first.
      4. Low-evidence and nonspecific results are labelled as such, carry no
         numeric score, and trigger targeted follow-up questions.
    """

    def __init__(
        self,
        data: DataBundle,
        predictor,
        extractor: HuggingFaceSymptomExtractor,
        class_support: dict[str, int] | None = None,
    ) -> None:
        self.data = data
        self.predictor = predictor
        self.extractor = extractor
        if class_support is None:
            try:
                class_support = {str(k): int(v) for k, v in data.targets.value_counts().to_dict().items()}
            except Exception:
                class_support = {}
        self.class_support = class_support

    # ------------------------------------------------------------------ helpers
    def _symptom_text(self, symptoms: set[str] | tuple[str, ...]) -> str:
        return ", ".join(display_symptom(item) for item in sorted(symptoms))

    def _ordered_symptom_text(self, symptoms: set[str]) -> str:
        return self._symptom_text(sorted(symptoms, key=lambda s: self.data.symptom_weights.get(s, 0.0), reverse=True))

    def _is_greeting_or_small_talk(self, text: str) -> bool:
        return bool(
            re.fullmatch(
                r"\s*(hi|hello|hey|good (morning|afternoon|evening)|thanks|thank you)\s*[!.?]*\s*",
                text.lower(),
            )
        )

    def _clarifying_question(self, symptoms: set[str]) -> tuple[str, list[str]]:
        missing_list: list[str] = []
        try:
            from .knowledge_base import get_condition
            preliminary = self.predictor.predict(symptoms)
            cond = get_condition(preliminary.disease)
            if cond is not None:
                have = {x.lower().replace("_", " ") for x in symptoms}
                missing_list = [s for s, _w in sorted(cond.symptoms.items(), key=lambda x: -x[1]) if s not in have][:3]
                if missing_list:
                    joined = ", ".join(display_symptom(s) for s in missing_list)
                    return (
                        f"I\u2019ve noted **{self._symptom_text(symptoms)}**. To narrow this down, "
                        f"are you also experiencing any of: **{joined}**?",
                        missing_list,
                    )
        except Exception:
            pass
        return (
            f"I\u2019ve noted **{self._symptom_text(symptoms)}**. Please add any other symptoms "
            "you have noticed (for example fever, cough, rash, pain location, or duration).",
            missing_list,
        )

    def _emergency_note(self, symptoms: set[str]) -> str:
        urgent = {normalize_key(item) for item in symptoms} & EMERGENCY_FEATURES
        if not urgent:
            return ""
        return (
            "\n\n**Urgent safety note:** You mentioned "
            f"**{self._symptom_text(urgent)}**. Please seek urgent local medical "
            "assessment now rather than relying on this educational tool."
        )

    def _raw_emergency_note(self, text: str) -> str:
        from .safety import TriageLevel, triage_message  # avoid a module cycle
        result = triage_message(text)
        if result.level is not TriageLevel.EMERGENCY:
            return ""
        if "self-harm" in " ".join(result.reasons):
            return "\n\n" + CRISIS_MESSAGE
        return (
            "\n\n**Urgent safety note:** Your message may describe a medical emergency. "
            "Please seek urgent local medical assessment now rather than relying on this tool."
        )

    def _has_emergency(self, text: str, symptoms: set[str]):
        from .safety import TriageLevel, triage_message
        result = triage_message(text, symptoms)
        return result if result.level is TriageLevel.EMERGENCY else None

    def _follow_up_questions(self, prediction: DiseasePrediction, symptoms: set[str], duration_days, severity) -> list[str]:
        """1\u20133 targeted questions instead of ranking weak evidence harder."""
        questions: list[str] = []
        seen: set[str] = set()
        have = {normalize_key(s) for s in symptoms}
        for name, _score in list(prediction.alternatives)[:3]:
            if name == NONSPECIFIC_LABEL:
                continue
            explanation = explain_condition(self.data, name, symptoms, top_n=3)
            for feature, _w in explanation.unreported:
                key = normalize_key(feature)
                if key not in have and key not in seen:
                    seen.add(key)
                    questions.append(f"Do you also have **{feature}**?")
                    break
            if len(questions) >= 2:
                break
        if not duration_days:
            questions.append("When did the symptoms start, and have they been continuous or come and gone?")
        if not severity:
            questions.append("How severe are the symptoms right now: mild, moderate or severe?")
        if len(questions) < 3:
            questions.append("Are the symptoms improving, staying the same, or getting worse?")
        return questions[:3]

    def _follow_up_block(self, questions: list[str]) -> list[str]:
        if not questions:
            return []
        return ["", "**To narrow this down, it would help to know:**", *[f"{i}. {q}" for i, q in enumerate(questions, 1)]]

    # ---------------------------------------------------------------- rendering
    def _render_recommendation(self, prediction: DiseasePrediction, symptoms: set[str], tier: str | None = None, questions: list[str] | None = None) -> str:
        disease_raw = prediction.disease
        is_nonspecific = disease_raw == NONSPECIFIC_LABEL or getattr(prediction, "forced_nonspecific", False)
        disease = self.data.canonical_disease(disease_raw) if not is_nonspecific else NONSPECIFIC_LABEL
        tier = tier or evidence_tier(disease_raw, self.class_support, is_nonspecific)

        if is_nonspecific:
            alts = ", ".join(
                self.data.canonical_disease(name)
                for name, _score in prediction.alternatives[1:4]
                if name != NONSPECIFIC_LABEL
            )
            lines = [
                f"### {tier_heading(TIER_NONSPECIFIC)}",
                "These symptoms are **too nonspecific** to single out a condition pattern, so nothing is ranked.",
                "That is common with mild viral illness and early self-limited problems, but it does not rule anything out.",
                f"**Symptoms used:** {self._ordered_symptom_text(symptoms)}",
            ]
            if alts:
                lines.append(f"**Patterns that share some features (not ranked):** {alts}")
            reasons = tuple(getattr(prediction, "uncertainty_reasons", ()) or ())
            if reasons:
                lines.extend(["", "**Why no specific pattern was shown:**", *[f"- {reason}" for reason in reasons]])
            lines.extend(self._follow_up_block(questions or []))
            lines.extend(
                [
                    "",
                    "**What to do:** rest, fluids, monitor. Seek care if symptoms worsen, last more than a few days, "
                    "or you develop red-flag features (breathing difficulty, severe pain, confusion, persistent high fever).",
                    self._emergency_note(symptoms),
                ]
            )
            return "\n".join(lines)

        support = self.data.get_support(disease)
        low_evidence = tier == TIER_LOW_EVIDENCE
        lines = [
            f"### {tier_heading(tier)}: {disease}",
            "Conditions whose typical symptom lists overlap with what you described. This is a prompt for a conversation with a clinician, not a conclusion.",
        ]
        reasons = tuple(getattr(prediction, "uncertainty_reasons", ()) or ())
        if reasons:
            lines.extend(["", "**Important limitation of this result:**", *[f"- {reason}" for reason in reasons]])
        if low_evidence:
            lines.append(f"**Evidence:** {tier_explanation(tier)}")
        else:
            lines.append(f"**Overlap:** {strength_label(prediction.confidence)}. {tier_explanation(tier)}")
            lines.append("*Strength words describe overlap with typical symptom lists. They are not a measure of how likely any condition is.*")
        lines.append(f"**Symptoms used:** {self._ordered_symptom_text(symptoms)}")
        if support.description:
            lines.extend(["", f"**Dataset description:** {support.description}"])

        # Medication names next to a ranked condition are prescribing-adjacent. Hidden by default.
        show_meds, med_warn = should_show_medications(disease_raw, getattr(prediction, "age_group", None))
        if SHOW_MEDICATIONS and show_meds and support.medications and not low_evidence:
            lines.extend(["", "### Medicines listed in the educational dataset", f"> \u26a0\ufe0f {MEDICATION_DISPLAY_WARNING}"])
            lines.extend(f"{rank}. {medicine}" for rank, medicine in enumerate(support.medications[:5], start=1))
            warnings = interaction_warnings(support.medications)
            if warnings:
                lines.extend(["", "**Rule-based medication safety warnings:**"])
                lines.extend(f"- {warning.warning}" for warning in warnings)
        else:
            lines.extend(["", f"**Treatment:** {MEDICATION_DATASET_WARNING}"])
            if med_warn and SHOW_MEDICATIONS:
                lines.append(med_warn)

        if support.precautions:
            lines.extend(["", "**When to seek care / precautions from the dataset:**"])
            lines.extend(f"- {item}" for item in support.precautions[:4])
        lines.extend(["", "**See a clinician** if symptoms persist, worsen, or worry you. This tool cannot tell you whether you have this condition."])

        if should_show_lifestyle(disease_raw) and not low_evidence:
            if support.diet:
                lines.extend(["", "**General supportive guidance from the dataset:**"])
                lines.extend(f"- {item}" for item in support.diet[:5])
            if support.workouts:
                lines.extend(["", "**Activity / wellbeing ideas from the dataset:**"])
                lines.extend(f"- {item}" for item in support.workouts[:5])
        lines.extend(self._follow_up_block(questions or []))
        lines.append(self._emergency_note(symptoms))
        return "\n".join(line for line in lines if line is not None)

    def _render_low_confidence(self, prediction: DiseasePrediction, symptoms: set[str], tier: str | None = None, questions: list[str] | None = None) -> str:
        disease = self.data.canonical_disease(prediction.disease)
        lines = [
            "### Preliminary educational pattern \u2014 weak evidence",
            "Because these symptoms are common across several everyday conditions, several patterns remain plausible and the order below is only a loose guide.",
        ]
        for rank, (name, _score) in enumerate(prediction.alternatives[:3]):
            if name == NONSPECIFIC_LABEL:
                continue
            lines.append(f"- {self.data.canonical_disease(name)} \u2014 {relative_phrase(rank)} your symptoms")
        if getattr(prediction, "age_group", None):
            lines.append(f"Age group provided as context: **{prediction.age_group}**.")
        if tier == TIER_LOW_EVIDENCE:
            lines.extend(["", f"**Evidence:** {LOW_EVIDENCE_LABEL}. {tier_explanation(TIER_LOW_EVIDENCE)}"])
        _ = disease
        lines.extend(self._follow_up_block(questions or []))
        lines.extend(["", "*Educational guidance only. Please see a healthcare provider for an individual assessment.*", self._emergency_note(symptoms)])
        return "\n".join(lines)

    # ------------------------------------------------------------------ turns
    def _emergency_turn(self, user_text: str, triage, extracted: ExtractionResult, accumulated: tuple[str, ...]) -> ConversationTurn:
        crisis = "self-harm" in " ".join(triage.reasons)
        if crisis:
            reply = CRISIS_MESSAGE
        else:
            reply = (
                "### Urgent safety guidance\n\nYour message may describe a medical emergency. "
                "Seek urgent local medical assessment now and do not rely on this educational application.\n\n"
                "MediGuide has stopped ranking for this conversation. You can acknowledge this message and continue, "
                "or start a new chat."
            )
        return ConversationTurn(reply, extracted, accumulated, None, False, emergency=True, crisis=crisis)

    def respond(
        self,
        user_text: str,
        existing_symptoms: set[str] | None = None,
        age_group: str | None = None,
        sex: str | None = None,
        pregnancy: str | None = None,
        duration_days: float | int | None = None,
        severity: str | None = None,
        worsening: bool = False,
        *,
        confirmed: bool = False,
        extract: bool = True,
        red_flags_cleared: bool = False,
    ) -> ConversationTurn:
        """Extract, then (only once the user has confirmed the symptom list) rank.

        ``confirmed=False`` never ranks: it returns the extracted symptoms for the user to
        review. The UI calls again with ``confirmed=True, extract=False`` after the user has
        edited the list, so removed symptoms cannot be re-extracted from the original text.
        """
        if extract:
            extracted = self.extractor.extract(user_text)
        else:
            extracted = ExtractionResult((), (), (), (), False, None, self.extractor.extract_context(user_text))
        symptoms = (set(existing_symptoms or set()) | set(extracted.symptoms)) - set(extracted.negated_symptoms)
        accumulated = tuple(sorted(symptoms))

        ctx = extracted.context or {}
        resolved_age = age_group
        if not resolved_age or resolved_age in {None, "Not provided", ""}:
            resolved_age = ctx.get("age_group") or ctx.get("age")
        if resolved_age in {None, "Not provided", ""}:
            resolved_age = None
        resolved_sex = sex if sex not in {None, "Not provided", ""} else None
        resolved_preg = pregnancy if pregnancy not in {None, "Not provided", ""} else None
        if not duration_days and ctx.get("duration_days"):
            duration_days = int(ctx["duration_days"])
        severity = severity or ctx.get("severity")
        worsening = bool(worsening or ctx.get("worsening"))

        # 1) Emergency / crisis: lock before anything else.
        triage = self._has_emergency(user_text, symptoms)
        if triage is not None:
            return self._emergency_turn(user_text, triage, extracted, accumulated)

        if not extracted.symptoms and not symptoms:
            if self._is_greeting_or_small_talk(user_text):
                reply = (
                    "Describe current symptoms in plain language (for example: fever, cough, nausea). "
                    "Include duration and severity if known. Use the details panel for age, sex, and pregnancy status."
                )
            else:
                reply = (
                    "No supported symptoms were recognised in that message. "
                    "Use concrete terms such as fever, cough, rash, vomiting, dysuria, or chest pain."
                )
                if extracted.nlp_note:
                    reply += " The optional language model is unavailable, so I used the dataset matcher."
                reply += self._raw_emergency_note(user_text)
            return ConversationTurn(reply, extracted, accumulated, None, False)

        if len(symptoms) < MIN_SYMPTOMS_FOR_PREDICTION:
            clarify_text, missing_syms = self._clarifying_question(symptoms)
            reply = clarify_text + self._emergency_note(symptoms) + self._raw_emergency_note(user_text)
            return ConversationTurn(reply, extracted, accumulated, None, False, suggested_symptoms=tuple(missing_syms))

        # 2) Never rank on unconfirmed extraction.
        if not confirmed:
            reply = (
                f"I picked up these symptoms: **{self._symptom_text(symptoms)}**.\n\n"
                "Please check the list below. Remove anything that is wrong and add anything I missed, "
                "then confirm. I will not rank any patterns until you do."
            )
            return ConversationTurn(reply, extracted, accumulated, None, False, awaiting_confirmation=True)

        # 3) Higher-risk cues need the red-flag checklist first.
        from .safety import needs_red_flag_check
        if not red_flags_cleared and needs_red_flag_check(user_text, symptoms, {"severity": severity or ""}):
            reply = (
                "Some of what you described can sometimes go with more serious problems. "
                "Please answer a few quick safety questions before I show anything."
            )
            return ConversationTurn(reply, extracted, accumulated, None, False, needs_red_flag_check=True)

        prediction = self.predictor.predict(
            symptoms,
            age_group=resolved_age,
            sex=resolved_sex,
            pregnancy=resolved_preg,
            duration_days=duration_days,
            severity=severity,
            worsening=worsening,
            apply_clinical=True,
        )
        forced = bool(getattr(prediction, "forced_nonspecific", False))
        tier = evidence_tier(prediction.disease, self.class_support, forced)
        weak = (
            forced
            or prediction.confidence < CONFIDENCE_THRESHOLD
            or tier == TIER_LOW_EVIDENCE
            or bool(getattr(prediction, "uncertainty_reasons", ()) or ())
        )
        questions = self._follow_up_questions(prediction, symptoms, duration_days, severity) if weak else []

        if forced:
            reply = self._render_recommendation(prediction, symptoms, tier, questions) + self._raw_emergency_note(user_text)
            return ConversationTurn(reply, extracted, accumulated, prediction, False, follow_up_questions=tuple(questions), evidence_tier=tier)
        if prediction.confidence < CONFIDENCE_THRESHOLD:
            reply = self._render_low_confidence(prediction, symptoms, tier, questions) + self._raw_emergency_note(user_text)
            return ConversationTurn(reply, extracted, accumulated, prediction, False, follow_up_questions=tuple(questions), evidence_tier=tier)

        reply = self._render_recommendation(prediction, symptoms, tier, questions)
        context = dict(ctx)
        for key, value in (("age_group", resolved_age), ("sex", resolved_sex), ("pregnancy", resolved_preg)):
            if value:
                context[key] = value
        context.pop("duration_days", None)
        context.pop("progression", None)
        if context:
            reply += "\n\n**Context noted:** " + ", ".join(f"{key.replace('_', ' ')}: {value}" for key, value in context.items())
        reply += self._raw_emergency_note(user_text)
        return ConversationTurn(reply, extracted, accumulated, prediction, True, follow_up_questions=tuple(questions), evidence_tier=tier)
