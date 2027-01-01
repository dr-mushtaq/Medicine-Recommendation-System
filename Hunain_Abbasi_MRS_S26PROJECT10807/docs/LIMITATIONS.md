# Limitations (public)

MediGuide **cannot**: diagnose; tell you whether you have a condition; rule anything out; reliably recognise emergencies; advise on medicines or doses; replace an examination.
MediGuide **can**: help you organise symptoms and prepare questions for a clinician.

Behaviours that exist to keep it honest:
- Symptoms are shown to you and must be confirmed (and can be edited) before any ranking.
- An emergency/crisis cue locks the conversation until you acknowledge it or start a new chat.
- Higher-risk cues require a red-flag checklist first; any "yes" escalates to the emergency message.
- The active classifier has 647 condition labels, but its entire training archive is synthetic/generated; no label has patient-level clinical validation. Internal class counts are not clinical evidence.
- Symptoms that are too common to separate conditions stop at "insufficient specificity" with follow-up questions.
- Dataset-sourced medicine notes are displayed only when present and allowed by the evidence, age, and emergency safeguards. They are not personalized treatment advice; scores are never shown as percentages.
- Safety prompts are keyword rules, not a validated triage system.
