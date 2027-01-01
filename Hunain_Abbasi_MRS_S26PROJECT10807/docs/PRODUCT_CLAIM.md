# Product claim decision (Phase 4)

**Decision: educational / wellness tool.** It makes no clinical-decision-support claim.

Consequences enforced in code and copy:
- Dataset-sourced medicine notes are shown by default for adequately supported adult, non-emergency results. They are not treatment advice: the app does not assess dosage, suitability, allergies, pregnancy, contraindications, or interactions. Users are directed to a clinician or pharmacist. Operators can disable the notes with `MEDIGUIDE_SHOW_MEDICATIONS=0`.
- Language avoids "you have", probabilities and confident diagnostic framing; results read "patterns that share features with your symptoms".
- Every screen and API response states it is educational; the API sets `X-Educational-Use-Only`.
- Not a medical device and not approved/cleared anywhere. Operators must check local rules before public deployment (e.g. FDA, EU MDR, UK MHRA classification depends on claims and intended use).

Moving to clinical decision support would require: clinical governance, an evidence base from real data, a safety case, regulatory pathway (SaMD), liability cover, clinician oversight and post-market monitoring. None of that exists here. This is a product/legal decision for the owner, not something code can settle.
