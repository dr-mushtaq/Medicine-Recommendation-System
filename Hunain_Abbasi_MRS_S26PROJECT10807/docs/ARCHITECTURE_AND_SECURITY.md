# Architecture and security hardening

## Current architectural boundaries

- `app.py`: Streamlit composition and session-scoped chat UI. The chat interface and conversation workflow remain the primary user experience.
- `api.py`: optional FastAPI boundary. It requires an operator-configured API key.
- `src/safety.py`: independent rule-based warning layer. This is not a validated triage instrument.
- `src/nlp.py`: symptom normalization and extraction.
- `src/ensemble.py`: prediction routing, cross-method consistency checks, and abstention. The Streamlit app imports TensorFlow only after the operator enables the TensorFlow ranker in Methods & settings; it is not loaded during startup.
- `src/profile_predictor.py`: support-filtered profile matching and heuristic profile-space novelty screening.
- `src/rf_predictor.py`: supported-label Random Forest training, grouped sigmoid calibration, and inference.
- `src/ops.py`: allow-listed operational telemetry and export helpers.
- `src/data_pipeline.py`: dataset loading and normalization.

## Safety API contract

When a red-flag checklist is requested, the API requires every known question ID exactly once. Unknown or missing IDs produce HTTP 422. A partial checklist is never interpreted as a negative checklist. Any positive answer withholds ranking and returns urgent-care guidance. The UI's checklist remains unchanged and already renders all required questions.

## Deployment requirements

1. Terminate TLS at a trusted reverse proxy.
2. Enforce request-body limits at both the proxy and ASGI server. The application middleware also rejects oversized declared Content-Length values; proxy limits are required for chunked requests.
3. Set a high-entropy `MEDIGUIDE_API_KEY` through a secret manager, never source control. Rotate credentials during planned maintenance. Keep the assessment API disabled when no key is configured.
4. Do not trust arbitrary `X-Forwarded-For` headers. Configure trusted proxy hops explicitly before using forwarded client addresses for rate limiting.
5. For multi-worker deployments, replace the in-process rate limiter with a shared store such as Redis.
6. Configure CORS only for known browser origins if cross-origin clients are actually required. Same-origin deployments should leave it disabled.
7. Scan dependencies, pin reviewed versions, generate an SBOM, and review vulnerability reports before releases.
8. Back up only data that the operator has deliberately chosen to persist; test restoration and deletion procedures.
9. Structured ranking details are displayed to all users; they are educational presentation, not authentication, authorization, or clinical decision support.

## Operational observability

Prediction route failures are recorded as structured events containing only the route name and exception type. Never log user messages, symptom strings, condition labels, or request bodies. Monitor route failure rates, API status codes, latency, readiness, and model artifact compatibility. The aggregate-only feature-prevalence PSI helper can flag distribution changes in governed, consented aggregate data; it does not store patient records or automatically retrain models.

## Clinical and model governance

The bundled training data is synthetic/profile-derived and does not establish real-world clinical accuracy. Report performance only with clearly described independent validation data and clinician adjudication. Maintain condition-level source provenance, review dates, reviewer identity/role, and evidence status. Dataset-sourced medicine notes are enabled by default for adequately supported, non-emergency results; they are suppressed for children and low-evidence results and carry a non-prescribing warning. Operators can disable them with `MEDIGUIDE_SHOW_MEDICATIONS=0`. These references do not establish suitability, dosage, allergy, pregnancy, contraindication, or interaction safety.

## Refactoring direction

Preserve the existing chatbot flow and move responsibilities incrementally into `src/ui`, `src/services`, `src/clinical`, and `src/ml` modules. Do not perform a wholesale rewrite that risks breaking the existing chat state machine, symptom confirmation, red-flag form, editing, exports, or conversation switching.
