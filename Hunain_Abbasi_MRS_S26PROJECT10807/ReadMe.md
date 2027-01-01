# MediGuide AI

MediGuide is an educational symptom-pattern chatbot. It extracts supported symptoms from English text and ranks matching condition patterns from bundled data. It does not diagnose, prescribe, or replace medical care.

## Start the app

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), open a terminal in the project folder, and run:

```sh
uv run streamlit run app.py
```

`uv` creates the project environment using the pinned Python 3.12 dependencies. Open the local URL printed in the terminal, usually <http://localhost:8501>. Keep the terminal open while using the app; press `Ctrl+C` there to stop it.

The first run needs internet access to install dependencies. By default, the app runs in a fast, lightweight mode using exact, alias, and fuzzy symptom matching (`rapidfuzz`), without requiring heavy PyTorch/Transformer downloads.

## What the app does

1. Checks messages for urgent phrases and extracts supported symptoms and optional context, such as duration and severity.
2. Suggests symptoms from exact phrases, common aliases, and conservative fuzzy matching (and optional biomedical neural NLP if enabled).
3. Shows the recognized symptoms so the user can confirm them before ranking.
4. Ranks condition patterns and provides an explanation and safety guidance.

Biomedical NER and BioClinicalBERT map language to the app's supported symptom vocabulary; they do not select a condition. The default ranker uses a compatible Random Forest artifact, dataset-profile comparison, and curated knowledge-base fallbacks. Conflicting or weak results may be withheld or presented as nonspecific.

## Methods and model settings

In **Method & data → Methods & settings**, you will find two optional neural features:
- **Biomedical NLP (PyTorch + Hugging Face)**
- **TensorFlow disease ranker**

### Why these are turned OFF by default

Both features are **turned off by default** to minimize download sizes, disk consumption, and memory overhead:
- **Large package footprints**: Installing PyTorch (`torch`), Hugging Face `transformers`, and `tensorflow` requires **2.5 GB to 4+ GB** of library downloads.
- **Large model weights**: Biomedical NLP downloads two neural language models (`biomedical-ner-all` and `Bio_ClinicalBERT`) totaling ~800 MB on first run.
- **Fast and lightweight default**: The default configuration runs instantly using the pre-compiled Random Forest model (`best_model.joblib`), dataset profile matching, and fast string/fuzzy matching (`rapidfuzz`), which uses under 150 MB of memory and starts in seconds.

You can enable either model whenever needed.

### Enabling Biomedical Neural NLP (PyTorch + Hugging Face)

Biomedical NLP adds deep NER (`d4data/biomedical-ner-all`) and clinical sentence embeddings (`Bio_ClinicalBERT`) for semantic matching.

1. **Install neural NLP dependencies**:
   ```sh
   # If using uv:
   uv sync --extra nlp

   # Or if using standard pip:
   pip install -r requirements-nlp.txt
   ```

2. **Run the app with Neural NLP enabled**:
   ```powershell
   # PowerShell
   $env:MEDIGUIDE_ENABLE_NEURAL_NLP = "1"
   uv run streamlit run app.py
   ```
   ```sh
   # Bash / Linux / macOS
   MEDIGUIDE_ENABLE_NEURAL_NLP=1 uv run streamlit run app.py
   ```
   You can also toggle it directly in the UI under **Method & data → Methods & settings**. The first time neural NLP is run, Hugging Face downloads the pretrained model weights.

### Enabling TensorFlow Disease Ranker

For the Streamlit app, TensorFlow is loaded only when you turn it on under **Method & data → Methods & settings**. The FastAPI service can load it at startup when explicitly configured with `MEDIGUIDE_ENABLE_TENSORFLOW=1`.

To install TensorFlow support and train its model offline:

```sh
# If using uv:
uv sync --extra ml
uv run python -m src.tensorflow_predictor --train

# Or if using standard pip:
pip install -r requirements-ml.txt
```

To install all optional extras (both Neural NLP and TensorFlow):
```sh
uv sync --extra all
```

TensorFlow is not imported or loaded during Streamlit startup. It loads only after you explicitly enable it under **Method & data → Methods & settings**, and only when `models/mediguide_tensorflow.keras` and `models/tensorflow_metadata.json` are present and compatible with the active data. Inference never trains or rewrites model files at startup. TensorFlow results are experimental and not independently clinically validated.

## Data and limitations

The active archive, `models/Training_synthetic_augmented.zip`, contains 64,744 model-development rows across 647 condition labels and 1,495 symptom features. Its rows have no row-level provenance and are treated as generated educational examples. Dataset-derived metrics measure agreement with this corpus, not diagnostic performance. The app has no bundled independent patient-outcome validation cohort.

Condition descriptions, precautions, diet, and medication references are separate support data with incomplete coverage. Medication references are shown by default for adequately supported adult, non-emergency results; they are educational dataset entries, not recommendations or prescriptions, and do not assess dosage, suitability, allergies, pregnancy, contraindications, or interactions. Operators can disable them with `MEDIGUIDE_SHOW_MEDICATIONS=0`. The Streamlit app sets `MEDIGUIDE_ANALYTICS=1` unless the deployment explicitly sets it to `0`. Its dashboard shows assessment counts by day, model route, evidence tier, coarse strength bucket, latency percentiles, and aggregate thumbs-up/down ratings. Analytics stores no messages, symptom details, or condition names; prediction records and feedback ratings are retained for 30 days by default. The standalone API keeps analytics off unless its environment sets `MEDIGUIDE_ANALYTICS=1`. The app is English-only, and symptom extraction can miss or misinterpret wording.

The app is not a validated triage system. Emergency phrase checks can miss emergencies; do not use a reassuring result to delay care. For severe, sudden, or worsening symptoms, contact local emergency services or a qualified clinician.

## Privacy

Conversation state is held in server-side Streamlit session memory and is not intentionally written to the app database. Hosting infrastructure may retain its own operational logs. Avoid entering names, addresses, phone numbers, medical record numbers, or other identifying details. Streamlit aggregate prediction analytics and thumbs-up/down feedback are enabled by default and retained for 30 days; set `MEDIGUIDE_ANALYTICS=0` to opt out.

## Optional API

The repository includes a FastAPI service. Start it locally with:

```sh
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

- `GET /health` reports liveness.
- `GET /ready` reports whether required runtime data and artifacts are ready.
- `GET /v1/red-flag-questions` returns the safety questions used before assessment.
- `POST /v1/assess` accepts a symptom list and requires symptoms to be confirmed.

Assessment requires `MEDIGUIDE_API_KEY` (or configured API keys) and the `X-API-Key` request header. For example, in PowerShell:

```powershell
$env:MEDIGUIDE_API_KEY = "your-secret-key"
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

The built-in rate limit is per process. Before exposing the API to a network, configure TLS, access controls, secret storage, and gateway-level request limits.

## Docker

Build and run the Streamlit app with Docker:

```sh
docker build -t mediguide-ai .
docker run --rm -p 8501:8501 mediguide-ai
```

The default image includes biomedical NLP dependencies. To include TensorFlow, build with `--build-arg INSTALL_ML=1`. Model weights may still need to download at first use. Docker Compose also defines separate UI and API services; the API service requires `MEDIGUIDE_API_KEY`.

## Development and project references

The runtime dependencies are in `requirements.txt`; TensorFlow is in `requirements-ml.txt`; developer tools are in `requirements-dev.txt`. Project metadata and pinned versions are maintained in `pyproject.toml` and `uv.lock`.

- [Model card](MODEL_CARD.md)
- [Privacy details](docs/PRIVACY.md)
- [Architecture and security](docs/ARCHITECTURE_AND_SECURITY.md)
- [Release notes](docs/RELEASE_NOTES_1.3.0.md)
