# syntax=docker/dockerfile:1
# Multi-stage, non-root; biomedical NLP dependencies are included by default.
# Set INSTALL_ML=1 to add the optional TensorFlow runtime.
FROM python:3.12-slim AS builder
ARG INSTALL_ML=0
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.txt requirements-ml.txt ./
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install -r requirements.txt \
 && if [ "$INSTALL_ML" = "1" ]; then /opt/venv/bin/pip install -r requirements-ml.txt; fi

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/opt/venv/bin:$PATH" \
    MEDIGUIDE_ANALYTICS=0 MEDIGUIDE_SHOW_MEDICATIONS=1 \
    MEDIGUIDE_ENABLE_TENSORFLOW=0 MEDIGUIDE_ENABLE_NEURAL_NLP=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN useradd --create-home --uid 10001 mediguide
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=mediguide:mediguide . .
USER mediguide
EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)" || exit 1
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
