FROM python:3.10-slim

WORKDIR /app

# Install system dependencies (cached layer)
RUN apt-get update && apt-get install -y \
    gcc \
    postgresql-client \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first (maximize cache usage)
COPY requirements.txt .

# Install Python dependencies with cache
RUN pip install --cache-dir /root/.cache/pip -r requirements.txt

# Download NLTK data (separate layer for cache)
RUN python -m nltk.downloader punkt stopwords 2>/dev/null || true

# Copy application code (changes here won't invalidate pip cache)
COPY app/ ./app/

# Expose port
EXPOSE 8000

# Run FastAPI application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
