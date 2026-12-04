# Making Good News Win: Streamlit demo (CPU only)
#
# Build:  docker build -t good-news-demo .
# Run:    docker run -p 8501:8501 -v "${PWD}/models/deberta_judge:/app/models/deberta_judge" good-news-demo
# Open:   http://localhost:8501
#
# The trained click judge (models/deberta_judge, ~750 MB) is not in the repo or the image.
# Train it with `python -m src.training --model deberta --final` (GPU) or notebook 09,
# then mount it as shown above. Qwen2.5-0.5B and the NLI model download on first use.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY src/ src/
COPY models/*.py models/
COPY app.py .
COPY reports/final_results.csv reports/final_results.csv

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
