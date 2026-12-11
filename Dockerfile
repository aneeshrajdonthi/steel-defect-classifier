# Serving image: ONNX Runtime + FastAPI only (no PyTorch).
# Build after training and export, so artifacts/model.onnx exists.
FROM python:3.11-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY defectcls/__init__.py defectcls/preprocess.py defectcls/
COPY serve/ serve/
COPY artifacts/model.onnx artifacts/labels.json artifacts/
RUN useradd --system --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
