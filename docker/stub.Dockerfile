FROM python:3.12-slim
RUN pip install --no-cache-dir fastapi==0.163.1 "uvicorn==0.54.0"
WORKDIR /srv
COPY benchmarks/__init__.py benchmarks/stub_ollama.py ./benchmarks/
CMD ["uvicorn", "benchmarks.stub_ollama:app", "--host", "0.0.0.0", "--port", "11434", "--log-level", "warning"]
