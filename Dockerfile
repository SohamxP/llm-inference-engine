FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY benchmarks/admission-m4-mps.json benchmarks/paged-sharing-m4-mps.json /benchmarks/
COPY frontend/ .
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 && pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/opt/huggingface
RUN python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; AutoTokenizer.from_pretrained('distilgpt2'); AutoModelForCausalLM.from_pretrained('distilgpt2')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY engine engine
COPY --from=ui /ui/dist frontend/dist
CMD ["sh", "-c", "exec python -m uvicorn engine.api:app --host 0.0.0.0 --port ${PORT:-8000} --limit-concurrency 64"]
