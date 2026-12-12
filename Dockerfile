FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ .
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 && pip install --no-cache-dir -r requirements.txt
COPY engine engine
COPY --from=ui /ui/dist frontend/dist
CMD ["python", "-m", "uvicorn", "engine.api:app", "--host", "0.0.0.0", "--port", "8000", "--limit-concurrency", "64"]
