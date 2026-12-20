FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
COPY requirements.txt .
RUN sed -i 's/^opencv-python>/opencv-python-headless>/' requirements.txt && pip install --no-cache-dir -r requirements.txt && useradd --create-home lensmap
COPY lensmap/ lensmap/
COPY --from=ui /ui/dist/ frontend/dist/
USER lensmap
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "lensmap.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
