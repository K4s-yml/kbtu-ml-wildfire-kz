FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY api/requirements.txt api-requirements.txt
COPY frontend/requirements.txt frontend-requirements.txt
RUN pip install --no-cache-dir -r api-requirements.txt -r frontend-requirements.txt
COPY src src
COPY api api
COPY frontend frontend
COPY reports reports
