FROM python:3.13-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ada_aug ./ada_aug
COPY scripts/run_search.py ./scripts/run_search.py

CMD ["python", "scripts/run_search.py"]
