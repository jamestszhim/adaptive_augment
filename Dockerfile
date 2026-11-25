FROM python:3.13-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data /app/data
COPY ada_aug ./ada_aug
COPY scripts/search.sh ./scripts/search.sh

CMD ["bash", "scripts/search.sh"]
