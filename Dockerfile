ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

WORKDIR /app

COPY app/ /app/
COPY scripts/smoke_test.py /app/smoke_test.py
COPY tests/fixtures/ /app/tests/fixtures/
COPY entrypoint.sh /entrypoint.sh

RUN pip install --no-cache-dir -r /app/inference/requirements.txt \
    && chmod +x /entrypoint.sh

ENV PYTHONPATH=/app

ENTRYPOINT ["/entrypoint.sh"]
