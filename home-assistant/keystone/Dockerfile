# Supervisor builds only this wrapper. Keystone and PostgreSQL come from the
# released multi-architecture image.
FROM ghcr.io/seearms/keystone-aio:0.1.3

ENV KEYSTONE_EMBEDDINGS_QUANTIZATION=int8 \
    KEYSTONE_EMBEDDINGS_THREADS=2

COPY run.py /app/ha-run.py
ENTRYPOINT ["python3", "/app/ha-run.py"]
