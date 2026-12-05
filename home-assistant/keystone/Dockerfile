# Supervisor builds only this wrapper. Keystone and PostgreSQL come from the
# released image for the host platform, which BuildKit sets in TARGETARCH. On
# amd64, that is the Intel image, so Intel GPUs get OpenVINO and VA-API. It
# still runs on other amd64 hosts.
#
# Supervisor passes the app's version from config.yaml as BUILD_VERSION, and
# scripts/release.py keeps it equal to the Keystone release, so each app version
# runs that release's image. Builds outside Supervisor use the latest release.
ARG BUILD_VERSION=latest
FROM ghcr.io/seearms/keystone-aio:${BUILD_VERSION}-intel AS base-amd64
FROM ghcr.io/seearms/keystone-aio:${BUILD_VERSION} AS base-arm64
FROM base-${TARGETARCH}

ENV KEYSTONE_EMBEDDINGS_QUANTIZATION=int8 \
    KEYSTONE_EMBEDDINGS_THREADS=2

COPY run.py /app/ha-run.py
ENTRYPOINT ["python3", "/app/ha-run.py"]
