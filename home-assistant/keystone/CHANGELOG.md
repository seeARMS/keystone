# Changelog

## 0.1.2

- Opens the Keystone status dashboard in Home Assistant with Ingress. Select **Open Web UI** or turn on **Show in sidebar**. The dashboard is no longer bound to the host's loopback, where it could not be opened, and it accepts only Home Assistant's Ingress proxy. It uses a free port that Supervisor assigns, so it no longer collides with apps that publish host port `8088`, such as InfluxDB.

## 0.1.1

- Adds switches for Speech-to-Text, License Plate Recognition, Enhance Face, Face Recognition and AI Port, all on by default.

## 0.1.0

- Initial Home Assistant OS app for `amd64` and `aarch64`.
- Supports AI Key adoption, Find Anything with bundled PostgreSQL and pgvector, and optional event descriptions from a vision endpoint.
