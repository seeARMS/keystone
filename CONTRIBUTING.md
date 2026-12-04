# Contributing to Keystone

Small fixes and documentation improvements are welcome as pull requests. For a new installer, hardware backend, or architecture change, open an issue first so we can agree on the approach and find people who can test it.

## Set up a checkout

Fork the repository, clone your fork, and create a branch from the current `main`. From the repository root, use Python 3.12 or 3.13 and make sure `ffmpeg` is on your PATH.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
ruff check src tests
pytest -q
```

To run Keystone against your own Protect controller, follow the **Manual install** instructions in the [quick start](README.md#quick-start) to create a local configuration, pin the controller certificate, and start the service.

## Dashboard changes

If you edit `web/`, use Node.js 24 and run the following commands. Include the rebuilt `src/keystone/ui/index.html` in your PR so installed copies of Keystone serve your changes.

```sh
cd web
npm ci
npm run typecheck && npm run lint && npm test && npm run build
```

## Open a pull request

Target `main`, link the issue if there is one, and describe how you checked the change. For platform-specific work, say which hardware or install method you tried and where you could use another tester.

Use documentation addresses such as `192.0.2.10` in examples. Remove credentials, private network details, and identifying camera data from logs and screenshots. Report suspected vulnerabilities through the [security policy](SECURITY.md).
