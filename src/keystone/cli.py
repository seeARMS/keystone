"""Command-line interface for Keystone."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import signal
import sys
from pathlib import Path

import yaml

from . import doctor, macos_cli
from .app import KeystoneRuntime
from .brand import APP_NAME, APP_SLUG, APP_VERSION
from .config import Config, load_config
from .macos_power import prevent_idle_sleep
from .ort_runtime import GPU_WATCHDOG, exit_for_restart
from .tls import (
    cert_fingerprint_sha256,
    fetch_peer_certificate_der,
    load_or_pin_fingerprint,
    normalize_fingerprint,
)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


async def _run_daemon(config: Config) -> None:
    runtime = KeystoneRuntime(config)
    # Only the daemon exits on GPU loss (its supervisor restarts it); tools and tests don't.
    GPU_WATCHDOG.handler = exit_for_restart
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    with prevent_idle_sleep():
        await runtime.start()
        try:
            await stop_event.wait()
            # A deliberate stop/restart (SIGTERM/SIGINT) means "try the GPU again" next time;
            # automatic GPU-loss restarts exit via os._exit and keep their history.
            GPU_WATCHDOG.clear_history()
        finally:
            await runtime.stop()


def _cmd_trust(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _setup_logging(cfg.log_level)
    for channel, port, explicit in (
        ("control", cfg.controller.control_port, args.control_fingerprint or cfg.controller.control_fingerprint),
        ("search", cfg.controller.search_port, args.search_fingerprint or cfg.controller.search_fingerprint),
    ):
        der = fetch_peer_certificate_der(cfg.controller.host, port)
        fp = cert_fingerprint_sha256(der)
        print(f"{channel} ({cfg.controller.host}:{port}) SHA-256: {fp}")
        if explicit:
            expected = normalize_fingerprint(explicit)
            if not hmac.compare_digest(fp, expected):
                print(
                    f"ERROR: {channel} fingerprint mismatch! Expected {expected}, got {fp}",
                    file=sys.stderr,
                )
                return 1
        if args.pin:
            load_or_pin_fingerprint(
                cfg.state_dir,
                channel,
                cfg.controller.host,
                port,
                configured_fingerprint=fp,
                auto_pin=True,
            )
            print(f"  -> pinned to {cfg.state_dir}/controller-{channel}.sha256")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    if out_path.exists() and not args.force:
        print(f"Refusing to overwrite existing {out_path} (pass --force to overwrite)", file=sys.stderr)
        return 1
    template = {
        "state_dir": "./state",
        "log_level": "INFO",
        "controller": {
            "host": args.controller,
            "control_port": 7442,
            "search_port": 7443,
            "media_port": 7444,
            "control_profile": "device-service",
            "auto_pin_tls": True,
        },
        "device": {
            "hostname": APP_SLUG,
            "mgmt_port": 8080,
            "discovery_enabled": True,
            "username": "ubnt",
            "password": "ubnt",
        },
        "vision": {
            "provider": "ollama",
            "base_url": args.ollama,
            "model": args.model,
            "keep_alive": "30m",
            "max_frames": 3,
            "max_image_side": 960,
        },
        "embeddings": {
            "enabled": True,
            "backend": "clip",
            "auto_download": True,
            "threads": 4,
            "retroactive_processing": False,
        },
        "notifier": {
            "webhook_url": "",
        },
        "web": {
            "enabled": True,
            "port": 8088,
        },
    }
    out_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    print(f"Wrote starter config to {out_path}")
    return 0


_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".ts"}


def _video_frames(path: Path, ffmpeg: str, fps: float, max_frames: int) -> list[tuple[float, bytes]]:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="keystone-faces-") as tmp:
        pattern = str(Path(tmp) / "f%05d.jpg")
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
                "-vf", f"fps={fps}", "-frames:v", str(max_frames), "-q:v", "3", pattern,
            ],
            check=True,
        )
        files = sorted(Path(tmp).glob("f*.jpg"))
        return [(i / fps, f.read_bytes()) for i, f in enumerate(files)]


def _gallery_report(recognizer) -> dict:
    """Template stats plus intra/inter-person similarity to spot mislabeled references."""
    import numpy as np

    people = recognizer.gallery.people
    report: dict = {"people": {}, "closestPairs": []}
    for name, person in sorted(people.items()):
        t = person.templates
        to_centroid = t @ person.centroid
        report["people"][name] = {
            "templates": len(t),
            "minToCentroid": round(float(to_centroid.min()), 3),
            "meanToCentroid": round(float(to_centroid.mean()), 3),
            "weakest": person.sources[int(np.argmin(to_centroid))],
        }
    names = sorted(people)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            sims = people[a].templates @ people[b].templates.T
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "maxTemplate": round(float(sims.max()), 3),
                    "centroid": round(float(people[a].centroid @ people[b].centroid), 3),
                }
            )
    report["closestPairs"] = sorted(pairs, key=lambda p: -p["maxTemplate"])[:10]
    return report


def _cmd_faces(args: argparse.Namespace) -> int:
    import json as _json

    from .face import FaceRecognizer, load_image

    cfg = load_config(args.config)
    _setup_logging("WARNING" if args.faces_cmd == "test" and args.json else cfg.log_level)
    recognizer = FaceRecognizer(cfg.faces, acceleration=cfg.acceleration)
    recognizer.analyzer.prepare_sync()
    if args.faces_cmd in ("list", "sync"):
        recognizer.gallery.sync(force=bool(getattr(args, "force", False)))
        stats = recognizer.gallery.stats()
        out = {"galleryDir": cfg.faces.gallery_dir, "model": recognizer.analyzer.model_id, **stats}
        out["analysis"] = _gallery_report(recognizer)
        if args.json:
            print(_json.dumps(out, indent=2))
        else:
            print(f"Gallery {out['galleryDir']} ({out['model']})")
            for name, info in out["analysis"]["people"].items():
                print(
                    f"  {name:<20} refs={info['templates']:<3} "
                    f"to-centroid mean={info['meanToCentroid']:.3f} min={info['minToCentroid']:.3f} "
                    f"(weakest: {info['weakest']})"
                )
            for rel, why in out["rejected"].items():
                print(f"  rejected {rel}: {why}")
            if out["analysis"]["closestPairs"]:
                print("  Closest identity pairs (max template / centroid cosine):")
                for p in out["analysis"]["closestPairs"][:5]:
                    print(f"    {p['a']} ~ {p['b']}: {p['maxTemplate']:.3f} / {p['centroid']:.3f}")
        return 0

    # test
    recognizer.gallery.sync()
    results = []
    for raw in args.paths:
        path = Path(raw)
        if path.suffix.lower() in _VIDEO_SUFFIXES:
            frames = _video_frames(path, cfg.ffmpeg_path, args.fps, args.max_frames)
        else:
            frames = [(0.0, path.read_bytes())]
        for t, data in frames:
            img = load_image(data)
            dets = recognizer.analyzer.detect_and_embed(img, quality_only=False)
            for det in dets:
                scores = recognizer.gallery.score(det.embedding) if det.embedding is not None else []
                match = recognizer.gallery.match(det)
                results.append(
                    {
                        "file": str(path),
                        "t": round(t, 2),
                        "imageSize": list(img.size),
                        "face": det.to_dict(),
                        "top": [
                            {"name": s.name, "score": round(s.score, 4), "best": round(s.best_template, 4)}
                            for s in scores[:3]
                        ],
                        "match": match.name if match else None,
                        "similarity": round(match.similarity, 4) if match else None,
                        "margin": round(match.margin, 4) if match else None,
                    }
                )
    if args.json:
        print(_json.dumps(results, indent=2))
    else:
        for r in results:
            top = ", ".join(f"{s['name']}={s['score']:.3f}" for s in r["top"])
            verdict = (
                f"MATCH {r['match']} ({r['similarity']:.3f}, margin {r['margin']:.3f})"
                if r["match"]
                else f"no match ({r['face']['rejectReason'] or 'below threshold'})"
            )
            print(
                f"{r['file']} t={r['t']}s face={r['face']['facePx']:.0f}px "
                f"det={r['face']['score']:.2f} sharp={r['face']['sharpness']:.0f} "
                f"yaw={r['face']['yaw']:+.2f} -> {verdict} [{top}]"
            )
        if not results:
            print("No faces detected.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=APP_SLUG,
        description=f"{APP_NAME} v{APP_VERSION} — Open-source local AI Key for UniFi Protect",
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Start the local AI Key daemon")
    p_run.add_argument("-c", "--config", default=None, help="Path to YAML config file")

    p_trust = sub.add_parser("trust", help="Inspect and optionally pin UniFi Protect TLS certs")
    p_trust.add_argument("-c", "--config", default=None, help="Path to YAML config file")
    p_trust.add_argument("--pin", action="store_true", help="Save fetched fingerprints to state_dir")
    p_trust.add_argument("--control-fingerprint", default="", help="Expected control/media SHA-256")
    p_trust.add_argument("--search-fingerprint", default="", help="Expected search port SHA-256")

    p_init = sub.add_parser("init", help="Generate a starter YAML config file")
    p_init.add_argument("-o", "--output", default="config.yaml", help="Output path")
    p_init.add_argument("--controller", default="192.168.1.1", help="UniFi Protect IP/host")
    p_init.add_argument("--ollama", default="http://127.0.0.1:11434", help="Ollama base URL")
    p_init.add_argument("--model", default="qwen3.5:9b", help="Vision model name")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing file")

    p_faces = sub.add_parser("faces", help="Inspect the known-faces gallery and test recognition")
    faces_sub = p_faces.add_subparsers(dest="faces_cmd", required=True)
    for name, help_text in (
        ("list", "Show gallery people, reference counts and similarity diagnostics"),
        ("sync", "Re-scan the gallery and refresh the embedding cache"),
    ):
        fp = faces_sub.add_parser(name, help=help_text)
        fp.add_argument("-c", "--config", default=None, help="Path to YAML config file")
        fp.add_argument("--json", action="store_true", help="Emit JSON")
        if name == "sync":
            fp.add_argument("--force", action="store_true", help="Ignore the cache and re-embed all")
    fp = faces_sub.add_parser("test", help="Detect and match faces in images or video files")
    fp.add_argument("paths", nargs="+", help="Image (.jpg/.png/.webp) or video (.mp4) files")
    fp.add_argument("-c", "--config", default=None, help="Path to YAML config file")
    fp.add_argument("--json", action="store_true", help="Emit JSON")
    fp.add_argument("--fps", type=float, default=2.0, help="Video sampling rate")
    fp.add_argument("--max-frames", type=int, default=60, help="Max frames per video")

    macos_cli.add_commands(sub)
    p_doctor = sub.add_parser("doctor", help="Check Keystone dependencies and network readiness")
    p_doctor.add_argument("-c", "--config", default=None, help="Path to YAML config file")

    args = parser.parse_args(argv)
    if args.subcommand == "macos":
        return macos_cli.command(args)
    if args.subcommand == "doctor":
        return doctor.command(args.config)
    if args.subcommand == "init":
        return _cmd_init(args)
    if args.subcommand == "trust":
        return _cmd_trust(args)
    if args.subcommand == "faces":
        return _cmd_faces(args)
    if args.subcommand == "run":
        cfg = load_config(args.config)
        _setup_logging(cfg.log_level)
        asyncio.run(_run_daemon(cfg))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
