"""Set up Keystone and switch between desktop services and system LaunchDaemons."""

from __future__ import annotations

import argparse
import fcntl
import ipaddress
import os
import plistlib
import pwd
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

from .brand import env_var
from .config import Config, VisionConfig, load_config
from .homebrew import POSTGRES_FORMULAS, installed_prefix
from .launchd import AIPORT_SOCKET
from .macos_postgres import PG_ADMIN_URL, Cluster, find_cluster, provision, run, write_file

LABEL = "com.seearms.keystone"
LABELS = (LABEL, f"{LABEL}.ollama", f"{LABEL}.postgres")
DAEMONS = Path("/Library/LaunchDaemons")
LAUNCHCTL = "/bin/launchctl"
PMSET = "/usr/bin/pmset"
POWER_OPTIONS = ("-a", "sleep", "0", "autorestart", "1", "womp", "1")


def config_path(prefix: Path) -> Path:
    return prefix / "etc/keystone/config.yaml"


def default_config_path(config_arg: str | None) -> str | None:
    """Fall back to the Homebrew config on macOS when no path or KEYSTONE_CONFIG is set."""
    if config_arg is None and sys.platform == "darwin" and not os.environ.get(env_var("CONFIG")):
        try:
            default = config_path(installed_prefix())
            if default.is_file():
                return str(default)
        except RuntimeError:
            pass
    return config_arg


def add_commands(parsers) -> None:
    macos = parsers.add_parser("macos", help="Configure Homebrew PostgreSQL and macOS services")
    commands = macos.add_subparsers(dest="macos_command", required=True)
    setup = commands.add_parser("setup", help="Configure Keystone and Homebrew PostgreSQL")
    setup.add_argument("-c", "--config", type=Path)
    setup.add_argument("--controller", help="Protect IPv4 address")
    setup.add_argument("--ollama", help="Ollama base URL, or 'disabled'")
    setup.add_argument("--non-interactive", action="store_true")

    install = commands.add_parser("install-daemons", help="Install system LaunchDaemons (requires sudo)")
    install.add_argument("-c", "--config", type=Path)
    install.add_argument("--with-ollama", action="store_true")
    install.add_argument("--configure-power", action="store_true")
    commands.add_parser("uninstall-daemons", help="Remove Keystone system LaunchDaemons (requires sudo)")


@contextmanager
def _setup_lock(prefix: Path):
    path = prefix / "var/keystone-setup.lock"
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _setup(args: argparse.Namespace, prefix: Path) -> None:
    user = pwd.getpwuid(os.geteuid()).pw_name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", user) or user in ("keystone", "unifi-protect"):
        raise ValueError("The Homebrew owner needs a distinct PostgreSQL-compatible username.")

    path = (args.config or config_path(prefix)).expanduser().absolute()
    if path.is_symlink():
        raise ValueError(f"Refusing to replace symlink {path}")
    original = yaml.safe_load(path.read_text()) if path.exists() else None
    if original is not None and not isinstance(original, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    data = original or {}
    controller = data.setdefault("controller", {})
    device = data.setdefault("device", {})
    vision = data.setdefault("vision", {})
    host = args.controller or controller.get("host")
    if not host and not args.non_interactive:
        host = input("Protect IPv4 address: ").strip()
    try:
        ip = ipaddress.IPv4Address(str(host))
    except ValueError as exc:
        raise ValueError("Supply your Protect IPv4 address with --controller.") from exc
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
        raise ValueError("Protect must have a LAN IPv4 address.")
    controller["host"] = str(ip)
    if args.ollama is not None or not vision:
        from .doctor import ollama_reachable

        endpoint = args.ollama
        default_endpoint = VisionConfig().base_url
        if endpoint is None and ollama_reachable(default_endpoint):
            endpoint = default_endpoint
        if endpoint is None and not args.non_interactive:
            endpoint = input("Ollama base URL (leave blank to disable descriptions): ").strip()
        if endpoint and endpoint != "disabled":
            if not endpoint.startswith(("http://", "https://")):
                raise ValueError("The Ollama base URL must start with http:// or https://.")
            vision.update(provider="ollama", base_url=endpoint)
        else:
            vision["provider"] = "disabled"

    cluster = find_cluster(prefix, device.get("psql_path", ""))
    device.update(
        sync_postgres_password=True,
        postgres_admin_url=PG_ADMIN_URL,
        psql_path=str(cluster.bin / "psql"),
    )
    state = data.setdefault("state_dir", str(prefix / "var/lib/keystone"))
    if not Path(state).expanduser().is_absolute():
        raise ValueError("macOS services require an absolute state_dir.")
    data.setdefault("acceleration", {}).setdefault("ffmpeg_hwaccel", "none")
    updated = yaml.safe_dump(data, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Validate through the normal config loader before changing PostgreSQL.
    with tempfile.NamedTemporaryFile(mode="w") as candidate:
        candidate.write(updated)
        candidate.flush()
        cfg = load_config(candidate.name, use_env=False)
    cfg.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    provision(cluster, str(ip), user)
    if not path.exists() or yaml.safe_load(path.read_text()) != data:
        write_file(path, updated.encode(), 0o640)
    else:
        path.chmod(0o640)

    default_path = config_path(prefix).expanduser().absolute()
    print(f"Configured {path}")
    if path == default_path:
        print(f"Desktop: brew services start {cluster.formula} && brew services start keystone")
        print("Headless or AI Port TCP 443: sudo keystone macos install-daemons")
        print(f"Dashboard port: {cfg.web.port}. Logs: {prefix / 'var/log/keystone'}")
        print("Start the services, run keystone doctor, then adopt Keystone in UniFi Protect.")
    else:
        quoted = shlex.quote(str(path))
        print(f"Desktop: brew services start {cluster.formula} && keystone run -c {quoted}")
        print(f"Headless or AI Port TCP 443: sudo keystone macos install-daemons -c {quoted}")
        print(f"Dashboard port: {cfg.web.port}. Logs: {prefix / 'var/log/keystone'}")
        print(f"Start the services, run keystone doctor -c {quoted}, then adopt Keystone in UniFi Protect.")


def _plists(
    prefix: Path, cluster: Cluster, cfg: Config, path: Path, owner: pwd.struct_passwd,
    *, with_ollama: bool,
) -> dict[str, dict]:
    log_dir = prefix / "var/log/keystone"
    jobs = {
        f"{LABEL}.postgres": [str(cluster.bin / "postgres"), "-D", str(cluster.data)],
        LABEL: [str(prefix / "bin/keystone"), "run", "-c", str(path)],
    }
    if with_ollama:
        jobs[f"{LABEL}.ollama"] = [str(prefix / "bin/ollama"), "serve"]

    plists = {}
    for label, argv in jobs.items():
        log_name = label.removeprefix(LABEL).lstrip(".") or "keystone"
        plists[label] = {
            "Label": label,
            "ProgramArguments": argv,
            "UserName": owner.pw_name,
            "WorkingDirectory": str(owner.pw_dir),
            "RunAtLoad": True,
            "KeepAlive": True,
            "ThrottleInterval": 10,
            "EnvironmentVariables": {
                "HOME": owner.pw_dir,
                "PATH": f"{prefix}/bin:{cluster.bin}:/usr/bin:/bin:/usr/sbin:/sbin",
            },
            "StandardOutPath": str(log_dir / f"{log_name}.log"),
            "StandardErrorPath": str(log_dir / f"{log_name}.log"),
        }
    if cfg.aiport.enabled and cfg.aiport.mgmt_port == 443:
        plists[LABEL]["Sockets"] = {
            AIPORT_SOCKET: {
                "SockFamily": "IPv4",
                "SockType": "stream",
                "SockProtocol": "TCP",
                "SockNodeName": cfg.effective_aiport_bind_host or "0.0.0.0",
                "SockServiceName": "443",
            }
        }
    return plists


def _is_loaded(target: str) -> bool:
    return run(LAUNCHCTL, "print", target, check=False).returncode == 0


def _bootout(target: str) -> None:
    if _is_loaded(target):
        run(LAUNCHCTL, "bootout", target)


def _stop_brew_agents(
    owner: pwd.struct_passwd, formulas: list[str]
) -> tuple[list[tuple[str, Path]], list[Path]]:
    """Stop Homebrew LaunchAgents without deleting their plists yet so rollback can restore them."""
    stopped: list[tuple[str, Path]] = []
    agent_plists: list[Path] = []
    for formula in formulas:
        label = f"homebrew.mxcl.{formula}"
        plist = Path(owner.pw_dir) / "Library/LaunchAgents" / f"{label}.plist"
        agent_plists.append(plist)
        for domain in ("gui", "user"):
            target = f"{domain}/{owner.pw_uid}/{label}"
            if _is_loaded(target):
                run(LAUNCHCTL, "bootout", target)
                if plist.is_file():
                    stopped.append((f"{domain}/{owner.pw_uid}", plist))
    return stopped, agent_plists


def _install(args: argparse.Namespace, prefix: Path) -> None:
    path = (args.config or config_path(prefix)).expanduser().resolve()
    cfg = load_config(path, use_env=False)
    if not cfg.device.enabled:
        raise RuntimeError(
            "keystone macos install-daemons manages the primary AI Key and PostgreSQL services; "
            "for a standalone AI Port on macOS, use a dedicated launchd plist or the README's pf redirect."
        )
    cluster = next(
        (Cluster(prefix, formula) for formula in POSTGRES_FORMULAS
         if cfg.device.psql_path == str(prefix / "opt" / formula / "bin/psql")),
        None,
    )
    if cluster is None or not (cluster.data / "keystone.conf").is_file():
        raise RuntimeError("Run keystone macos setup before installing LaunchDaemons.")
    uid = (prefix / "bin/brew").stat().st_uid
    if uid == 0 or cluster.data.stat().st_uid != uid:
        raise RuntimeError("Homebrew and PostgreSQL must have the same non-root owner.")
    owner = pwd.getpwuid(uid)
    plists = _plists(prefix, cluster, cfg, path, owner, with_ollama=args.with_ollama)
    for plist in plists.values():
        if not shutil.which(plist["ProgramArguments"][0]):
            raise RuntimeError(f"Missing executable {plist['ProgramArguments'][0]}")
    log_dir = prefix / "var/log/keystone"
    run("/bin/mkdir", "-p", log_dir, user=uid, group=owner.pw_gid, extra_groups=[])

    formulas = ["keystone", cluster.formula]
    if args.with_ollama:
        formulas.append("ollama")

    previous_daemons: dict[str, tuple[bytes | None, bool]] = {}
    for label in LABELS:
        target = DAEMONS / f"{label}.plist"
        old_bytes = target.read_bytes() if target.is_file() else None
        previous_daemons[label] = (old_bytes, _is_loaded(f"system/{label}"))

    stopped_agents: list[tuple[str, Path]] = []
    agent_plists: list[Path] = []
    loaded: list[str] = []
    try:
        stopped_agents, agent_plists = _stop_brew_agents(owner, formulas)
        for label in LABELS:
            if previous_daemons[label][1]:
                run(LAUNCHCTL, "bootout", f"system/{label}")
        for label, plist in plists.items():
            target = DAEMONS / f"{label}.plist"
            write_file(target, plistlib.dumps(plist), 0o644)
            os.chown(target, 0, 0)  # root:wheel
            run(LAUNCHCTL, "enable", f"system/{label}")
            run(LAUNCHCTL, "bootstrap", "system", target)
            loaded.append(label)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        for label in reversed(loaded):
            run(LAUNCHCTL, "bootout", f"system/{label}", check=False)
        for label, (old_bytes, was_loaded) in previous_daemons.items():
            target = DAEMONS / f"{label}.plist"
            if old_bytes is None:
                target.unlink(missing_ok=True)
            else:
                write_file(target, old_bytes, 0o644)
                os.chown(target, 0, 0)
                if was_loaded:
                    run(LAUNCHCTL, "enable", f"system/{label}", check=False)
                    run(LAUNCHCTL, "bootstrap", "system", target, check=False)
        for domain_target, agent_plist in stopped_agents:
            run(LAUNCHCTL, "bootstrap", domain_target, agent_plist, check=False)
        raise

    for label in LABELS:
        if label not in plists:
            (DAEMONS / f"{label}.plist").unlink(missing_ok=True)
    for agent_plist in agent_plists:
        run("/bin/rm", "-f", agent_plist, user=owner.pw_uid, group=owner.pw_gid, extra_groups=[])
    if args.configure_power:
        run(PMSET, *POWER_OPTIONS)
    else:
        print(f"Optional headless power settings: sudo pmset {' '.join(POWER_OPTIONS)}")
    print(f"Installed Keystone system services as {owner.pw_name}. Logs: {log_dir}")


def command(args: argparse.Namespace) -> int:
    try:
        if sys.platform != "darwin":
            raise RuntimeError("keystone macos is available on macOS.")
        action = args.macos_command
        if action == "setup":
            if os.geteuid() == 0:
                raise RuntimeError("Run setup as the Homebrew owner without sudo.")
            prefix = installed_prefix()
            with _setup_lock(prefix):
                _setup(args, prefix)
        else:
            if os.geteuid() != 0:
                raise RuntimeError(f"Run sudo keystone macos {action}.")
            if action == "install-daemons":
                _install(args, installed_prefix())
            else:
                for label in LABELS:
                    _bootout(f"system/{label}")
                    (DAEMONS / f"{label}.plist").unlink(missing_ok=True)
                print("Removed Keystone system services. Configuration, database and state are preserved.")
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, EOFError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        print(f"macOS {args.macos_command}: {exc}", file=sys.stderr)
        return 1
    return 0
