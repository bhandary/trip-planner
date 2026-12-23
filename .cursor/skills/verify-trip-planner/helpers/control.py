#!/usr/bin/env python3
"""Launch, check, drive, and stop a local trip-planner verification instance.

Scratch (pids) lives in /tmp/trip-planner-verify and is removed on cleanup.
Evidence under .cursor/skills/verify-trip-planner/evidence is never removed.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SKILL = Path(__file__).resolve().parents[1]
HELPERS = Path(__file__).resolve().parent
EVIDENCE_ROOT = SKILL / "evidence"
RUN_FILE = Path("/tmp/trip-planner-verify/run.json")
PLACEHOLDER_OPENAI_KEY = "sk-verify-placeholder"
TODAY = "2026-12-14"
CHROME = os.environ.get("CHROME_PATH", "/usr/local/bin/google-chrome")

PROFILES = {
    "default": {"backend_port": 18724, "ui_port": 18730, "stub_port": None},
    "kiwi-403": {"backend_port": 18725, "ui_port": 18731, "stub_port": 18726},
}

BLOCKED_UNSET = (
    "TAVILY_API_KEY",
    "GOOGLE_MAPS_API_KEY",
    "GOOGLE_MAPS_KEY",
    "LANGSMITH_API_KEY",
    "TRIP_PLANNER_KIWI_URL",
)


def fail(message: str, code: int = 1) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def load_run() -> dict:
    if not RUN_FILE.exists():
        return {"profiles": {}}
    return json.loads(RUN_FILE.read_text())


def save_run(data: dict) -> None:
    RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUN_FILE.write_text(json.dumps(data, indent=2) + "\n")


def parse_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    found: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        found[key.strip()] = value
    return found


def reject_repo_env() -> None:
    """A repo .env is loaded over the process environment by langgraph dev."""
    found = parse_env_file(REPO / ".env")
    problems: list[str] = []
    for key in BLOCKED_UNSET:
        if found.get(key, "").strip():
            problems.append(f"{key} is set")
    openai = found.get("OPENAI_API_KEY", "").strip()
    if openai and openai != PLACEHOLDER_OPENAI_KEY:
        problems.append("OPENAI_API_KEY is set to something other than the verification placeholder")
    fake = found.get("TRIP_PLANNER_FAKE_LLM", "").strip()
    if fake and fake != "1":
        problems.append("TRIP_PLANNER_FAKE_LLM is not 1")
    today = found.get("TRIP_PLANNER_TODAY", "").strip()
    if today and today != TODAY:
        problems.append(f"TRIP_PLANNER_TODAY is not {TODAY}")
    if problems:
        fail(
            "Refusing to launch. `.env` would override this run ("
            + "; ".join(problems)
            + "). Move that file aside. Values were not printed."
        )


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def listen_inodes(port: int) -> set[str]:
    hex_port = f"{port:04X}"
    inodes: set[str] = set()
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        path = Path(name)
        if not path.exists():
            continue
        lines = path.read_text().splitlines()[1:]
        for line in lines:
            fields = line.split()
            if len(fields) < 10:
                continue
            local, state, inode = fields[1], fields[3], fields[9]
            if state != "0A":
                continue
            if local.rsplit(":", 1)[-1].upper() != hex_port:
                continue
            inodes.add(inode)
    return inodes


def listener_pids(port: int) -> list[int]:
    inodes = listen_inodes(port)
    if not inodes:
        return []
    found: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        fd_dir = entry / "fd"
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith("socket:[") and target[8:-1] in inodes:
                found.append(int(entry.name))
                break
    return found


def same_group(pid: int, pgid: int) -> bool:
    try:
        return os.getpgid(pid) == pgid
    except OSError:
        return False


def port_owned_by(port: int, pgid: int) -> bool:
    pids = listener_pids(port)
    return bool(pids) and all(same_group(pid, pgid) for pid in pids)


def http_ok(url: str, timeout: float = 3, data: bytes | None = None, headers: dict | None = None) -> tuple[int, str]:
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return 0, str(exc)


def wait_http(url: str, seconds: float) -> tuple[int, str]:
    deadline = time.time() + seconds
    last = (0, "")
    while time.time() < deadline:
        last = http_ok(url)
        if last[0] == 200:
            return last
        time.sleep(0.4)
    return last


def read_environ(pid: int) -> dict[str, str]:
    raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    found: dict[str, str] = {}
    for item in raw:
        if not item or b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        found[key.decode()] = value.decode()
    return found


def spawn(cmd: list[str], env: dict[str, str], log_path: Path, cwd: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "OPENAI_API_KEY",
        "TAVILY_API_KEY",
        "GOOGLE_MAPS_API_KEY",
        "GOOGLE_MAPS_KEY",
        "LANGSMITH_API_KEY",
        "TRIP_PLANNER_KIWI_URL",
        "TRIP_PLANNER_FAKE_LLM",
        "TRIP_PLANNER_TODAY",
        "TRIP_PLANNER_MODEL",
        "CURSOR_AGENT",
    ):
        env.pop(key, None)
    env["OPENAI_API_KEY"] = PLACEHOLDER_OPENAI_KEY
    env["TRIP_PLANNER_FAKE_LLM"] = "1"
    env["TRIP_PLANNER_TODAY"] = TODAY
    env["OPENAI_MODEL"] = "gpt-4.1-mini"
    return env


def profile_record(name: str) -> dict:
    data = load_run()
    record = data.get("profiles", {}).get(name)
    if not record:
        fail(f"profile {name} is not running. Launch it first.")
    return record


def cmd_launch(profile: str) -> None:
    if profile not in PROFILES:
        fail(f"unknown profile {profile}")
    spec = PROFILES[profile]
    reject_repo_env()
    if not (REPO / ".venv/bin/langgraph").exists():
        fail(
            "Missing .venv. From the repo root:\n"
            "  python3 -m venv .venv\n"
            '  .venv/bin/pip install -e ".[dev]"'
        )
    if not (REPO / "ui/node_modules/.bin/next").exists():
        fail("Missing ui/node_modules. From ui/: pnpm install --frozen-lockfile")
    if not Path(CHROME).exists():
        fail(f"Chrome not found at {CHROME}. Set CHROME_PATH.")

    data = load_run()
    current = data.get("profiles", {}).get(profile)
    if current and pid_alive(current.get("backend_pid")):
        fail(f"profile {profile} is already running (pid {current['backend_pid']}). Cleanup before a second launch.")
    for name, other in data.get("profiles", {}).items():
        if name != profile and (pid_alive(other.get("ui_pid")) or pid_alive(other.get("backend_pid"))):
            fail(
                f"profile {name} is still running. Next.js allows one next dev in ui/. "
                f"Run cleanup --profile {name} first. This launch will not kill it."
            )

    for label, port in (
        ("backend", spec["backend_port"]),
        ("ui", spec["ui_port"]),
        ("stub", spec["stub_port"]),
    ):
        if port and listener_pids(port):
            fail(
                f"{label} port {port} is already in use by pid(s) {listener_pids(port)}. "
                "This run will not kill a process it did not start."
            )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    evidence = EVIDENCE_ROOT / f"{stamp}-{profile}"
    evidence.mkdir(parents=True)
    record: dict = {
        "profile": profile,
        "backend_port": spec["backend_port"],
        "ui_port": spec["ui_port"],
        "stub_port": spec["stub_port"],
        "evidence": str(evidence),
        "started": stamp,
    }

    if spec["stub_port"]:
        stub_log = evidence / "stub.log"
        proc = spawn(
            [sys.executable, str(HELPERS / "kiwi_403_stub.py"), str(spec["stub_port"])],
            base_env(),
            stub_log,
            REPO,
        )
        record["stub_pid"] = proc.pid
        record["stub_pgid"] = proc.pid
        deadline = time.time() + 10
        status, _body = 0, ""
        while time.time() < deadline:
            status, _body = http_ok(f"http://127.0.0.1:{spec['stub_port']}/mcp")
            if status == 403:
                break
            time.sleep(0.2)
        if status != 403:
            fail(f"kiwi stub did not return 403 (got {status})")

    backend_env = base_env()
    backend_env["PORT"] = str(spec["backend_port"])
    backend_env["CORS_ALLOW_ORIGINS"] = (
        f"http://127.0.0.1:{spec['ui_port']},http://localhost:{spec['ui_port']}"
    )
    if spec["stub_port"]:
        backend_env["TRIP_PLANNER_KIWI_URL"] = f"http://127.0.0.1:{spec['stub_port']}/mcp"
    backend = spawn(
        ["sh", str(REPO / "scripts/start-backend.sh")],
        backend_env,
        evidence / "backend.log",
        REPO,
    )
    record["backend_pid"] = backend.pid
    record["backend_pgid"] = backend.pid

    ui_env = base_env()
    ui_env.pop("OPENAI_API_KEY", None)
    ui_env["PORT"] = str(spec["ui_port"])
    ui_env["NEXT_PUBLIC_API_URL"] = "/api"
    ui_env["NEXT_PUBLIC_ASSISTANT_ID"] = "trip_planner"
    ui_env["LANGGRAPH_API_URL"] = f"http://127.0.0.1:{spec['backend_port']}"
    ui_env["AUTH_SECRET"] = "verify-placeholder-auth-secret-not-for-production"
    ui_env["AUTH_URL"] = f"http://127.0.0.1:{spec['ui_port']}"
    ui_env["AUTH_TRUST_HOST"] = "true"
    ui_env["E2E_TEST_AUTH"] = "1"
    ui = spawn(
        [
            "pnpm",
            "exec",
            "next",
            "dev",
            "--hostname",
            "127.0.0.1",
            "--port",
            str(spec["ui_port"]),
        ],
        ui_env,
        evidence / "ui.log",
        REPO / "ui",
    )
    record["ui_pid"] = ui.pid
    record["ui_pgid"] = ui.pid

    data.setdefault("profiles", {})[profile] = record
    save_run(data)

    deadline = time.time() + 120
    health = ok = ui_health = 0
    health_body = ui_body = ""
    while time.time() < deadline:
        if not pid_alive(backend.pid) or not pid_alive(ui.pid):
            break
        health, health_body = http_ok(f"http://127.0.0.1:{spec['backend_port']}/health")
        ok, _ok_body = http_ok(f"http://127.0.0.1:{spec['backend_port']}/ok")
        ui_health, ui_body = http_ok(f"http://127.0.0.1:{spec['ui_port']}/health")
        if (
            health == 200
            and ok == 200
            and ui_health == 200
            and "ok" in health_body.lower()
            and "ok" in ui_body.lower()
        ):
            break
        time.sleep(0.4)
    ready = (
        health == 200
        and ok == 200
        and ui_health == 200
        and "ok" in health_body.lower()
        and "ok" in ui_body.lower()
        and pid_alive(backend.pid)
        and pid_alive(ui.pid)
    )
    if not ready:
        log_text = ""
        ui_log = evidence / "ui.log"
        if ui_log.exists():
            log_text = ui_log.read_text(errors="replace")[-2000:]
        for key in ("ui_pgid", "backend_pgid", "stub_pgid"):
            kill_group(record.get(key))
        data.get("profiles", {}).pop(profile, None)
        if data.get("profiles"):
            save_run(data)
        elif RUN_FILE.exists():
            RUN_FILE.unlink()
        hint = ""
        if "Another next dev server is already running" in log_text:
            hint = " Next.js allows one next dev in ui/. Cleanup the other profile first."
        fail(
            "launch did not become usable: "
            f"backend /health={health} /ok={ok} ui /health={ui_health}. "
            f"Logs: {evidence}/backend.log {evidence}/ui.log.{hint}"
        )
    print(f"ready profile={profile}")
    print(f"ui=http://127.0.0.1:{spec['ui_port']}")
    print(f"api=http://127.0.0.1:{spec['backend_port']}")
    print(f"evidence={evidence}")


def check_profile(profile: str) -> None:
    record = profile_record(profile)
    problems: list[str] = []
    backend_pid = record["backend_pid"]
    ui_pid = record["ui_pid"]
    if not pid_alive(backend_pid):
        problems.append(f"backend pid {backend_pid} is not running")
    if not pid_alive(ui_pid):
        problems.append(f"ui pid {ui_pid} is not running")
    if record.get("stub_pid") and not pid_alive(record["stub_pid"]):
        problems.append(f"stub pid {record['stub_pid']} is not running")
    if pid_alive(backend_pid) and not port_owned_by(record["backend_port"], record["backend_pgid"]):
        problems.append(
            f"port {record['backend_port']} is not owned by backend pgid {record['backend_pgid']} "
            f"(listeners {listener_pids(record['backend_port'])})"
        )
    if pid_alive(ui_pid) and not port_owned_by(record["ui_port"], record["ui_pgid"]):
        problems.append(
            f"port {record['ui_port']} is not owned by ui pgid {record['ui_pgid']} "
            f"(listeners {listener_pids(record['ui_port'])})"
        )

    api = f"http://127.0.0.1:{record['backend_port']}"
    ui = f"http://127.0.0.1:{record['ui_port']}"
    health, health_body = http_ok(f"{api}/health")
    ok, _ok_body = http_ok(f"{api}/ok")
    search, search_body = http_ok(
        f"{api}/assistants/search",
        data=b'{"graph_id":"trip_planner","limit":1}',
        headers={"Content-Type": "application/json"},
    )
    ui_health, ui_body = http_ok(f"{ui}/health")
    if health != 200 or "ok" not in health_body.lower():
        problems.append(f"/health -> {health}")
    if ok != 200:
        problems.append(f"/ok -> {ok}")
    if search != 200 or '"graph_id":"trip_planner"' not in search_body.replace(" ", ""):
        problems.append("assistants/search did not return graph_id trip_planner")
    if ui_health != 200 or "ok" not in ui_body.lower():
        problems.append(f"ui /health -> {ui_health}")

    if pid_alive(backend_pid):
        env = read_environ(backend_pid)
        if env.get("TRIP_PLANNER_FAKE_LLM") != "1":
            problems.append("TRIP_PLANNER_FAKE_LLM is not 1")
        if env.get("TRIP_PLANNER_TODAY") != TODAY:
            problems.append(f"TRIP_PLANNER_TODAY is not {TODAY}")
        if env.get("OPENAI_API_KEY") != PLACEHOLDER_OPENAI_KEY:
            problems.append("OPENAI_API_KEY is not the verification placeholder")
        for key in ("TAVILY_API_KEY", "GOOGLE_MAPS_API_KEY", "GOOGLE_MAPS_KEY", "LANGSMITH_API_KEY"):
            if env.get(key, "").strip():
                problems.append(f"{key} is set on the backend")
        kiwi = env.get("TRIP_PLANNER_KIWI_URL", "").strip()
        if profile == "kiwi-403":
            expected = f"http://127.0.0.1:{record['stub_port']}/mcp"
            if kiwi != expected:
                problems.append("TRIP_PLANNER_KIWI_URL does not point at this run's stub")
            status, body = http_ok(expected)
            if status != 403 or "403" not in body:
                problems.append(f"stub GET -> {status}")
        elif kiwi:
            problems.append("default profile has TRIP_PLANNER_KIWI_URL set")

    evidence = Path(record["evidence"])
    lines = [
        f"profile={profile}",
        f"ui={ui}",
        f"api={api}",
        f"evidence={evidence}",
        f"backend_pid={backend_pid}",
        f"ui_pid={ui_pid}",
    ]
    if problems:
        lines.append("FAIL")
        lines.extend(problems)
    else:
        lines.append("PASS")
    text = "\n".join(lines) + "\n"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "doctor.txt").write_text(text)
    print(text, end="")
    if problems:
        raise SystemExit(1)


def cmd_drive(profile: str, feature: str) -> None:
    allowed = {
        "default": {"landing-summary", "plan-trip"},
        "kiwi-403": {"kiwi-403", "follow-up"},
    }
    if feature not in allowed.get(profile, set()):
        fail(f"feature {feature} runs on { {f for f, names in allowed.items() if feature in names} }, not {profile}")
    record = profile_record(profile)
    check_profile(profile)
    out = Path(record["evidence"]) / feature
    cmd = [
        "node",
        str(HELPERS / "drive.mjs"),
        "--feature",
        feature,
        "--ui",
        f"http://127.0.0.1:{record['ui_port']}",
        "--api",
        f"http://127.0.0.1:{record['backend_port']}",
        "--out",
        str(out),
    ]
    if feature == "kiwi-403":
        cmd.extend(["--stub-log", str(Path(record["evidence"]) / "stub.log")])
    env = os.environ.copy()
    env.pop("CURSOR_AGENT", None)
    env["CHROME_PATH"] = CHROME
    result = subprocess.run(cmd, cwd=REPO, env=env)
    if result.returncode != 0:
        fail(f"drive {feature} failed. Evidence: {out}")
    print(f"evidence={out}")


def kill_group(pgid: int | None) -> None:
    if not pgid:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            os.killpg(pgid, 0)
        except OSError:
            return
        time.sleep(0.2)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        return


def cmd_cleanup(profile: str | None) -> None:
    data = load_run()
    names = [profile] if profile else list(data.get("profiles", {}))
    kept: list[str] = []
    for name in names:
        record = data.get("profiles", {}).get(name)
        if not record:
            print(f"profile {name} was not running")
            continue
        for key in ("ui_pgid", "backend_pgid", "stub_pgid"):
            kill_group(record.get(key))
        evidence = record.get("evidence")
        if evidence:
            kept.append(evidence)
            print(f"stopped {name}; evidence remains at {evidence}")
        data.get("profiles", {}).pop(name, None)
    if data.get("profiles"):
        save_run(data)
    elif RUN_FILE.exists():
        RUN_FILE.unlink()
    for evidence in kept:
        if not Path(evidence).is_dir():
            fail(f"evidence directory missing after cleanup: {evidence}")
    print("cleanup done")


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive a local trip-planner verification instance.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    launch = sub.add_parser("launch")
    launch.add_argument("--profile", default="default", choices=sorted(PROFILES))

    doctor = sub.add_parser("doctor")
    doctor.add_argument("--profile", default="default", choices=sorted(PROFILES))

    drive = sub.add_parser("drive")
    drive.add_argument("feature")
    drive.add_argument("--profile", default=None)

    cleanup = sub.add_parser("cleanup")
    cleanup.add_argument("--profile", default=None)

    args = parser.parse_args()
    if args.cmd == "launch":
        cmd_launch(args.profile)
    elif args.cmd == "doctor":
        check_profile(args.profile)
    elif args.cmd == "drive":
        profile = args.profile
        if profile is None:
            profile = "kiwi-403" if args.feature in {"kiwi-403", "follow-up"} else "default"
        cmd_drive(profile, args.feature)
    elif args.cmd == "cleanup":
        cmd_cleanup(args.profile)


if __name__ == "__main__":
    main()
