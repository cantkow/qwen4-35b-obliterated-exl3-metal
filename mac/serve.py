"""Start, stop, inspect, and chat with the TensorFold native Metal server."""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import engine, weights
from .config import Settings


def _mac_info() -> tuple[str, int] | None:
    if platform.system() != "Darwin":
        return None
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        return chip, mem_bytes // (1 << 30)
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return None


def _read_pid(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, ProcessLookupError, PermissionError):
        return None


def _base_url(s: Settings) -> str:
    host = "127.0.0.1" if s.host in ("0.0.0.0", "::") else s.host
    return f"http://{host}:{s.port}"


def _wait_ready(s: Settings, proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> None:
    url = f"{_base_url(s)}/v1/models"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early (code {proc.returncode}); see {s.log_file}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"timed out waiting for {url}; see {s.log_file}")


def up(s: Settings, *, foreground: bool = False, download: bool = True) -> None:
    if not foreground:
        existing = _read_pid(s.pid_file)
        if existing is not None:
            print(f"already running (pid {existing}) at {_base_url(s)}/v1")
            return

    if s.min_ram_gib > 0:
        info = _mac_info()
        if info is None:
            raise RuntimeError("macOS Apple Silicon sysctl unavailable; set min_ram_gib = 0 to skip check")
        chip, ram_gib = info
        if ram_gib < s.min_ram_gib:
            raise RuntimeError(
                f"{chip} has {ram_gib} GiB unified memory (need >= {s.min_ram_gib} GiB); "
                "lower min_ram_gib or context to override"
            )

    weights.ensure_staged(s, download=download)
    engine.ensure_binary(s)

    env = os.environ.copy()
    env.update(s.serve_env())
    args = s.serve_args()

    if foreground:
        os.execvpe(args[0], args, env)

    s.tf_cache_dir.mkdir(parents=True, exist_ok=True)
    log = s.log_file.open("ab")
    proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    s.pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    try:
        _wait_ready(s, proc)
    except Exception:
        if proc.poll() is None:
            proc.terminate()
        raise
    print(f"ready (pid {proc.pid}) at {_base_url(s)}/v1  log={s.log_file}")


def down(s: Settings) -> None:
    pid = _read_pid(s.pid_file)
    if pid is None:
        s.pid_file.unlink(missing_ok=True)
        print("not running")
        return
    os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.25)
    s.pid_file.unlink(missing_ok=True)
    print(f"stopped pid {pid}")


def status(s: Settings) -> str:
    lines: list[str] = []
    pid = _read_pid(s.pid_file)
    lines.append(f"pid:    {pid if pid is not None else 'not managed / stopped'}")
    info = _mac_info()
    if info:
        lines.append(f"host:   {info[0]} ({info[1]} GiB unified memory)")
    url = f"{_base_url(s)}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [f"{m['id']} (ctx={m.get('context_length')})" for m in data.get("data", [])]
            lines.append(f"health: 200 OK - {', '.join(models)}")
    except Exception as exc:
        lines.append(f"health: unreachable ({exc})")
    return "\n".join(lines)


def tail(s: Settings, n: int = 40) -> str:
    if not s.log_file.is_file():
        return f"(no log file at {s.log_file})"
    lines = s.log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def chat(s: Settings, prompt: str, *, max_tokens: int = 256, thinking: bool | None = None) -> str:
    body: dict[str, object] = {
        "model": s.served_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    headers = {"Content-Type": "application/json"}
    if s.api_key:
        headers["Authorization"] = f"Bearer {s.api_key}"
    req = urllib.request.Request(
        f"{_base_url(s)}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    ct = usage.get("completion_tokens", 0)
    out: list[str] = []
    if msg.get("reasoning_content"):
        out.append(f"<think>\n{msg['reasoning_content']}\n</think>\n")
    out.append(msg.get("content") or "")
    out.append(f"\n[{usage.get('prompt_tokens', 0)} prompt, {ct} completion in {dt:.2f}s ({ct / max(dt, 1e-6):.1f} tok/s)]")
    return "".join(out)
