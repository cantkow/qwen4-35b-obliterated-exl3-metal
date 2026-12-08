"""Render a macOS launchd user LaunchAgent plist under tf_cache."""

from __future__ import annotations

import plistlib
import sys
from pathlib import Path

from .config import ROOT, Settings

LABEL = "dev.tensorfold.qwen4-35b-obliterated-exl3-metal"


def render(s: Settings, *, host: str | None = None, port: int | None = None) -> str:
    env: dict[str, str] = {}
    if host is not None:
        env["HOST"] = host
    if port is not None:
        env["PORT"] = str(port)
    if s.drafter != "radixark":
        env["DRAFTER"] = s.drafter
    env.update(s.serve_env())

    payload: dict[str, object] = {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, "-m", "mac", "up", "--foreground", "--no-download"],
        "WorkingDirectory": str(ROOT),
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": str(s.log_file),
        "StandardErrorPath": str(s.log_file),
    }
    if env:
        payload["EnvironmentVariables"] = env
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def write(s: Settings, *, host: str | None = None, port: int | None = None) -> Path:
    s.tf_cache_dir.mkdir(parents=True, exist_ok=True)
    out = s.tf_cache_dir / f"{LABEL}.plist"
    out.write_text(render(s, host=host, port=port), encoding="utf-8")
    return out
