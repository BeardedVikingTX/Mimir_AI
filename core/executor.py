#!/usr/bin/env python3
"""
core/executor.py — Scope-Enforced Command & Recon Tool Executor for Mimir_AI.
Validates target hosts/URLs/IPs against the active bug bounty program's
scope.json before running any command, enforces timeouts, and logs execution
history strictly inside that program's program.sqlite.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.memory import MemoryManager, ProgramMemory, _extract_host


URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
DOMAIN_RE = re.compile(
    r"\b(?=[a-z0-9-]{1,63}(?:\.[a-z0-9-]{1,63})+)(?:[a-z0-9-]+\.)+[a-z]{2,24}\b",
    re.IGNORECASE,
)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# Common local/loopback addresses ignored during external target extraction
IGNORED_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_command_targets(command: str) -> list[str]:
    """Pull candidate URLs, hostnames, and IPv4 targets from a command string."""
    found: list[str] = []

    def _add(item: str) -> None:
        cleaned = item.strip().strip("'\",;()[]")
        host = _extract_host(cleaned)
        if not host or host in IGNORED_HOSTS:
            return
        if cleaned not in found:
            found.append(cleaned)

    for m in URL_RE.findall(command):
        _add(m)

    for m in IPV4_RE.findall(command):
        _add(m)

    for m in DOMAIN_RE.findall(command):
        # Skip common filenames/extensions unless preceded by scheme/flag
        if m.lower().endswith((".py", ".sh", ".json", ".sqlite", ".db", ".txt", ".log", ".md", ".pdf")):
            continue
        _add(m)

    return found


class ToolExecutor:
    """Executes commands strictly within an active ProgramMemory scope."""

    def __init__(self, memory_manager: MemoryManager | None = None) -> None:
        self.mm = memory_manager or MemoryManager()

    def validate_command_scope(self, pm: ProgramMemory, command: str) -> tuple[bool, list[str], str]:
        targets = extract_command_targets(command)
        if not targets:
            # Local-only / non-target commands (e.g., reading local artifacts, parsing files)
            return True, [], "no_external_targets_detected"

        for tgt in targets:
            ok, reason = pm.is_in_scope(tgt)
            if not ok:
                return False, targets, f"blocked_target:{tgt} ({reason})"

        return True, targets, "all_targets_in_scope"

    def run(
        self,
        command: str,
        program_slug: str | None = None,
        timeout_sec: int = 120,
        save_artifact: bool = False,
    ) -> dict[str, Any]:
        pm = self.mm.require_active_memory(program_slug)
        cmd_str = command.strip()
        if not cmd_str:
            raise ValueError("Command cannot be empty.")

        allowed, targets, reason = self.validate_command_scope(pm, cmd_str)
        if not allowed:
            pm.log_command(
                command=cmd_str,
                allowed_by_scope=False,
                exit_code=None,
                stdout_excerpt="",
                stderr_excerpt=f"BLOCKED BY SCOPE: {reason}",
            )
            return {
                "program": pm.slug,
                "command": cmd_str,
                "allowed_by_scope": False,
                "reason": reason,
                "targets_checked": targets,
                "exit_code": None,
                "stdout": "",
                "stderr": f"BLOCKED BY SCOPE: {reason}",
                "duration_sec": 0.0,
            }

        try:
            args = shlex.split(cmd_str)
        except ValueError as exc:
            pm.log_command(cmd_str, allowed_by_scope=True, exit_code=-1, stderr_excerpt=str(exc))
            return {
                "program": pm.slug,
                "command": cmd_str,
                "allowed_by_scope": True,
                "reason": "shlex_parse_error",
                "targets_checked": targets,
                "exit_code": -1,
                "stdout": "",
                "stderr": str(exc),
                "duration_sec": 0.0,
            }

        start = time.monotonic()
        try:
            proc = subprocess.run(
                args,
                cwd=str(pm.ws_dir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                shell=False,
                check=False,
            )
            exit_code = proc.returncode
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            status_reason = reason
        except FileNotFoundError:
            exit_code = 127
            stdout = ""
            stderr = f"Binary not found: {args[0]}"
            status_reason = "binary_not_found"
        except subprocess.TimeoutExpired as exc:
            exit_code = 124
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = f"Command timed out after {timeout_sec}s"
            status_reason = "timeout"

        duration = round(time.monotonic() - start, 2)
        pm.log_command(
            command=cmd_str,
            allowed_by_scope=True,
            exit_code=exit_code,
            stdout_excerpt=stdout,
            stderr_excerpt=stderr,
        )

        artifact_file = None
        if save_artifact and (stdout or stderr):
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            art_path = pm.ws_dir / "artifacts" / f"exec_{ts}.txt"
            art_path.write_text(
                f"COMMAND: {cmd_str}\nEXIT_CODE: {exit_code}\nDURATION: {duration}s\n\n--- STDOUT ---\n{stdout}\n\n--- STDERR ---\n{stderr}\n",
                encoding="utf-8",
            )
            artifact_file = str(art_path)

        return {
            "program": pm.slug,
            "command": cmd_str,
            "allowed_by_scope": True,
            "reason": status_reason,
            "targets_checked": targets,
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "duration_sec": duration,
            "artifact_file": artifact_file,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute scope-checked commands for the active Mimir program.")
    parser.add_argument("--cmd", type=str, required=True, help="Command to validate and run")
    parser.add_argument("--program", type=str, default=None, help="Explicit program slug (defaults to active program)")
    parser.add_argument("--timeout", type=int, default=120, help="Timeout in seconds")
    parser.add_argument("--save-artifact", action="store_true", help="Save full output under workspace artifacts/")
    args = parser.parse_args()

    executor = ToolExecutor()
    result = executor.run(
        command=args.cmd,
        program_slug=args.program,
        timeout_sec=args.timeout,
        save_artifact=args.save_artifact,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
