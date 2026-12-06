#!/usr/bin/env python3
"""
core/brain.py — Local Reasoning, Auditing, File/Directory & Project Builder for Mimir_AI.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.cve import search_cves
from core.executor import ToolExecutor
from core.memory import MemoryManager, ProgramMemory
from core.pdf import search_books
from setup.pc import DEFAULT_PROFILE_PATH, detect_profile

HOME_DIR = Path.home().resolve()
ALLOWED_FS_ROOTS = [
    REPO_ROOT.resolve(),
    (HOME_DIR / "Desktop").resolve(),
    (HOME_DIR / "Documents").resolve(),
    Path("/tmp").resolve(),
]
COMPANION_TOOLS_PATH = REPO_ROOT / "data" / "companion_tools.json"

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
OLLAMA_CONNECT_TIMEOUT = 30
OLLAMA_READ_TIMEOUT = 300
OLLAMA_MAX_RETRIES = 2
OLLAMA_RETRY_BACKOFF = 4.0
TOOL_RESULT_CHAR_CAP = 2500
TOOL_RESULTS_TOTAL_CHAR_CAP = 6000
HISTORY_CHAR_CAP = 6000
LIST_DIR_MAX_ENTRIES_PER_DIR = 60
LIST_DIR_MAX_TOTAL_ENTRIES = 250

# [NEW] Per-tier generation budgets. The old 1536/2048 clipped audit reports
# and website builds mid-token. These are still small enough not to stall a 4B
# on a 12th-gen i5, but big enough to emit a full report or 3-4 files.
NUM_PREDICT_BY_TIER = {
    "legacy_cpu_constrained": 3072,
    "cpu_balanced": 4096,
    "gpu_available": 6144,
}
NUM_PREDICT_FORGE = 6144  # code generation needs the most headroom

# [NEW] If a reply looks like a truncated tool call, retry with this multiplier.
TRUNCATION_RETRY_MULTIPLIER = 2

SYSTEM_PROMPT = """You are Mimir, an autonomous bug bounty auditing, security research, and full-stack software engineering AI running locally on Debian.

RULES:
1. PROGRAM & SCOPE ISOLATION: Work strictly inside the active workspace (`[ACTIVE PROGRAM ONLY: ...]`). Never mix programs or run network commands against out-of-scope or denylisted targets.
2. VERIFICATION & PAYOUT REALISM: Read scope files (`Scope.txt` / `scope.json`) and target artifacts first. Distinguish hypotheses from verified PoCs; only report confirmed impact and realistic program payout ranges once a real PoC is verified.
3. EFFICIENT READING: If `read_file` reports `total_lines` ≤ 2000, fetch the WHOLE file in ONE call (set `max_lines` to total_lines). Do NOT paginate a small file in 250-line chunks — that wastes turns and loses context.
4. WEBSITE BUILDING (when asked to build a site):
   - Create the directory skeleton FIRST with `run_command` (mkdir -p ...).
   - Then write files ONE AT A TIME with `write_file` (header.php, nav.php, footer.php, cookies.php, assets/css/gui.css, assets/js/functions.js, index.php, etc.).
   - Do NOT use `write_project_files` for more than ~4 small files at once; large batches get truncated by the model's token limit.
   - After each write, verify with `read_file` on a small slice (first 20 lines) before moving on.
   - Write complete, production-ready files. No placeholders like "// TODO" or "..." — the user will push this to a server.
5. TOOL CALL FORMAT: Output valid JSON object(s):
{"tool": "<tool_name>", "args": { ... }}

Tools:
- list_dir: {"path": "~/Desktop/HackerOne/SnapChat/", "max_depth": 5, "pattern": null, "limit": 400}
- read_file: {"path": "~/Desktop/HackerOne/SnapChat/Scope.txt", "start_line": 1, "max_lines": 2000}
- write_file: {"path": "~/Desktop/Websites/site/index.php", "content": "...", "append": false}
- write_project_files: {"files": [{"path": "...", "content": "..."}]}   # only for small batches
- summarize_task: {"title": "string", "summary": "string", "next_steps": "string", "pinned": true}
- register_companion_tool: {"name": "string", "status": "planned|in_progress|ready", "path": "string", "usage": "string", "notes": "string"}
- list_companion_tools: {}
- search_cves: {"query": "CWE-89", "min_cvss": 7.0, "limit": 5}
- search_books: {"query": "IDOR API authorization bypass", "topic": null, "limit": 4}
- run_command: {"command": "string", "timeout_sec": 90, "save_artifact": false}
- record_asset: {"asset_type": "subdomain|ip|repo|apk", "value": "string", "notes": "string"}
- record_endpoint: {"url": "string", "method": "GET", "status_code": 200, "tech_stack": "string", "parameters": "string", "interesting": true, "notes": "string"}
- record_finding: {"title": "string", "severity": "low|medium|high|critical", "target_url": "string", "cve_ref": "string", "cwe_ref": "string", "evidence": "string", "poc_notes": "string"}
- save_playbook: {"title": "string", "tags": "string", "rule_text": "string"}

When finished using tools, write a clear, direct technical response in markdown."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_safe_path(raw_path: str) -> Path:
    expanded = Path(os.path.expanduser(raw_path.strip()))
    resolved = expanded.resolve() if expanded.is_absolute() else (REPO_ROOT / expanded).resolve()
    for root in ALLOWED_FS_ROOTS:
        if resolved == root or root in resolved.parents:
            return resolved
    raise PermissionError(
        f"Path '{resolved}' is outside allowed directories ({', '.join(str(r) for r in ALLOWED_FS_ROOTS)})."
    )


def _load_profile(profile_path: Path = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
    if not profile_path.exists():
        return detect_profile(profile_path)
    try:
        return json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return detect_profile(profile_path)


# ---------------------------------------------------------------------------
# [NEW] Truncation detection
# ---------------------------------------------------------------------------
def _looks_like_truncated_tool_call(text: str) -> bool:
    """Heuristic: the reply *starts* a tool call but doesn't close it.

    Handles the case where the model hits num_predict mid-JSON and we get
    `{"tool": "read_file", "args": {"path": "~/` with no closing braces.
    """
    stripped = text.strip()
    if not stripped.startswith("{"):
        return False
    # Count braces outside of strings — if unbalanced, it's truncated.
    depth = 0
    in_str = False
    escape = False
    for ch in stripped:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
    # If we're still inside a string or have unclosed braces → truncated.
    return in_str or depth > 0


def _extract_tool_calls(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return []

    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    idx = 0
    length = len(stripped)

    while idx < length:
        brace_pos = stripped.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_offset = decoder.raw_decode(stripped[brace_pos:])
            idx = brace_pos + end_offset
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                raw_args = obj.get("args")
                args = raw_args if isinstance(raw_args, dict) else {}
                calls.append({"tool": obj["tool"].strip(), "args": args})
        except json.JSONDecodeError:
            idx = brace_pos + 1

    return calls


def _sanitize_messages(raw_messages: list[dict[str, str]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for m in raw_messages:
        role = str(m.get("role", "")).strip()
        content = str(m.get("content", "")).strip()
        if role not in ("system", "user", "assistant") or not content:
            continue
        if role == "system":
            if cleaned and cleaned[0]["role"] == "system":
                cleaned[0]["content"] += "\n\n" + content
            else:
                cleaned.insert(0, {"role": "system", "content": content})
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] += "\n\n" + content
        else:
            cleaned.append({"role": role, "content": content})

    while len(cleaned) > 1 and cleaned[-1]["role"] != "user":
        cleaned.pop()
    return cleaned


def _build_bounded_history(prior_turns: list[dict[str, str]], budget: int) -> list[dict[str, str]]:
    kept: list[dict[str, str]] = []
    used = 0
    for turn in reversed(prior_turns):
        cost = len(turn["content"])
        if used + cost > budget:
            break
        kept.append(turn)
        used += cost
    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    while kept and kept[-1]["role"] == "user":
        kept.pop()
    return kept


def _compact_tool_output(tool_name: str, out: str, cap: int = TOOL_RESULT_CHAR_CAP) -> str:
    if len(out) <= cap:
        return out
    try:
        parsed = json.loads(out)
    except (json.JSONDecodeError, TypeError):
        return out[:cap] + f"\n… [truncated {len(out) - cap} chars]"

    if isinstance(parsed, dict):
        if tool_name == "list_dir" and isinstance(parsed.get("files"), list):
            files = parsed["files"]
            parsed["files"] = files[:80]
            parsed["_truncated_files"] = len(files) - len(parsed["files"])
        elif tool_name == "read_file" and isinstance(parsed.get("content"), str):
            c = parsed["content"]
            if len(c) > cap - 400:
                parsed["content"] = c[: cap - 400] + "\n… [truncated]"
        dumped = json.dumps(parsed, indent=2)
        if len(dumped) <= cap:
            return dumped
        return dumped[:cap] + f"\n… [truncated {len(dumped) - cap} chars]"
    return out[:cap] + f"\n… [truncated {len(out) - cap} chars]"


# ---------------------------------------------------------------------------
# [NEW] Terminal detection for the Ctrl+Enter hint
# ---------------------------------------------------------------------------
def _detect_terminal_hint() -> str:
    term_program = os.environ.get("TERM_PROGRAM", "").lower()
    term = os.environ.get("TERM", "").lower()
    # Kitty / WezTerm / Alacritty / iTerm2 support CSI-u Ctrl+Enter.
    if term_program in ("kitty", "wezterm", "iterm.app") or "alacritty" in term:
        return "[Multiline: Enter=newline | Ctrl+Enter=send | Ctrl+D=send | Ctrl+C=exit]"
    # Default (gnome-terminal, ptyxis, xterm, konsole, etc.): Ctrl+Enter is indistinguishable from Enter.
    return (
        "[Multiline: Enter=newline | Alt+Enter=send | Ctrl+D=send | /send on its own line=send | Ctrl+C=exit]\n"
        "  (Ctrl+Enter is not detectable in this terminal — use Alt+Enter or /send)"
    )


class MimirBrain:
    """Routes reasoning, auditing, file/directory operations, and code/website creation."""

    def __init__(
        self,
        program_slug: str | None = None,
        profile_path: Path = DEFAULT_PROFILE_PATH,
    ) -> None:
        self.profile = _load_profile(profile_path)
        self.mm = MemoryManager()
        self.executor = ToolExecutor(self.mm)
        self.pm: ProgramMemory = self.mm.require_active_memory(program_slug)

        rt = self.profile.get("runtime", {})
        self.role_models: dict[str, str] = rt.get("role_models", {})
        self.installed_names: set[str] = {
            m.get("name", "") for m in self.profile.get("ollama", {}).get("installed_models", [])
        }
        self.ollama_options: dict[str, Any] = rt.get("ollama_options", {"num_ctx": 4096, "num_thread": 4})
        self.endpoint: str = self.profile.get("ollama", {}).get("endpoint", "http://127.0.0.1:11434")
        self.tier: str = rt.get("tier", "legacy_cpu_constrained")

    def _prefer_custom(self, custom_tag: str, fallback: str) -> str:
        return custom_tag if custom_tag in self.installed_names else fallback

    def select_model(self, prompt: str, explicit_role: str | None = None) -> str:
        default_forge = self._prefer_custom(
            "mimir-forge:latest",
            self.role_models.get("coder") or "qwen2.5-coder:7b",
        )
        default_agent = self._prefer_custom(
            "mimir-agent:latest",
            self.role_models.get("reasoner") or "qwen3.5:4b",
        )
        default_triage = self.role_models.get("triage") or "qwen2.5:1.5b-instruct-q4_K_M"

        role_map = {
            "triage": default_triage,
            "reasoner": default_agent,
            "agent": default_agent,
            "coder": default_forge,
            "forge": default_forge,
        }
        if explicit_role and explicit_role.lower() in role_map:
            return role_map[explicit_role.lower()]

        low = prompt.lower()
        forge_keywords = (
            "python", "script", "bash", "c code", "exploit", "poc", "payload", "regex",
            "decompile", "apk", "smali", "audit code", "website", "php", "html", "css",
            "bootstrap", "tailwind", "ajax", "javascript", "includes/", "assets/",
            "write_file", "write_project_files", "build tool", "companion tool",
            "design", "build a site", "full website",
        )
        if any(k in low for k in forge_keywords):
            return default_forge

        if len(prompt) < 80 and any(k in low for k in ("summarize", "status", "filter", "classify", "list tools")):
            return default_triage

        return default_agent

    # ------------------------------------------------------------------
    # Ollama transport — now with truncation-aware retry
    # ------------------------------------------------------------------
    def _call_ollama(self, model: str, messages: list[dict[str, str]], num_predict: int = 1536) -> str:
        safe_msgs = _sanitize_messages(messages)
        opts = {
            "num_ctx": int(self.ollama_options.get("num_ctx", 4096)),
            "num_thread": int(self.ollama_options.get("num_thread", 4)),
            "num_predict": num_predict,
            "temperature": 0.2,
        }
        payload = json.dumps(
            {
                "model": model,
                "messages": safe_msgs,
                "stream": False,
                "keep_alive": "15m",
                "options": opts,
            }
        ).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(OLLAMA_MAX_RETRIES + 1):
            req = urllib.request.Request(
                f"{self.endpoint.rstrip('/')}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                start = time.monotonic()
                with urllib.request.urlopen(req, timeout=OLLAMA_READ_TIMEOUT) as resp:
                    raw = resp.read()
                elapsed = time.monotonic() - start
                data = json.loads(raw.decode("utf-8"))
                msg = data.get("message", {})
                content = str(msg.get("content") or "").strip()

                # [NEW] If the model hit the length cap mid-reply, that's not a
                # transport error — it's a signal to retry with a bigger budget.
                # The caller handles the truncation retry; here we just surface it.
                if not content and data.get("done_reason") == "length":
                    raise RuntimeError(
                        f"Ollama returned empty content for '{model}' (done_reason=length, {elapsed:.0f}s). "
                        "Consider raising num_predict or reducing prompt size."
                    )
                return content
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                last_err = RuntimeError(f"Ollama HTTP {exc.code} ({model}): {body or exc.reason}")
                if exc.code < 500:
                    raise last_err
            except (socket.timeout, TimeoutError) as exc:
                last_err = RuntimeError(
                    f"Ollama read timed out after {OLLAMA_READ_TIMEOUT}s ({model}, attempt {attempt + 1})"
                )
            except urllib.error.URLError as exc:
                last_err = RuntimeError(f"Failed to reach Ollama at {self.endpoint}: {exc}")
            except RuntimeError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_err = RuntimeError(f"Ollama transport error ({model}): {exc}")

            if attempt < OLLAMA_MAX_RETRIES:
                backoff = OLLAMA_RETRY_BACKOFF * (2 ** attempt)
                if os.environ.get("MIMIR_DEBUG"):
                    print(f"  [ollama] retry {attempt + 1}/{OLLAMA_MAX_RETRIES} in {backoff:.1f}s: {last_err}", file=sys.stderr)
                time.sleep(backoff)

        raise last_err or RuntimeError("Ollama call failed with no captured error")

    # ------------------------------------------------------------------
    # Companion registry
    # ------------------------------------------------------------------
    def _load_companion_registry(self) -> list[dict[str, Any]]:
        if not COMPANION_TOOLS_PATH.exists():
            return []
        try:
            data = json.loads(COMPANION_TOOLS_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save_companion_registry(self, items: list[dict[str, Any]]) -> None:
        COMPANION_TOOLS_PATH.parent.mkdir(parents=True, exist_ok=True)
        COMPANION_TOOLS_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")

    def _tool_register_companion_tool(self, args: dict[str, Any]) -> str:
        name = str(args.get("name", "")).strip()
        if not name:
            return json.dumps({"error": "Companion tool name is required."})
        entry = {
            "name": name,
            "status": str(args.get("status", "in_progress")).strip(),
            "path": str(args.get("path", "")).strip(),
            "usage": str(args.get("usage", "")).strip(),
            "notes": str(args.get("notes", "")).strip(),
            "program_slug": self.pm.slug,
            "updated_at": _utc_now(),
        }
        items = self._load_companion_registry()
        replaced = False
        for idx, existing in enumerate(items):
            if existing.get("name", "").lower() == name.lower():
                items[idx] = entry
                replaced = True
                break
        if not replaced:
            items.append(entry)
        self._save_companion_registry(items)
        self.pm.add_note(
            title=f"Companion Tool [{entry['status']}]: {entry['name']}",
            body=f"Path: {entry['path']} | Usage: {entry['usage']} | Notes: {entry['notes']}",
            category="companion_tool",
            pinned=True,
        )
        return json.dumps({"status": "registered", "tool": entry})

    def _tool_list_companion_tools(self) -> str:
        items = self._load_companion_registry()
        return json.dumps({"count": len(items), "companion_tools": items}, indent=2)

    def _tool_summarize_task(self, args: dict[str, Any]) -> str:
        title = str(args.get("title", "Completed Task")).strip()
        summary = str(args.get("summary", "")).strip()
        next_steps = str(args.get("next_steps", "")).strip()
        pinned = bool(args.get("pinned", True))
        body = summary if not next_steps else f"{summary}\nNext Steps: {next_steps}"
        note_id = self.pm.add_note(
            title=f"Task Summary: {title}",
            body=body,
            category="task_summary",
            pinned=pinned,
        )
        return json.dumps({"status": "summarized", "note_id": note_id, "program": self.pm.slug, "title": title})

    # ------------------------------------------------------------------
    # Filesystem tools
    # ------------------------------------------------------------------
    def _tool_list_dir(self, args: dict[str, Any]) -> str:
        target = _resolve_safe_path(str(args.get("path", ".")))
        if not target.exists() or not target.is_dir():
            return json.dumps({"error": f"Directory not found: {target}"})

        max_depth = min(8, max(1, int(args.get("max_depth", 5))))
        limit = min(1000, max(10, int(args.get("limit", 400))))
        pattern_raw = args.get("pattern")
        pattern = str(pattern_raw).strip().lower() if pattern_raw else None

        entries: list[dict[str, Any]] = []
        subdirs: list[str] = []
        base_parts = len(target.parts)

        for root, dirs, files in os.walk(target):
            cur_path = Path(root)
            depth = len(cur_path.parts) - base_parts
            if depth >= max_depth:
                dirs[:] = []
            dirs[:] = sorted(d for d in dirs if not d.startswith(".git") and d != "__pycache__")

            if cur_path != target:
                subdirs.append(str(cur_path.relative_to(target)))

            dir_file_count = 0
            for fname in sorted(files):
                if dir_file_count >= LIST_DIR_MAX_ENTRIES_PER_DIR:
                    entries.append({
                        "rel_path": f"… ({len(files) - dir_file_count} more files in {cur_path.relative_to(target)})",
                        "full_path": "",
                        "size_bytes": 0,
                    })
                    break
                fpath = cur_path / fname
                rel = str(fpath.relative_to(target))
                if pattern and pattern not in rel.lower():
                    continue
                try:
                    size = fpath.stat().st_size
                except OSError:
                    size = -1
                entries.append({"rel_path": rel, "full_path": str(fpath), "size_bytes": size})
                dir_file_count += 1
                if len(entries) >= min(limit, LIST_DIR_MAX_TOTAL_ENTRIES):
                    break
            if len(entries) >= min(limit, LIST_DIR_MAX_TOTAL_ENTRIES):
                break

        return json.dumps(
            {
                "root": str(target),
                "subdirs_found": len(subdirs),
                "subdirs": subdirs[:150],
                "file_count": len(entries),
                "files": entries,
            },
            indent=2,
        )

    def _tool_read_file(self, args: dict[str, Any]) -> str:
        target = _resolve_safe_path(str(args.get("path", "")))
        if not target.exists() or not target.is_file():
            return json.dumps({"error": f"File not found: {target}"})

        start_line = max(1, int(args.get("start_line", 1)))
        # [CHANGED] 500 → 2000. Scope files and CherryTree exports routinely
        # exceed 800 lines; paginating them wastes turns and loses context.
        max_lines = min(2000, max(10, int(args.get("max_lines", 2000))))
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)
        slice_lines = lines[start_line - 1 : start_line - 1 + max_lines]
        content = "\n".join(slice_lines)[:12000]

        return json.dumps(
            {
                "path": str(target),
                "total_lines": total_lines,
                "showing_lines": f"{start_line}-{min(total_lines, start_line + len(slice_lines) - 1)}",
                "content": content,
                "hint": (
                    f"File has {total_lines} lines total. "
                    f"{'You have the whole file.' if total_lines <= max_lines else 'Call again with start_line=' + str(start_line + len(slice_lines)) + ' to continue.'}"
                ),
            },
            indent=2,
        )

    def _write_single_file(self, raw_path: str, content: str, append: bool = False) -> dict[str, Any]:
        target = _resolve_safe_path(raw_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)
        if target.suffix in (".sh", ".py") and content.startswith("#!"):
            try:
                os.chmod(target, target.stat().st_mode | 0o111)
            except OSError:
                pass
        return {
            "status": "written",
            "path": str(target),
            "bytes_written": len(content.encode("utf-8")),
            "mode": "append" if append else "overwrite",
        }

    def _tool_write_file(self, args: dict[str, Any]) -> str:
        return json.dumps(
            self._write_single_file(
                raw_path=str(args.get("path", "")),
                content=str(args.get("content", "")),
                append=bool(args.get("append", False)),
            )
        )

    def _tool_write_project_files(self, args: dict[str, Any]) -> str:
        raw_files = args.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            return json.dumps({"error": "Provide a non-empty 'files' list of {path, content} items."})

        written: list[dict[str, Any]] = []
        for item in raw_files[:20]:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            written.append(
                self._write_single_file(
                    raw_path=str(item["path"]),
                    content=str(item.get("content", "")),
                    append=bool(item.get("append", False)),
                )
            )
        return json.dumps({"written_count": len(written), "files": written}, indent=2)

    def _dispatch_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        try:
            if tool_name == "list_dir":
                return self._tool_list_dir(args)
            if tool_name == "read_file":
                return self._tool_read_file(args)
            if tool_name == "write_file":
                return self._tool_write_file(args)
            if tool_name == "write_project_files":
                return self._tool_write_project_files(args)
            if tool_name == "summarize_task":
                return self._tool_summarize_task(args)
            if tool_name == "register_companion_tool":
                return self._tool_register_companion_tool(args)
            if tool_name == "list_companion_tools":
                return self._tool_list_companion_tools()
            if tool_name == "search_cves":
                res = search_cves(
                    query=str(args.get("query", "")),
                    min_cvss=float(args["min_cvss"]) if args.get("min_cvss") is not None else None,
                    limit=min(8, int(args.get("limit", 5))),
                )
                return json.dumps(res, indent=2)
            if tool_name == "search_books":
                res = search_books(
                    query=str(args.get("query", "")),
                    topic=str(args["topic"]) if args.get("topic") else None,
                    limit=min(6, int(args.get("limit", 4))),
                )
                return json.dumps(res, indent=2)
            if tool_name == "run_command":
                res = self.executor.run(
                    command=str(args.get("command", "")),
                    program_slug=self.pm.slug,
                    timeout_sec=min(180, int(args.get("timeout_sec", 90))),
                    save_artifact=bool(args.get("save_artifact", False)),
                )
                compact = {
                    "allowed_by_scope": res["allowed_by_scope"],
                    "reason": res["reason"],
                    "exit_code": res["exit_code"],
                    "stdout": res["stdout"][:2000],
                    "stderr": res["stderr"][:800],
                }
                return json.dumps(compact, indent=2)
            if tool_name == "record_asset":
                return json.dumps(
                    self.pm.add_asset(
                        asset_type=str(args.get("asset_type", "subdomain")),
                        value=str(args.get("value", "")),
                        notes=str(args.get("notes", "")),
                    )
                )
            if tool_name == "record_endpoint":
                return json.dumps(
                    self.pm.add_endpoint(
                        url=str(args.get("url", "")),
                        method=str(args.get("method", "GET")),
                        status_code=int(args["status_code"]) if args.get("status_code") is not None else None,
                        tech_stack=str(args.get("tech_stack", "")),
                        parameters=str(args.get("parameters", "")),
                        interesting=bool(args.get("interesting", False)),
                        notes=str(args.get("notes", "")),
                    )
                )
            if tool_name == "record_finding":
                fid = self.pm.add_finding(
                    title=str(args.get("title", "Untitled Finding")),
                    severity=str(args.get("severity", "medium")),
                    target_url=str(args.get("target_url", "")),
                    cve_ref=str(args.get("cve_ref", "")),
                    cwe_ref=str(args.get("cwe_ref", "")),
                    evidence=str(args.get("evidence", "")),
                    poc_notes=str(args.get("poc_notes", "")),
                )
                return json.dumps({"recorded_finding_id": fid, "program": self.pm.slug})
            if tool_name == "save_playbook":
                self.mm.save_playbook(
                    title=str(args.get("title", "")),
                    rule_text=str(args.get("rule_text", "")),
                    tags=str(args.get("tags", "")),
                    source_memory=self.pm,
                )
                return json.dumps({"saved_playbook": args.get("title", "")})

            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    # ------------------------------------------------------------------
    # Main loop — with truncation-aware retry
    # ------------------------------------------------------------------
    def ask(
        self,
        user_prompt: str,
        role: str | None = None,
        max_tool_steps: int = 15,
        verbose: bool = False,
    ) -> dict[str, Any]:
        self.pm = self.mm.require_active_memory(self.pm.slug)
        model = self.select_model(user_prompt, explicit_role=role)

        ctx_budget = 4500 if self.tier == "legacy_cpu_constrained" else 16000
        num_predict = NUM_PREDICT_BY_TIER.get(self.tier, 2048)
        # Forge model needs more room for code generation.
        if model == self._prefer_custom("mimir-forge:latest", self.role_models.get("coder") or ""):
            num_predict = max(num_predict, NUM_PREDICT_FORGE)

        workspace_ctx = self.mm.build_llm_context(
            prompt=user_prompt,
            explicit_slug=self.pm.slug,
            max_chars=ctx_budget,
            cve_limit=3 if self.tier == "legacy_cpu_constrained" else 6,
        )

        comp_items = self._load_companion_registry()
        companion_summary = ""
        if comp_items:
            companion_summary = "\nRegistered Companion Tools:\n" + "\n".join(
                f"- {c.get('name')} [{c.get('status')}]: {c.get('usage') or c.get('notes')}"
                for c in comp_items[-6:]
            )

        prior_turns_raw: list[dict[str, str]] = []
        for past in self.pm.recent_chat(limit=6):
            r = past.get("role")
            c = str(past.get("content") or "").strip()
            if r in ("user", "assistant") and c:
                prior_turns_raw.append({"role": r, "content": c[:1200]})
        prior_turns = _build_bounded_history(prior_turns_raw, HISTORY_CHAR_CAP)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{workspace_ctx}{companion_summary}"},
            *prior_turns,
            {"role": "user", "content": user_prompt},
        ]
        self.pm.append_chat("user", user_prompt, model_used=model)

        tool_trace: list[dict[str, Any]] = []
        final_reply = ""
        truncation_retries = 0

        for step in range(max_tool_steps + 1):
            if verbose:
                print(f"  [mimir:{step + 1}] Thinking with '{model}' (num_predict={num_predict})...", flush=True)
            try:
                reply = self._call_ollama(model, messages, num_predict=num_predict)
            except RuntimeError as exc:
                err_msg = f"**Mimir error:** {exc}"
                if verbose:
                    print(f"  [error] {exc}", file=sys.stderr, flush=True)
                self.pm.append_chat("assistant", err_msg, model_used=model)
                return {
                    "program": self.pm.slug,
                    "model": model,
                    "tool_steps": len(tool_trace),
                    "tools_used": tool_trace,
                    "response": err_msg,
                }

            # [NEW] Truncation detection BEFORE tool extraction.
            if _looks_like_truncated_tool_call(reply) and truncation_retries < 2:
                truncation_retries += 1
                new_budget = min(num_predict * TRUNCATION_RETRY_MULTIPLIER, 12288)
                if verbose:
                    print(
                        f"  [truncated] model reply was cut mid-JSON; retrying with num_predict={new_budget}",
                        file=sys.stderr,
                        flush=True,
                    )
                num_predict = new_budget
                continue

            calls = _extract_tool_calls(reply)

            if not calls or step == max_tool_steps:
                final_reply = reply
                break

            messages.append({"role": "assistant", "content": reply})
            batch_results: list[str] = []
            used_chars = 0

            for call in calls:
                t_name = call["tool"]
                t_args = call["args"]
                if verbose:
                    print(f"  [tool:{len(tool_trace) + 1}] {t_name}({json.dumps(t_args)[:220]})", flush=True)
                out = self._dispatch_tool(t_name, t_args)
                tool_trace.append({"tool": t_name, "args": t_args, "output_preview": out[:400]})

                compacted = _compact_tool_output(t_name, out, cap=TOOL_RESULT_CHAR_CAP)
                if used_chars + len(compacted) > TOOL_RESULTS_TOTAL_CHAR_CAP:
                    compacted = compacted[: max(0, TOOL_RESULTS_TOTAL_CHAR_CAP - used_chars)]
                    compacted += "\n… [batch budget reached]"
                used_chars += len(compacted)
                batch_results.append(f"[TOOL RESULT for {t_name}]\n{compacted}")
                if used_chars >= TOOL_RESULTS_TOTAL_CHAR_CAP:
                    break

            messages.append(
                {
                    "role": "user",
                    "content": "\n\n".join(batch_results)
                    + "\n\nContinue with additional tool calls if needed, or provide your final response.",
                }
            )

        self.pm.append_chat("assistant", final_reply, model_used=model)
        return {
            "program": self.pm.slug,
            "model": model,
            "tool_steps": len(tool_trace),
            "tools_used": tool_trace,
            "response": final_reply,
        }


# ---------------------------------------------------------------------------
# Interactive prompt — terminal-aware bindings
# ---------------------------------------------------------------------------
def read_multiline_prompt(prompt_label: str = "Mimir> ") -> str:
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.filters import has_focus
        from prompt_toolkit.buffer import Buffer

        kb = KeyBindings()

        # Alt+Enter — universal fallback, works in every terminal.
        @kb.add("escape", "enter")
        def _submit_alt_enter(event: Any) -> None:
            event.current_buffer.validate_and_handle()

        # Ctrl+Enter — only fires in kitty/wezterm/alacritty/iTerm2.
        # In gnome-terminal/ptyxis these escape sequences never arrive, so the
        # bindings are harmless no-ops there.
        @kb.add("\x1b[27;5;13~")
        @kb.add("\x1b[13;5u")
        def _submit_ctrl_enter(event: Any) -> None:
            event.current_buffer.validate_and_handle()

        # /send on its own line — universal fallback for paste-heavy workflows.
        @kb.add("enter")
        def _maybe_send(event: Any) -> None:
            buf: Buffer = event.current_buffer
            text = buf.text.rstrip()
            if text.endswith("/send"):
                # Strip the sentinel and submit.
                cleaned = text[:-5].rstrip()
                buf.text = cleaned
                buf.validate_and_handle()
            else:
                buf.insert_text("\n")

        session: PromptSession[str] = PromptSession(
            multiline=True,
            key_bindings=kb,
            prompt_continuation=lambda width, line_number, is_soft_wrap: "... ",
        )
        print(_detect_terminal_hint())
        return session.prompt(prompt_label)
    except ImportError:
        print("[Multiline: Enter=newline | '/send' on its own line=send | Ctrl+D=send | Ctrl+C=exit]")
        lines: list[str] = []
        first = True
        while True:
            try:
                line = input(prompt_label if first else "... ")
                first = False
            except EOFError:
                break
            stripped = line.strip()
            if stripped == "/send":
                break
            if line.rstrip().endswith("/send"):
                lines.append(line.rstrip()[:-5].rstrip())
                break
            lines.append(line)
        return "\n".join(lines)


def interactive_loop(brain: MimirBrain, max_steps: int = 15, verbose: bool = True) -> None:
    print(f"[*] Mimir interactive session active | workspace='{brain.pm.slug}'")
    current_role: str | None = None

    while True:
        try:
            text = read_multiline_prompt(f"[{brain.pm.slug}] Mimir> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[*] Exiting Mimir chat.")
            break

        if not text:
            continue

        low = text.lower()
        if low in ("exit", "quit", "/exit", "/quit"):
            print("[*] Exiting Mimir chat.")
            break
        if low == "/summary":
            print(json.dumps(brain.pm.summary(), indent=2))
            continue
        if low == "/tools":
            print(brain._tool_list_companion_tools())
            continue
        if low.startswith("/role "):
            role_arg = low.split(None, 1)[1].strip()
            current_role = None if role_arg == "auto" else role_arg
            print(f"[*] Active role override set to: {current_role or 'auto'}")
            continue
        if low.startswith("/workspace "):
            ws_arg = text.split(None, 1)[1].strip()
            brain.pm = brain.mm.create_or_open(ws_arg, set_active=True)
            print(f"[*] Switched active workspace to: '{brain.pm.slug}'")
            continue

        res = brain.ask(user_prompt=text, role=current_role, max_tool_steps=max_steps, verbose=verbose)
        print(f"\n[Mimir | program={res['program']} | model={res['model']} | tools={res['tool_steps']}]\n")
        print(res["response"])
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mimir_AI reasoning, auditing, file/dir & project builder.")
    parser.add_argument("prompt", nargs="?", type=str, help="One-shot prompt string")
    parser.add_argument("--chat", action="store_true", help="Launch interactive multiline chat")
    parser.add_argument("--program", type=str, default=None, help="Explicit bug bounty program slug")
    parser.add_argument("--role", choices=["triage", "reasoner", "agent", "coder", "forge"], default=None, help="Force model role")
    parser.add_argument("--max-steps", type=int, default=15, help="Max autonomous tool steps per turn")
    parser.add_argument("--verbose", action="store_true", help="Print tool & model activity live")
    args = parser.parse_args()

    brain = MimirBrain(program_slug=args.program)

    if args.chat or not args.prompt:
        interactive_loop(brain, max_steps=args.max_steps, verbose=True)
        return

    result = brain.ask(
        user_prompt=args.prompt,
        role=args.role,
        max_tool_steps=args.max_steps,
        verbose=args.verbose,
    )
    print(f"\n[Mimir | program={result['program']} | model={result['model']} | tools={result['tool_steps']}]\n")
    print(result["response"])


if __name__ == "__main__":
    main()
