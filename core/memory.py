#!/usr/bin/env python3
"""
core/memory.py — Multi-Program Memory, Isolation & Context Engine for Mimir_AI.
Enforces strict separation across bug bounty programs while providing:
  - Per-program SQLite state + scope enforcement (ProgramMemory)
  - Multi-workspace registry & explicit active-workspace guardrails (MemoryManager)
  - Budget-aware LLM context assembly (build_llm_context)
  - Target-scrubbed reusable playbook memory
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.cve import search_cves
from setup.sql import (
    DEFAULT_KNOWLEDGE_DB,
    DEFAULT_WORKSPACES_DIR,
    connect_sqlite,
    init_knowledge_db,
    init_program_workspace,
    slugify_program,
)

DEFAULT_ACTIVE_STATE_PATH = REPO_ROOT / "data" / "active_workspace.json"
DEFAULT_PROFILE_PATH = REPO_ROOT / "data" / "hardware_profile.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dedupe_csv(raw: str) -> str:
    seen: list[str] = []
    for part in (raw or "").split(","):
        item = part.strip().rstrip(":")
        if item and item not in seen:
            seen.append(item)
    return ", ".join(seen)


def _extract_host(target: str) -> str:
    raw = target.strip().lower()
    if not raw:
        return ""
    if "://" in raw:
        parsed = urlparse(raw)
        host = parsed.hostname or ""
    else:
        host = raw.split("/", 1)[0]
        if host.startswith("[") and "]" in host:
            host = host[1 : host.index("]")]
        elif ":" in host and host.count(":") == 1:
            host = host.split(":", 1)[0]
    return host.rstrip(".")


def _match_pattern(
    host: str,
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None,
    pattern: str,
) -> bool:
    pat = pattern.strip().lower()
    if not pat:
        return False

    if ip_obj is not None:
        try:
            if "/" in pat:
                return ip_obj in ipaddress.ip_network(pat, strict=False)
            return ip_obj == ipaddress.ip_address(pat)
        except ValueError:
            return False

    pat_host = _extract_host(pat[2:] if pat.startswith("*.") else pat)
    if pat.startswith("*."):
        return host == pat_host or host.endswith(f".{pat_host}")
    return host == pat_host


def scrub_target_references(text: str, scope_patterns: list[str] | None = None) -> str:
    """Redact explicit scope domains/IPs when saving reusable cross-program playbooks."""
    cleaned = text
    for pat in scope_patterns or []:
        bare = pat.strip().lstrip("*.")
        if bare:
            cleaned = re.sub(re.escape(bare), "<TARGET_HOST>", cleaned, flags=re.IGNORECASE)
    return cleaned


class ProgramMemory:
    """Strictly bound to a single bug bounty program workspace."""

    def __init__(
        self,
        program_name_or_slug: str,
        workspaces_dir: Path = DEFAULT_WORKSPACES_DIR,
        platform_name: str = "",
    ) -> None:
        self.slug = slugify_program(program_name_or_slug)
        self.workspaces_dir = workspaces_dir
        self.ws_dir = self.workspaces_dir / self.slug
        self.scope_path = self.ws_dir / "scope.json"
        self.db_path = self.ws_dir / "program.sqlite"

        if not self.db_path.exists() or not self.scope_path.exists():
            init_program_workspace(
                program_name_or_slug,
                platform_name=platform_name,
                workspaces_dir=self.workspaces_dir,
            )

        self._ensure_extended_tables()
        self.scope = self.reload_scope()

    def _ensure_extended_tables(self) -> None:
        conn = connect_sqlite(self.db_path)
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS working_notes (
                        note_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        category TEXT NOT NULL DEFAULT 'recon',
                        title TEXT NOT NULL,
                        body TEXT NOT NULL,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
        finally:
            conn.close()

    def reload_scope(self) -> dict[str, Any]:
        data = json.loads(self.scope_path.read_text(encoding="utf-8"))
        data.setdefault("allowlist", [])
        data.setdefault("denylist", [])
        data.setdefault("custom_header", "")
        return data

    def set_scope(
        self,
        allowlist: list[str] | None = None,
        denylist: list[str] | None = None,
        custom_header: str | None = None,
    ) -> dict[str, Any]:
        current = self.reload_scope()
        if allowlist is not None:
            current["allowlist"] = [x.strip() for x in allowlist if x.strip()]
        if denylist is not None:
            current["denylist"] = [x.strip() for x in denylist if x.strip()]
        if custom_header is not None:
            current["custom_header"] = custom_header.strip()
        current["updated_at"] = _utc_now()
        self.scope_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        self.scope = current
        return current

    def is_in_scope(self, target: str) -> tuple[bool, str]:
        """Deterministically verify whether a domain, URL, or IP belongs to THIS program."""
        scope = self.reload_scope()
        allowlist = scope.get("allowlist", [])
        denylist = scope.get("denylist", [])

        host = _extract_host(target)
        if not host:
            return False, "empty_or_invalid_target"

        ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
        try:
            ip_obj = ipaddress.ip_address(host)
        except ValueError:
            ip_obj = None

        for bad in denylist:
            if _match_pattern(host, ip_obj, bad):
                return False, f"matched_denylist:{bad}"

        if not allowlist:
            return False, "no_allowlist_configured"

        for good in allowlist:
            if _match_pattern(host, ip_obj, good):
                return True, f"matched_allowlist:{good}"

        return False, "not_in_allowlist"

    def add_asset(self, asset_type: str, value: str, notes: str = "") -> dict[str, Any]:
        clean_val = value.strip()
        in_scope, reason = self.is_in_scope(clean_val)
        conn = connect_sqlite(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO assets (asset_type, value, in_scope, notes, discovered_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(value) DO UPDATE SET
                        asset_type = excluded.asset_type,
                        in_scope = excluded.in_scope,
                        notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE assets.notes END;
                    """,
                    (asset_type.strip(), clean_val, 1 if in_scope else 0, notes.strip(), _utc_now()),
                )
        finally:
            conn.close()
        return {"program": self.slug, "asset": clean_val, "in_scope": in_scope, "reason": reason}

    def add_endpoint(
        self,
        url: str,
        method: str = "GET",
        status_code: int | None = None,
        tech_stack: str = "",
        parameters: str = "",
        interesting: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        clean_url = url.strip()
        in_scope, reason = self.is_in_scope(clean_url)
        conn = connect_sqlite(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO endpoints (
                        url, method, status_code, tech_stack, parameters,
                        interesting, notes, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(url) DO UPDATE SET
                        method = excluded.method,
                        status_code = COALESCE(excluded.status_code, endpoints.status_code),
                        tech_stack = CASE WHEN excluded.tech_stack != '' THEN excluded.tech_stack ELSE endpoints.tech_stack END,
                        parameters = CASE WHEN excluded.parameters != '' THEN excluded.parameters ELSE endpoints.parameters END,
                        interesting = MAX(endpoints.interesting, excluded.interesting),
                        notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE endpoints.notes END,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        clean_url,
                        method.strip().upper() or "GET",
                        status_code,
                        tech_stack.strip(),
                        parameters.strip(),
                        1 if interesting else 0,
                        notes.strip(),
                        _utc_now(),
                    ),
                )
        finally:
            conn.close()
        return {"program": self.slug, "url": clean_url, "in_scope": in_scope, "reason": reason}

    def add_finding(
        self,
        title: str,
        severity: str = "medium",
        target_url: str = "",
        cve_ref: str = "",
        cwe_ref: str = "",
        evidence: str = "",
        poc_notes: str = "",
    ) -> int:
        conn = connect_sqlite(self.db_path)
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO findings (
                        title, severity, cve_ref, cwe_ref, target_url,
                        evidence, poc_notes, verified, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?);
                    """,
                    (
                        title.strip(),
                        severity.strip().lower(),
                        target_url.strip(),
                        cve_ref.strip().upper(),
                        cwe_ref.strip().upper(),
                        evidence.strip(),
                        poc_notes.strip(),
                        _utc_now(),
                    ),
                )
                return int(cur.lastrowid or 0)
        finally:
            conn.close()

    def add_note(self, title: str, body: str, category: str = "recon", pinned: bool = False) -> int:
        conn = connect_sqlite(self.db_path)
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO working_notes (category, title, body, pinned, updated_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (category.strip(), title.strip(), body.strip(), 1 if pinned else 0, _utc_now()),
                )
                return int(cur.lastrowid or 0)
        finally:
            conn.close()

    def log_command(
        self,
        command: str,
        allowed_by_scope: bool,
        exit_code: int | None = None,
        stdout_excerpt: str = "",
        stderr_excerpt: str = "",
    ) -> None:
        conn = connect_sqlite(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO command_logs (
                        command, allowed_by_scope, exit_code,
                        stdout_excerpt, stderr_excerpt, executed_at
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        command,
                        1 if allowed_by_scope else 0,
                        exit_code,
                        stdout_excerpt[:4000],
                        stderr_excerpt[:2000],
                        _utc_now(),
                    ),
                )
        finally:
            conn.close()

    def append_chat(self, role: str, content: str, model_used: str = "") -> None:
        conn = connect_sqlite(self.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO chat_history (role, model_used, content, created_at)
                    VALUES (?, ?, ?, ?);
                    """,
                    (role.strip(), model_used.strip(), content, _utc_now()),
                )
        finally:
            conn.close()

    def recent_chat(self, limit: int = 8) -> list[dict[str, Any]]:
        conn = connect_sqlite(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT role, model_used, content, created_at
                FROM chat_history
                ORDER BY msg_id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]
        finally:
            conn.close()

    def summary(self) -> dict[str, Any]:
        conn = connect_sqlite(self.db_path)
        try:
            assets_in = conn.execute("SELECT COUNT(*) FROM assets WHERE in_scope = 1").fetchone()[0]
            assets_out = conn.execute("SELECT COUNT(*) FROM assets WHERE in_scope = 0").fetchone()[0]
            endpoints_cnt = conn.execute("SELECT COUNT(*) FROM endpoints").fetchone()[0]
            interesting_ep = conn.execute("SELECT COUNT(*) FROM endpoints WHERE interesting = 1").fetchone()[0]
            findings_cnt = conn.execute("SELECT COUNT(*) FROM findings").fetchone()[0]
            cmds_cnt = conn.execute("SELECT COUNT(*) FROM command_logs").fetchone()[0]
            return {
                "program": self.slug,
                "db_path": str(self.db_path),
                "allowlist_count": len(self.scope.get("allowlist", [])),
                "denylist_count": len(self.scope.get("denylist", [])),
                "in_scope_assets": assets_in,
                "out_of_scope_assets": assets_out,
                "endpoints": endpoints_cnt,
                "interesting_endpoints": interesting_ep,
                "findings": findings_cnt,
                "commands_logged": cmds_cnt,
            }
        finally:
            conn.close()


class MemoryManager:
    """Coordinates multiple isolated program workspaces without cross-target bleed."""

    def __init__(
        self,
        workspaces_dir: Path = DEFAULT_WORKSPACES_DIR,
        knowledge_db: Path = DEFAULT_KNOWLEDGE_DB,
        active_state_path: Path = DEFAULT_ACTIVE_STATE_PATH,
    ) -> None:
        self.workspaces_dir = workspaces_dir
        self.knowledge_db = knowledge_db
        self.active_state_path = active_state_path
        init_knowledge_db(self.knowledge_db)
        self._ensure_playbook_table()

    def _ensure_playbook_table(self) -> None:
        conn = connect_sqlite(self.knowledge_db)
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS playbooks (
                        playbook_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL UNIQUE,
                        tags TEXT NOT NULL DEFAULT '',
                        rule_text TEXT NOT NULL,
                        source_program_hash TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );
                    """
                )
        finally:
            conn.close()

    def list_programs(self) -> list[str]:
        if not self.workspaces_dir.exists():
            return []
        return sorted(
            p.name
            for p in self.workspaces_dir.iterdir()
            if p.is_dir() and (p / "program.sqlite").exists()
        )

    def create_or_open(
        self,
        program_name_or_slug: str,
        platform_name: str = "",
        set_active: bool = True,
    ) -> ProgramMemory:
        mem = ProgramMemory(
            program_name_or_slug,
            workspaces_dir=self.workspaces_dir,
            platform_name=platform_name,
        )
        if set_active:
            self.set_active_program(mem.slug)
        return mem

    def set_active_program(self, program_name_or_slug: str) -> str:
        slug = slugify_program(program_name_or_slug)
        ws_dir = self.workspaces_dir / slug
        if not (ws_dir / "program.sqlite").exists():
            raise FileNotFoundError(f"Workspace '{slug}' does not exist yet.")
        self.active_state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"active_program": slug, "updated_at": _utc_now()}
        self.active_state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return slug

    def get_active_program(self) -> str | None:
        if not self.active_state_path.exists():
            return None
        try:
            data = json.loads(self.active_state_path.read_text(encoding="utf-8"))
            slug = data.get("active_program")
            if isinstance(slug, str) and slug.strip():
                return slug.strip()
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def require_active_memory(self, explicit_slug: str | None = None) -> ProgramMemory:
        """
        Resolve active program memory explicitly. Never silently guesses or blends
        across two programs.
        """
        target_slug = slugify_program(explicit_slug) if explicit_slug else self.get_active_program()
        if not target_slug:
            raise RuntimeError("No active bug bounty program selected. Switch or create a workspace first.")
        return ProgramMemory(target_slug, workspaces_dir=self.workspaces_dir)

    def save_playbook(
        self,
        title: str,
        rule_text: str,
        tags: str = "",
        source_memory: ProgramMemory | None = None,
    ) -> None:
        scope_pats = source_memory.scope.get("allowlist", []) if source_memory else []
        scrubbed = scrub_target_references(rule_text.strip(), scope_pats)
        prog_hash = ""
        if source_memory:
            import hashlib

            prog_hash = hashlib.sha256(source_memory.slug.encode("utf-8")).hexdigest()[:12]

        conn = connect_sqlite(self.knowledge_db)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO playbooks (title, tags, rule_text, source_program_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(title) DO UPDATE SET
                        tags = excluded.tags,
                        rule_text = excluded.rule_text,
                        source_program_hash = excluded.source_program_hash,
                        created_at = excluded.created_at;
                    """,
                    (title.strip(), tags.strip(), scrubbed, prog_hash, _utc_now()),
                )
        finally:
            conn.close()

    def search_playbooks(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        like_q = f"%{query.strip()}%"
        conn = connect_sqlite(self.knowledge_db)
        try:
            rows = conn.execute(
                """
                SELECT title, tags, rule_text
                FROM playbooks
                WHERE title LIKE ? OR tags LIKE ? OR rule_text LIKE ?
                ORDER BY playbook_id DESC
                LIMIT ?;
                """,
                (like_q, like_q, like_q, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def build_llm_context(
        self,
        prompt: str,
        explicit_slug: str | None = None,
        max_chars: int = 6500,
        cve_limit: int = 4,
    ) -> str:
        """
        Build a bounded, strictly isolated prompt context block for the active program
        plus relevant CVEs/playbooks without exceeding laptop context limits.
        """
        pm = self.require_active_memory(explicit_slug)
        summary = pm.summary()
        scope = pm.reload_scope()

        conn = connect_sqlite(pm.db_path)
        try:
            interesting_eps = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT url, method, status_code, tech_stack, notes
                    FROM endpoints
                    WHERE interesting = 1
                    ORDER BY endpoint_id DESC
                    LIMIT 8;
                    """
                ).fetchall()
            ]
            findings = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT title, severity, cve_ref, cwe_ref, target_url, verified
                    FROM findings
                    ORDER BY finding_id DESC
                    LIMIT 6;
                    """
                ).fetchall()
            ]
            pinned_notes = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT category, title, body
                    FROM working_notes
                    WHERE pinned = 1
                    ORDER BY note_id DESC
                    LIMIT 5;
                    """
                ).fetchall()
            ]
        finally:
            conn.close()

        cves = search_cves(prompt, limit=cve_limit, db_path=self.knowledge_db)
        playbooks = self.search_playbooks(prompt, limit=3)

        sections: list[str] = [
            f"[ACTIVE PROGRAM ONLY: {pm.slug}]",
            f"Allowlist ({len(scope.get('allowlist', []))}): {', '.join(scope.get('allowlist', [])[:8]) or 'NONE'}",
            f"Denylist ({len(scope.get('denylist', []))}): {', '.join(scope.get('denylist', [])[:8]) or 'NONE'}",
            f"Stats: in_scope_assets={summary['in_scope_assets']}, endpoints={summary['endpoints']} "
            f"(interesting={summary['interesting_endpoints']}), findings={summary['findings']}",
        ]

        if pinned_notes:
            sections.append("Pinned Notes:\n" + "\n".join(f"- [{n['category']}] {n['title']}: {n['body'][:180]}" for n in pinned_notes))

        if interesting_eps:
            sections.append(
                "Interesting Endpoints:\n"
                + "\n".join(
                    f"- {ep['method']} {ep['url']} (status={ep['status_code']}, tech={ep['tech_stack']})"
                    for ep in interesting_eps
                )
            )

        if findings:
            sections.append(
                "Current Findings:\n"
                + "\n".join(
                    f"- [{f['severity'].upper()}] {f['title']} ({f['cwe_ref'] or f['cve_ref']}) -> {f['target_url']}"
                    for f in findings
                )
            )

        if cves:
            cve_lines = []
            for item in cves:
                cwes_clean = _dedupe_csv(item.get("cwe_ids", ""))
                desc_short = " ".join((item.get("description") or "").split())[:190]
                cve_lines.append(
                    f"- {item['cve_id']} (CVSS={item.get('cvss_score')}, {cwes_clean}): {desc_short}"
                )
            sections.append("Matching CVEs:\n" + "\n".join(cve_lines))

        if playbooks:
            sections.append(
                "Reusable Playbooks:\n"
                + "\n".join(f"- {pb['title']}: {pb['rule_text'][:180]}" for pb in playbooks)
            )

        joined = "\n\n".join(sections)
        if len(joined) > max_chars:
            joined = joined[: max_chars - 24] + "\n\n[...context truncated...]"
        return joined


def list_programs(workspaces_dir: Path = DEFAULT_WORKSPACES_DIR) -> list[str]:
    return MemoryManager(workspaces_dir=workspaces_dir).list_programs()


def query_global_cves(
    query: str,
    limit: int = 10,
    min_cvss: float | None = None,
    knowledge_db: Path = DEFAULT_KNOWLEDGE_DB,
) -> list[dict[str, Any]]:
    init_knowledge_db(knowledge_db)
    return search_cves(query=query, limit=limit, min_cvss=min_cvss, db_path=knowledge_db)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage isolated bug bounty program memory in Mimir_AI.")
    parser.add_argument("--create", type=str, help="Create or open a program workspace and set it active")
    parser.add_argument("--use", type=str, help="Switch active program workspace")
    parser.add_argument("--allow", nargs="*", help="Set allowlist domains/CIDRs for active program")
    parser.add_argument("--deny", nargs="*", help="Set denylist domains/CIDRs for active program")
    parser.add_argument("--check-target", type=str, help="Test if a URL/domain/IP is in scope for active program")
    parser.add_argument("--summary", action="store_true", help="Print summary of active program")
    parser.add_argument("--list", action="store_true", help="List all program workspaces")
    args = parser.parse_args()

    mgr = MemoryManager()

    if args.list:
        print("[+] Workspaces:", mgr.list_programs(), "| Active:", mgr.get_active_program())
        return

    if args.create:
        pm = mgr.create_or_open(args.create, set_active=True)
        print(f"[+] Active workspace set to '{pm.slug}' -> {pm.ws_dir}")

    if args.use:
        slug = mgr.set_active_program(args.use)
        print(f"[+] Switched active workspace to '{slug}'")

    if args.allow is not None or args.deny is not None:
        pm = mgr.require_active_memory()
        pm.set_scope(allowlist=args.allow, denylist=args.deny)
        print(f"[+] Updated scope for '{pm.slug}': {json.dumps(pm.scope)}")

    if args.check_target:
        pm = mgr.require_active_memory()
        ok, reason = pm.is_in_scope(args.check_target)
        print(f"[+] Program '{pm.slug}' scope check for '{args.check_target}': in_scope={ok} ({reason})")

    if args.summary:
        pm = mgr.require_active_memory()
        print(json.dumps(pm.summary(), indent=2))

    if not any([args.create, args.use, args.allow is not None, args.deny is not None, args.check_target, args.summary, args.list]):
        # Default verification run
        a = mgr.create_or_open("demo_alpha", set_active=False)
        b = mgr.create_or_open("demo_beta", set_active=True)
        a.set_scope(allowlist=["*.alpha.example.com"], denylist=["admin.alpha.example.com"])
        b.set_scope(allowlist=["*.beta.example.com"])
        print("[+] Alpha -> app.alpha.example.com:", a.is_in_scope("https://app.alpha.example.com/login"))
        print("[+] Alpha -> admin.alpha.example.com:", a.is_in_scope("https://admin.alpha.example.com"))
        print("[+] Beta  -> app.alpha.example.com:", b.is_in_scope("https://app.alpha.example.com"))
        print("[+] Active workspace:", mgr.get_active_program(), "| All:", mgr.list_programs())


if __name__ == "__main__":
    main()
