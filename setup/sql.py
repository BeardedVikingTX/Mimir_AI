#!/usr/bin/env python3
"""
setup/sql.py — SQLite Schema & Database Initializer for Mimir_AI.
Creates:
  1. Global knowledge database (data/knowledge.sqlite) for CVEs (FTS5) and PDF books.
  2. Strictly isolated per-program databases (workspaces/<slug>/program.sqlite)
     so active bug bounty targets never share tables or mix state.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KNOWLEDGE_DB = REPO_ROOT / "data" / "knowledge.sqlite"
DEFAULT_WORKSPACES_DIR = REPO_ROOT / "workspaces"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify_program(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError("Program name must contain at least one alphanumeric character.")
    return slug


def connect_sqlite(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    return conn


def init_knowledge_db(db_path: Path = DEFAULT_KNOWLEDGE_DB) -> Path:
    conn = connect_sqlite(db_path)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cves (
                    cve_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL DEFAULT 'PUBLISHED',
                    cwe_ids TEXT NOT NULL DEFAULT '',
                    cvss_score REAL,
                    severity TEXT NOT NULL DEFAULT '',
                    vendors TEXT NOT NULL DEFAULT '',
                    products TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    date_published TEXT NOT NULL DEFAULT '',
                    source_file TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_cves_cvss ON cves(cvss_score);
                CREATE INDEX IF NOT EXISTS idx_cves_severity ON cves(severity);
                CREATE INDEX IF NOT EXISTS idx_cves_cwe ON cves(cwe_ids);

                CREATE VIRTUAL TABLE IF NOT EXISTS cves_fts USING fts5(
                    cve_id,
                    cwe_ids,
                    vendors,
                    products,
                    description,
                    content='cves',
                    content_rowid='rowid',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS cves_ai AFTER INSERT ON cves BEGIN
                    INSERT INTO cves_fts(rowid, cve_id, cwe_ids, vendors, products, description)
                    VALUES (new.rowid, new.cve_id, new.cwe_ids, new.vendors, new.products, new.description);
                END;

                CREATE TRIGGER IF NOT EXISTS cves_ad AFTER DELETE ON cves BEGIN
                    INSERT INTO cves_fts(cves_fts, rowid, cve_id, cwe_ids, vendors, products, description)
                    VALUES ('delete', old.rowid, old.cve_id, old.cwe_ids, old.vendors, old.products, old.description);
                END;

                CREATE TRIGGER IF NOT EXISTS cves_au AFTER UPDATE ON cves BEGIN
                    INSERT INTO cves_fts(cves_fts, rowid, cve_id, cwe_ids, vendors, products, description)
                    VALUES ('delete', old.rowid, old.cve_id, old.cwe_ids, old.vendors, old.products, old.description);
                    INSERT INTO cves_fts(rowid, cve_id, cwe_ids, vendors, products, description)
                    VALUES (new.rowid, new.cve_id, new.cwe_ids, new.vendors, new.products, new.description);
                END;

                CREATE TABLE IF NOT EXISTS ingested_files (
                    file_path TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    record_count INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS books (
                    book_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    file_path TEXT NOT NULL UNIQUE,
                    topic TEXT NOT NULL DEFAULT 'general',
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS book_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    book_id INTEGER NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_num INTEGER,
                    content TEXT NOT NULL,
                    embedding_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS book_chunks_fts USING fts5(
                    content,
                    content='book_chunks',
                    content_rowid='chunk_id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS book_chunks_ai AFTER INSERT ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(rowid, content)
                    VALUES (new.chunk_id, new.content);
                END;

                CREATE TRIGGER IF NOT EXISTS book_chunks_ad AFTER DELETE ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(book_chunks_fts, rowid, content)
                    VALUES ('delete', old.chunk_id, old.content);
                END;

                CREATE TRIGGER IF NOT EXISTS book_chunks_au AFTER UPDATE ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(book_chunks_fts, rowid, content)
                    VALUES ('delete', old.chunk_id, old.content);
                    INSERT INTO book_chunks_fts(rowid, content)
                    VALUES (new.chunk_id, new.content);
                END;
                """
            )
    finally:
        conn.close()
    return db_path


def init_program_workspace(
    program_name: str,
    platform_name: str = "",
    allowlist: list[str] | None = None,
    denylist: list[str] | None = None,
    custom_header: str = "",
    workspaces_dir: Path = DEFAULT_WORKSPACES_DIR,
) -> dict[str, Any]:
    slug = slugify_program(program_name)
    ws_dir = workspaces_dir / slug
    artifacts_dir = ws_dir / "artifacts"
    logs_dir = ws_dir / "logs"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    scope_path = ws_dir / "scope.json"
    if not scope_path.exists():
        scope_payload = {
            "program_name": program_name.strip(),
            "program_slug": slug,
            "platform": platform_name.strip(),
            "allowlist": allowlist or [],
            "denylist": denylist or [],
            "custom_header": custom_header.strip(),
            "created_at": _utc_now(),
        }
        scope_path.write_text(json.dumps(scope_payload, indent=2), encoding="utf-8")

    db_path = ws_dir / "program.sqlite"
    conn = connect_sqlite(db_path)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS program_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS assets (
                    asset_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    asset_type TEXT NOT NULL,
                    value TEXT NOT NULL UNIQUE,
                    in_scope INTEGER NOT NULL DEFAULT 1,
                    notes TEXT NOT NULL DEFAULT '',
                    discovered_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS endpoints (
                    endpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL UNIQUE,
                    method TEXT NOT NULL DEFAULT 'GET',
                    status_code INTEGER,
                    tech_stack TEXT NOT NULL DEFAULT '',
                    parameters TEXT NOT NULL DEFAULT '',
                    interesting INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS findings (
                    finding_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'info',
                    cve_ref TEXT NOT NULL DEFAULT '',
                    cwe_ref TEXT NOT NULL DEFAULT '',
                    target_url TEXT NOT NULL DEFAULT '',
                    evidence TEXT NOT NULL DEFAULT '',
                    poc_notes TEXT NOT NULL DEFAULT '',
                    verified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS command_logs (
                    cmd_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    command TEXT NOT NULL,
                    allowed_by_scope INTEGER NOT NULL,
                    exit_code INTEGER,
                    stdout_excerpt TEXT NOT NULL DEFAULT '',
                    stderr_excerpt TEXT NOT NULL DEFAULT '',
                    executed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_history (
                    msg_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    model_used TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            now = _utc_now()
            meta_rows = [
                ("program_name", program_name.strip(), now),
                ("program_slug", slug, now),
                ("platform", platform_name.strip(), now),
            ]
            conn.executemany(
                """
                INSERT INTO program_meta(key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO NOTHING;
                """,
                meta_rows,
            )
    finally:
        conn.close()

    return {
        "program_slug": slug,
        "workspace_dir": str(ws_dir),
        "scope_path": str(scope_path),
        "db_path": str(db_path),
        "artifacts_dir": str(artifacts_dir),
        "logs_dir": str(logs_dir),
    }


def main() -> None:
    kdb = init_knowledge_db()
    print(f"[+] Initialized global knowledge SQLite DB -> {kdb}")
    print("[+] Ready for per-program isolated workspaces via init_program_workspace(name, ...)")


if __name__ == "__main__":
    main()
