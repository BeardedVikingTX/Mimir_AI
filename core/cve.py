#!/usr/bin/env python3
"""
core/cve.py — Incremental CVE JSON Ingester & FTS5 Search for Mimir_AI.
Walks CVE_Lists directories (CVE JSON 5.x layout and similar JSON records)
and populates the cves + cves_fts tables in data/knowledge.sqlite.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from setup.sql import DEFAULT_KNOWLEDGE_DB, connect_sqlite, init_knowledge_db


DEFAULT_CVE_DIR = REPO_ROOT / "CVE_Lists"
DEFAULT_PROFILE_PATH = REPO_ROOT / "data" / "hardware_profile.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_batch_size(profile_path: Path = DEFAULT_PROFILE_PATH) -> int:
    if profile_path.exists():
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            val = data.get("runtime", {}).get("batching", {}).get("cve_batch_size")
            if isinstance(val, int) and val > 0:
                return val
        except (OSError, json.JSONDecodeError):
            pass
    return 5000


def _collect_strings(obj: Any, out: list[str], max_items: int = 50) -> None:
    if len(out) >= max_items or obj is None:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s and s not in out:
            out.append(s)
    elif isinstance(obj, list):
        for item in obj:
            if len(out) >= max_items:
                break
            _collect_strings(item, out, max_items)
    elif isinstance(obj, dict):
        for v in obj.values():
            if len(out) >= max_items:
                break
            _collect_strings(v, out, max_items)


def _extract_cvss(metrics_list: Any) -> tuple[float | None, str]:
    if not isinstance(metrics_list, list):
        return None, ""

    best_score: float | None = None
    best_severity = ""

    for entry in metrics_list:
        if not isinstance(entry, dict):
            continue
        for _, block in entry.items():
            if not isinstance(block, dict):
                continue
            score_val = block.get("baseScore")
            sev_val = block.get("baseSeverity") or ""
            if isinstance(score_val, (int, float)):
                score_f = float(score_val)
                if best_score is None or score_f > best_score:
                    best_score = score_f
                    best_severity = str(sev_val).upper()

    if best_score is not None and not best_severity:
        if best_score >= 9.0:
            best_severity = "CRITICAL"
        elif best_score >= 7.0:
            best_severity = "HIGH"
        elif best_score >= 4.0:
            best_severity = "MEDIUM"
        else:
            best_severity = "LOW"

    return best_score, best_severity


def _extract_cwes(containers: dict[str, Any]) -> list[str]:
    cwes: list[str] = []
    sources: list[dict[str, Any]] = []

    cna = containers.get("cna")
    if isinstance(cna, dict):
        sources.append(cna)

    adp_list = containers.get("adp")
    if isinstance(adp_list, list):
        for item in adp_list:
            if isinstance(item, dict):
                sources.append(item)

    for src in sources:
        ptypes = src.get("problemTypes")
        if not isinstance(ptypes, list):
            continue
        for pt in ptypes:
            if not isinstance(pt, dict):
                continue
            for desc in pt.get("descriptions", []) if isinstance(pt.get("descriptions"), list) else []:
                if not isinstance(desc, dict):
                    continue
                cwe_id = (desc.get("cweId") or "").strip().upper()
                if cwe_id and cwe_id not in cwes:
                    cwes.append(cwe_id)
                txt = (desc.get("description") or "").strip()
                if txt.upper().startswith("CWE-") and txt.upper() not in cwes:
                    cwes.append(txt.upper().split()[0])

    return cwes


def parse_cve_record(data: dict[str, Any], source_file: str) -> tuple[str, str, str, float | None, str, str, str, str, str, str, str] | None:
    if not isinstance(data, dict):
        return None

    meta = data.get("cveMetadata") if isinstance(data.get("cveMetadata"), dict) else {}
    cve_id = (
        meta.get("cveId")
        or data.get("cveId")
        or data.get("id")
        or ""
    )
    if not isinstance(cve_id, str) or not cve_id.strip():
        return None
    cve_id = cve_id.strip().upper()

    state = str(meta.get("state") or data.get("state") or "PUBLISHED").strip().upper()
    date_pub = str(
        meta.get("datePublished")
        or meta.get("dateReserved")
        or data.get("published")
        or ""
    ).strip()

    containers = data.get("containers") if isinstance(data.get("containers"), dict) else {}
    cna = containers.get("cna") if isinstance(containers.get("cna"), dict) else {}

    # Descriptions
    descs: list[str] = []
    raw_descs = cna.get("descriptions")
    if isinstance(raw_descs, list):
        for d in raw_descs:
            if isinstance(d, dict):
                val = (d.get("value") or "").strip()
                if val and val not in descs:
                    descs.append(val)
    if not descs and isinstance(data.get("description"), str):
        descs.append(data["description"].strip())
    description = "\n".join(descs)[:4000]

    # CWEs
    cwe_ids = ", ".join(_extract_cwes(containers))

    # Vendors & Products
    vendors: list[str] = []
    products: list[str] = []
    affected_list = cna.get("affected")
    if isinstance(affected_list, list):
        for aff in affected_list:
            if not isinstance(aff, dict):
                continue
            v = (aff.get("vendor") or "").strip()
            p = (aff.get("product") or "").strip()
            if v and v not in vendors:
                vendors.append(v)
            if p and p not in products:
                products.append(p)

    # Metrics (CNA first, then ADP)
    metrics_combined: list[Any] = []
    if isinstance(cna.get("metrics"), list):
        metrics_combined.extend(cna["metrics"])
    if isinstance(containers.get("adp"), list):
        for adp in containers["adp"]:
            if isinstance(adp, dict) and isinstance(adp.get("metrics"), list):
                metrics_combined.extend(adp["metrics"])

    cvss_score, severity = _extract_cvss(metrics_combined)

    return (
        cve_id,
        state,
        cwe_ids,
        cvss_score,
        severity,
        ", ".join(vendors)[:1000],
        ", ".join(products)[:1000],
        description,
        date_pub,
        source_file,
        _utc_now(),
    )


def ingest_cve_directory(
    cve_dir: Path = DEFAULT_CVE_DIR,
    db_path: Path = DEFAULT_KNOWLEDGE_DB,
    batch_size: int | None = None,
    limit_files: int | None = None,
    skip_rejected: bool = True,
) -> dict[str, Any]:
    init_knowledge_db(db_path)
    if not cve_dir.exists():
        raise FileNotFoundError(f"CVE directory not found: {cve_dir}")

    effective_batch = batch_size or _load_batch_size()
    conn = connect_sqlite(db_path)

    stats = {
        "scanned_files": 0,
        "skipped_unchanged": 0,
        "parsed_cves": 0,
        "skipped_rejected_or_invalid": 0,
        "parse_errors": 0,
        "elapsed_seconds": 0.0,
    }
    start_ts = time.monotonic()

    known_files: dict[str, tuple[int, int]] = {}
    cur = conn.execute("SELECT file_path, mtime_ns, size_bytes FROM ingested_files WHERE category = 'cve'")
    for row in cur.fetchall():
        known_files[row["file_path"]] = (row["mtime_ns"], row["size_bytes"])

    pending_cves: list[tuple[Any, ...]] = []
    pending_files: list[tuple[Any, ...]] = []

    def _flush() -> None:
        if not pending_cves and not pending_files:
            return
        with conn:
            if pending_cves:
                conn.executemany(
                    """
                    INSERT INTO cves (
                        cve_id, state, cwe_ids, cvss_score, severity,
                        vendors, products, description, date_published,
                        source_file, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cve_id) DO UPDATE SET
                        state = excluded.state,
                        cwe_ids = CASE WHEN excluded.cwe_ids != '' THEN excluded.cwe_ids ELSE cves.cwe_ids END,
                        cvss_score = COALESCE(excluded.cvss_score, cves.cvss_score),
                        severity = CASE WHEN excluded.severity != '' THEN excluded.severity ELSE cves.severity END,
                        vendors = CASE WHEN excluded.vendors != '' THEN excluded.vendors ELSE cves.vendors END,
                        products = CASE WHEN excluded.products != '' THEN excluded.products ELSE cves.products END,
                        description = CASE WHEN excluded.description != '' THEN excluded.description ELSE cves.description END,
                        date_published = CASE WHEN excluded.date_published != '' THEN excluded.date_published ELSE cves.date_published END,
                        source_file = excluded.source_file,
                        updated_at = excluded.updated_at;
                    """,
                    pending_cves,
                )
            if pending_files:
                conn.executemany(
                    """
                    INSERT INTO ingested_files (
                        file_path, category, mtime_ns, size_bytes, record_count, ingested_at
                    ) VALUES (?, 'cve', ?, ?, ?, ?)
                    ON CONFLICT(file_path) DO UPDATE SET
                        mtime_ns = excluded.mtime_ns,
                        size_bytes = excluded.size_bytes,
                        record_count = excluded.record_count,
                        ingested_at = excluded.ingested_at;
                    """,
                    pending_files,
                )
        pending_cves.clear()
        pending_files.clear()

    try:
        for path in cve_dir.rglob("*.json"):
            if not path.is_file():
                continue
            stats["scanned_files"] += 1
            if limit_files is not None and stats["scanned_files"] > limit_files:
                break

            try:
                st = path.stat()
            except OSError:
                stats["parse_errors"] += 1
                continue

            fpath_str = str(path)
            prev = known_files.get(fpath_str)
            if prev is not None and prev == (st.st_mtime_ns, st.st_size):
                stats["skipped_unchanged"] += 1
                continue

            try:
                raw_text = path.read_text(encoding="utf-8", errors="replace")
                payload = json.loads(raw_text)
            except (OSError, json.JSONDecodeError):
                stats["parse_errors"] += 1
                continue

            records = payload if isinstance(payload, list) else [payload]
            file_records = 0

            for rec in records:
                parsed = parse_cve_record(rec, fpath_str)
                if not parsed:
                    stats["skipped_rejected_or_invalid"] += 1
                    continue
                if skip_rejected and parsed[1] == "REJECTED":
                    stats["skipped_rejected_or_invalid"] += 1
                    continue
                pending_cves.append(parsed)
                stats["parsed_cves"] += 1
                file_records += 1

            pending_files.append((fpath_str, st.st_mtime_ns, st.st_size, file_records, _utc_now()))

            if len(pending_cves) >= effective_batch:
                _flush()

        _flush()
    finally:
        conn.close()

    stats["elapsed_seconds"] = round(time.monotonic() - start_ts, 2)
    return stats


def search_cves(
    query: str,
    limit: int = 10,
    min_cvss: float | None = None,
    db_path: Path = DEFAULT_KNOWLEDGE_DB,
) -> list[dict[str, Any]]:
    init_knowledge_db(db_path)
    cleaned = query.strip()
    if not cleaned:
        return []

    conn = connect_sqlite(db_path)
    try:
        upper_q = cleaned.upper()
        if upper_q.startswith("CVE-") or upper_q.startswith("CWE-"):
            sql = """
                SELECT cve_id, state, cwe_ids, cvss_score, severity, vendors, products, description
                FROM cves
                WHERE (UPPER(cve_id) LIKE ? OR UPPER(cwe_ids) LIKE ?)
                  AND (? IS NULL OR COALESCE(cvss_score, 0.0) >= ?)
                ORDER BY COALESCE(cvss_score, 0.0) DESC, cve_id DESC
                LIMIT ?;
            """
            rows = conn.execute(sql, (f"%{upper_q}%", f"%{upper_q}%", min_cvss, min_cvss, limit)).fetchall()
        else:
            # Build safe FTS5 query from alphanumeric tokens
            tokens = [t for t in "".join(ch if ch.isalnum() or ch in ("_", "-") else " " for ch in cleaned).split() if len(t) >= 2]
            if not tokens:
                return []
            fts_expr = " AND ".join(f'"{t}"' for t in tokens[:6])
            sql = """
                SELECT c.cve_id, c.state, c.cwe_ids, c.cvss_score, c.severity, c.vendors, c.products, c.description
                FROM cves_fts f
                JOIN cves c ON c.rowid = f.rowid
                WHERE cves_fts MATCH ?
                  AND (? IS NULL OR COALESCE(c.cvss_score, 0.0) >= ?)
                ORDER BY bm25(cves_fts), COALESCE(c.cvss_score, 0.0) DESC
                LIMIT ?;
            """
            try:
                rows = conn.execute(sql, (fts_expr, min_cvss, min_cvss, limit)).fetchall()
            except sqlite3.OperationalError:
                like_expr = f"%{cleaned}%"
                rows = conn.execute(
                    """
                    SELECT cve_id, state, cwe_ids, cvss_score, severity, vendors, products, description
                    FROM cves
                    WHERE (description LIKE ? OR products LIKE ? OR vendors LIKE ?)
                      AND (? IS NULL OR COALESCE(cvss_score, 0.0) >= ?)
                    LIMIT ?;
                    """,
                    (like_expr, like_expr, like_expr, min_cvss, min_cvss, limit),
                ).fetchall()

        return [dict(r) for r in rows]
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest or search CVE_Lists JSON files in Mimir_AI.")
    parser.add_argument("--dir", type=Path, default=DEFAULT_CVE_DIR, help="Path to CVE_Lists root directory")
    parser.add_argument("--limit-files", type=int, default=None, help="Optional max JSON files to scan (good for a quick test)")
    parser.add_argument("--include-rejected", action="store_true", help="Include REJECTED CVE records")
    parser.add_argument("--search", type=str, default=None, help="Search indexed CVEs (e.g., 'CWE-89', 'CVE-2024', 'open redirect')")
    parser.add_argument("--min-cvss", type=float, default=None, help="Minimum CVSS score filter")
    parser.add_argument("--limit", type=int, default=10, help="Max search results")
    args = parser.parse_args()

    if args.search:
        results = search_cves(args.search, limit=args.limit, min_cvss=args.min_cvss)
        print(json.dumps(results, indent=2))
        return

    print(f"[*] Scanning CVE JSON directory: {args.dir}")
    stats = ingest_cve_directory(
        cve_dir=args.dir,
        limit_files=args.limit_files,
        skip_rejected=not args.include_rejected,
    )
    print(f"[+] Done in {stats['elapsed_seconds']}s -> {json.dumps(stats)}")


if __name__ == "__main__":
    main()
