#!/usr/bin/env python3
"""
core/pdf.py — Hybrid Vector + FTS5 PDF Book & Diagram Ingester for Mimir_AI.
Features:
  - Migration-safe deduplication by SHA-256 + file size (copying data/knowledge.sqlite
    to your Alienware desktop skips all previously ingested books even if paths change).
  - Extracts standard text via `pdftotext`, optional `tesseract` OCR for image/diagram
    pages, and a pure-Python fallback extractor.
  - Generates cosine-searchable float32 vectors (via Ollama embeddings when installed,
    or fast zero-dependency local feature-hashing vectors on offline/constrained hosts)
    stored directly as compact BLOBs inside data/knowledge.sqlite.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from setup.sql import DEFAULT_KNOWLEDGE_DB, connect_sqlite, init_knowledge_db

DEFAULT_PDF_DIR = REPO_ROOT / "PDF_Books"
DEFAULT_PROFILE_PATH = REPO_ROOT / "data" / "hardware_profile.json"
LOCAL_HASH_DIM = 256


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_runtime_settings(profile_path: Path = DEFAULT_PROFILE_PATH) -> tuple[int, str | None, str]:
    chunk_size = 600
    embed_model: str | None = None
    ollama_url = "http://127.0.0.1:11434"
    if profile_path.exists():
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            val = data.get("runtime", {}).get("batching", {}).get("pdf_chunk_size")
            if isinstance(val, int) and 150 <= val <= 3000:
                chunk_size = val
            em = data.get("runtime", {}).get("role_models", {}).get("embeddings")
            if isinstance(em, str) and any(
                em.lower().startswith(p)
                for p in ("nomic-embed", "embeddinggemma", "mxbai-embed", "snowflake-arctic", "all-minilm", "bge-")
            ):
                embed_model = em
            url = data.get("ollama", {}).get("endpoint")
            if isinstance(url, str) and url.strip():
                ollama_url = url.strip()
        except (OSError, json.JSONDecodeError):
            pass
    return chunk_size, embed_model, ollama_url


def _ensure_vector_schema(conn: sqlite3.Connection) -> None:
    with conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ingested_books_sig (
                content_sha256 TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                vector_backend TEXT NOT NULL,
                ingested_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS book_vectors (
                chunk_id INTEGER PRIMARY KEY REFERENCES book_chunks(chunk_id) ON DELETE CASCADE,
                book_id INTEGER NOT NULL REFERENCES books(book_id) ON DELETE CASCADE,
                backend TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vector_blob BLOB NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_book_vectors_book ON book_vectors(book_id);
            """
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _pack_vec(vec: list[float]) -> bytes:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        vec = [x / norm for x in vec]
    arr = array.array("f", vec)
    return arr.tobytes()


def _unpack_vec(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def _cosine_dot(a: array.array, b: array.array) -> float:
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _local_hash_embedding(text: str, dim: int = LOCAL_HASH_DIM) -> list[float]:
    """
    Fast, deterministic, zero-dependency unigram + bigram signed feature hashing
    for offline/constrained laptops. Produces L2-normalized semantic/lexical vectors.
    """
    tokens = re.findall(r"[a-z0-9_./:-]{2,32}", text.lower())
    vec = [0.0] * dim
    if not tokens:
        return vec

    for i, tok in enumerate(tokens):
        h1 = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        idx = h1 % dim
        sign = 1.0 if ((h1 >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

        if i + 1 < len(tokens):
            bigram = f"{tok}_{tokens[i + 1]}"
            h2 = int.from_bytes(hashlib.blake2b(bigram.encode("utf-8"), digest_size=4).digest(), "little")
            b_idx = h2 % dim
            b_sign = 1.0 if ((h2 >> 8) & 1) == 0 else -1.0
            vec[b_idx] += 0.75 * b_sign

    return vec


def _ollama_embedding(text: str, model: str, endpoint: str) -> list[float] | None:
    payload = json.dumps({"model": model, "input": text[:4000]}).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            embs = data.get("embeddings")
            if isinstance(embs, list) and embs and isinstance(embs[0], list):
                return [float(x) for x in embs[0]]
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    return None


def compute_embedding(text: str, embed_model: str | None, ollama_url: str) -> tuple[str, list[float]]:
    if embed_model:
        vec = _ollama_embedding(text, embed_model, ollama_url)
        if vec:
            return f"ollama:{embed_model}", vec
    return f"local_hash_{LOCAL_HASH_DIM}", _local_hash_embedding(text)


def _extract_with_pdftotext(pdf_path: Path) -> str | None:
    bin_path = shutil.which("pdftotext")
    if not bin_path:
        return None
    try:
        proc = subprocess.run(
            [bin_path, "-enc", "UTF-8", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _extract_with_ocr_if_available(pdf_path: Path, max_pages: int = 12) -> str:
    """If pdftoppm + tesseract are installed, OCR image-only/diagram PDFs."""
    pdftoppm = shutil.which("pdftoppm")
    tesseract = shutil.which("tesseract")
    if not pdftoppm or not tesseract:
        return ""

    texts: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="mimir_ocr_") as tmpdir:
            prefix = Path(tmpdir) / "page"
            subprocess.run(
                [pdftoppm, "-png", "-r", "150", "-f", "1", "-l", str(max_pages), str(pdf_path), str(prefix)],
                capture_output=True,
                timeout=90,
                check=False,
            )
            for img in sorted(Path(tmpdir).glob("page-*.png")):
                proc = subprocess.run(
                    [tesseract, str(img), "stdout", "--psm", "6"],
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    texts.append(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return ""
    return "\n".join(texts)


def _extract_fallback_streams(pdf_path: Path) -> str:
    try:
        raw = pdf_path.read_bytes()
    except OSError:
        return ""

    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        stream_bytes = match.group(1)
        data = stream_bytes
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                data = zlib.decompress(stream_bytes, wbits)
                break
            except zlib.error:
                continue

        for lit in re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)", data):
            txt = lit.decode("latin-1", errors="ignore")
            txt = re.sub(r"\\[nrtbf()\\]", " ", txt)
            cleaned = " ".join(txt.split())
            if len(cleaned) >= 2:
                chunks.append(cleaned)

    return "\n".join(chunks)


def extract_pdf_text(pdf_path: Path) -> tuple[str, str]:
    text = _extract_with_pdftotext(pdf_path) or ""
    source_kind = "pdftotext"

    if len(text.split()) < 30:
        fallback = _extract_fallback_streams(pdf_path)
        if len(fallback.split()) > len(text.split()):
            text = fallback
            source_kind = "stream_fallback"

    if len(text.split()) < 30:
        ocr_text = _extract_with_ocr_if_available(pdf_path)
        if len(ocr_text.split()) > len(text.split()):
            text = ocr_text
            source_kind = "ocr_diagram"

    return text, source_kind


def chunk_words(text: str, chunk_words_count: int = 600, overlap_words: int = 80) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words_count:
        return [" ".join(words)]

    step = max(100, chunk_words_count - overlap_words)
    out: list[str] = []
    for start in range(0, len(words), step):
        part = words[start : start + chunk_words_count]
        if not part:
            break
        out.append(" ".join(part))
        if start + chunk_words_count >= len(words):
            break
    return out


def infer_topic(path: Path) -> str:
    lower_name = " ".join(p.lower() for p in path.parts)
    if any(k in lower_name for k in ("android", "apk", "mobile")):
        return "mobile_apk"
    if any(k in lower_name for k in ("bug.bounty", "bug_hunting", "bounty", "web", "sql", "burp", "recon")):
        return "web_bug_bounty"
    if any(k in lower_name for k in ("exploit", "hack", "pentest", "metasploit", "oscp", "reverse", "malware", "mindmap", "forensic")):
        return "hacking_exploitation"
    if any(k in lower_name for k in ("python", "perl", "bash", "script", "machine", "deep_learning", "lstm", "code")):
        return "programming_automation"
    if any(k in lower_name for k in ("linux", "ccna", "network", "admin", "server", "office365", "lte", "core_network")):
        return "server_network_admin"
    return "general"


def ingest_pdfs(
    target_path: Path = DEFAULT_PDF_DIR,
    db_path: Path = DEFAULT_KNOWLEDGE_DB,
    chunk_size: int | None = None,
    limit_files: int | None = None,
    force_reingest: bool = False,
) -> dict[str, Any]:
    init_knowledge_db(db_path)
    if not target_path.exists():
        raise FileNotFoundError(f"PDF path not found: {target_path}")

    default_chunk, embed_model, ollama_url = _load_runtime_settings()
    effective_chunk = chunk_size or default_chunk
    pdf_files = [target_path] if target_path.is_file() else sorted(target_path.rglob("*.pdf"))

    stats = {
        "scanned_pdfs": 0,
        "skipped_already_learned": 0,
        "ingested_books": 0,
        "total_chunks_added": 0,
        "vector_backend": f"ollama:{embed_model}" if embed_model else f"local_hash_{LOCAL_HASH_DIM}",
        "empty_or_unreadable": 0,
        "elapsed_seconds": 0.0,
    }
    start_ts = time.monotonic()
    conn = connect_sqlite(db_path)
    _ensure_vector_schema(conn)

    known_hashes: set[str] = set()
    if not force_reingest:
        for row in conn.execute("SELECT content_sha256 FROM ingested_books_sig").fetchall():
            known_hashes.add(row["content_sha256"])

    try:
        for pdf_file in pdf_files:
            if not pdf_file.is_file():
                continue
            stats["scanned_pdfs"] += 1
            if limit_files is not None and stats["scanned_pdfs"] > limit_files:
                break

            try:
                st = pdf_file.stat()
                file_hash = _sha256_file(pdf_file)
            except OSError:
                stats["empty_or_unreadable"] += 1
                continue

            if not force_reingest and file_hash in known_hashes:
                stats["skipped_already_learned"] += 1
                continue

            text, source_kind = extract_pdf_text(pdf_file)
            chunks = chunk_words(text, chunk_words_count=effective_chunk)
            if not chunks:
                stats["empty_or_unreadable"] += 1
                continue

            topic = infer_topic(pdf_file)
            title = pdf_file.stem.replace("_", " ").replace(".", " ").strip() or pdf_file.name
            title = re.sub(r"\s+", " ", title)
            fpath_str = str(pdf_file)
            now = _utc_now()

            vec_rows: list[tuple[int, str, int, bytes]] = []
            backend_used = stats["vector_backend"]
            for idx, ch in enumerate(chunks):
                tagged_chunk = f"[{title} | {topic} | {source_kind}] {ch}"
                backend_used, vec = compute_embedding(tagged_chunk, embed_model, ollama_url)
                vec_rows.append((idx, backend_used, len(vec), _pack_vec(vec)))

            with conn:
                conn.execute(
                    """
                    INSERT INTO books (title, file_path, topic, page_count, chunk_count, ingested_at)
                    VALUES (?, ?, ?, 0, ?, ?)
                    ON CONFLICT(file_path) DO UPDATE SET
                        title = excluded.title,
                        topic = excluded.topic,
                        chunk_count = excluded.chunk_count,
                        ingested_at = excluded.ingested_at;
                    """,
                    (title, fpath_str, topic, len(chunks), now),
                )
                book_id = conn.execute("SELECT book_id FROM books WHERE file_path = ?;", (fpath_str,)).fetchone()[0]
                conn.execute("DELETE FROM book_vectors WHERE book_id = ?;", (book_id,))
                conn.execute("DELETE FROM book_chunks WHERE book_id = ?;", (book_id,))

                for idx, ch in enumerate(chunks):
                    cur = conn.execute(
                        """
                        INSERT INTO book_chunks (book_id, chunk_index, page_num, content, embedding_json, created_at)
                        VALUES (?, ?, NULL, ?, NULL, ?);
                        """,
                        (book_id, idx, ch, now),
                    )
                    chunk_id = int(cur.lastrowid or 0)
                    _, b_name, dim, blob = vec_rows[idx]
                    conn.execute(
                        """
                        INSERT INTO book_vectors (chunk_id, book_id, backend, dim, vector_blob)
                        VALUES (?, ?, ?, ?, ?);
                        """,
                        (chunk_id, book_id, b_name, dim, blob),
                    )

                conn.execute(
                    """
                    INSERT INTO ingested_books_sig (
                        content_sha256, file_name, file_path, size_bytes,
                        chunk_count, vector_backend, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(content_sha256) DO UPDATE SET
                        file_name = excluded.file_name,
                        file_path = excluded.file_path,
                        size_bytes = excluded.size_bytes,
                        chunk_count = excluded.chunk_count,
                        vector_backend = excluded.vector_backend,
                        ingested_at = excluded.ingested_at;
                    """,
                    (file_hash, pdf_file.name, fpath_str, st.st_size, len(chunks), backend_used, now),
                )

            known_hashes.add(file_hash)
            stats["ingested_books"] += 1
            stats["total_chunks_added"] += len(chunks)
            print(f"  [+] Learned: {pdf_file.name} -> topic={topic}, chunks={len(chunks)}, mode={source_kind}")
    finally:
        conn.close()

    stats["elapsed_seconds"] = round(time.monotonic() - start_ts, 2)
    return stats


def search_books(
    query: str,
    limit: int = 6,
    topic: str | None = None,
    db_path: Path = DEFAULT_KNOWLEDGE_DB,
) -> list[dict[str, Any]]:
    """Hybrid FTS5 + Cosine Vector search across all learned PDF books and diagrams."""
    init_knowledge_db(db_path)
    cleaned = query.strip()
    if not cleaned:
        return []

    _, embed_model, ollama_url = _load_runtime_settings()
    q_backend, q_vec_raw = compute_embedding(cleaned, embed_model, ollama_url)
    q_vec = _unpack_vec(_pack_vec(q_vec_raw))

    conn = connect_sqlite(db_path)
    _ensure_vector_schema(conn)
    scored: dict[int, dict[str, Any]] = {}

    try:
        # 1. Exact/lexical FTS5 retrieval
        tokens = [
            t
            for t in "".join(ch if ch.isalnum() or ch in ("_", "-") else " " for ch in cleaned).split()
            if len(t) >= 2
        ]
        if tokens:
            fts_expr = " OR ".join(f'"{t}"' for t in tokens[:8])
            try:
                rows = conn.execute(
                    """
                    SELECT bc.chunk_id, b.title, b.topic, bc.chunk_index, bc.content,
                           bm25(book_chunks_fts) AS rank_score
                    FROM book_chunks_fts f
                    JOIN book_chunks bc ON bc.chunk_id = f.rowid
                    JOIN books b ON b.book_id = bc.book_id
                    WHERE book_chunks_fts MATCH ?
                      AND (? IS NULL OR b.topic = ?)
                    ORDER BY rank_score
                    LIMIT ?;
                    """,
                    (fts_expr, topic, topic, limit * 4),
                ).fetchall()
                for idx, r in enumerate(rows):
                    cid = int(r["chunk_id"])
                    scored[cid] = {
                        "chunk_id": cid,
                        "title": r["title"],
                        "topic": r["topic"],
                        "chunk_index": r["chunk_index"],
                        "excerpt": " ".join((r["content"] or "").split())[:450],
                        "score": 1.0 / (1.0 + idx),
                    }
            except sqlite3.OperationalError:
                pass

        # 2. Vector cosine similarity boost/fallback
        vec_rows = conn.execute(
            """
            SELECT bv.chunk_id, bv.vector_blob, b.title, b.topic, bc.chunk_index, bc.content
            FROM book_vectors bv
            JOIN book_chunks bc ON bc.chunk_id = bv.chunk_id
            JOIN books b ON b.book_id = bv.book_id
            WHERE bv.backend = ?
              AND (? IS NULL OR b.topic = ?);
            """,
            (q_backend, topic, topic),
        ).fetchall()

        for r in vec_rows:
            cid = int(r["chunk_id"])
            c_vec = _unpack_vec(r["vector_blob"])
            sim = _cosine_dot(q_vec, c_vec)
            if sim <= 0.05 and cid not in scored:
                continue
            if cid in scored:
                scored[cid]["score"] += sim
            else:
                scored[cid] = {
                    "chunk_id": cid,
                    "title": r["title"],
                    "topic": r["topic"],
                    "chunk_index": r["chunk_index"],
                    "excerpt": " ".join((r["content"] or "").split())[:450],
                    "score": sim,
                }

        ranked = sorted(scored.values(), key=lambda x: x["score"], reverse=True)[:limit]
        for item in ranked:
            item["score"] = round(float(item["score"]), 4)
            item.pop("chunk_id", None)
        return ranked
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest or search PDF books & diagrams in Mimir_AI.")
    parser.add_argument("--path", type=Path, default=DEFAULT_PDF_DIR, help="Path to PDF file or PDF_Books directory")
    parser.add_argument("--limit-files", type=int, default=None, help="Max PDF files to scan")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override words per chunk")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if SHA-256 already exists in DB")
    parser.add_argument("--search", type=str, default=None, help="Search indexed PDF library")
    parser.add_argument("--topic", type=str, default=None, help="Optional topic filter (web_bug_bounty, mobile_apk, hacking_exploitation, programming_automation, server_network_admin)")
    parser.add_argument("--limit", type=int, default=5, help="Max search results")
    args = parser.parse_args()

    if args.search:
        print(json.dumps(search_books(args.search, limit=args.limit, topic=args.topic), indent=2))
        return

    print(f"[*] Ingesting PDFs from: {args.path}")
    stats = ingest_pdfs(
        target_path=args.path,
        chunk_size=args.chunk_size,
        limit_files=args.limit_files,
        force_reingest=args.force,
    )
    print(f"[+] Done in {stats['elapsed_seconds']}s -> {json.dumps(stats)}")


if __name__ == "__main__":
    main()
