from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class SQLiteStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=60000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_path TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    title_embedding_json TEXT,
                    title_embedding_model TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    embedding_json TEXT,
                    embedding_model TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_index ON chunks(chunk_index);

                CREATE TABLE IF NOT EXISTS bm25_terms (
                    term TEXT PRIMARY KEY,
                    df INTEGER NOT NULL,
                    idf REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bm25_postings (
                    term TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    tf INTEGER NOT NULL,
                    dl INTEGER NOT NULL,
                    PRIMARY KEY (term, chunk_id),
                    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_bm25_postings_term ON bm25_postings(term);
                CREATE INDEX IF NOT EXISTS idx_bm25_postings_chunk ON bm25_postings(chunk_id);

                CREATE TABLE IF NOT EXISTS bm25_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bm25_chunk_stats (
                    chunk_id TEXT PRIMARY KEY,
                    dl INTEGER NOT NULL,
                    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
                );
                """
            )
            self._ensure_document_columns(conn)

    def _ensure_document_columns(self, conn: sqlite3.Connection) -> None:
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        if "title_embedding_json" not in columns:
            conn.execute("ALTER TABLE documents ADD COLUMN title_embedding_json TEXT")
        if "title_embedding_model" not in columns:
            conn.execute("ALTER TABLE documents ADD COLUMN title_embedding_model TEXT")

    def upsert_document(
        self,
        *,
        document_id: str,
        title: str,
        source_type: str,
        source_path: Optional[str],
        metadata: Dict[str, Any],
        title_embedding_json: Optional[str],
        title_embedding_model: Optional[str],
        now_iso: str,
    ) -> None:
        for attempt in range(5):
            try:
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT INTO documents(
                            id, title, source_type, source_path, metadata_json,
                            title_embedding_json, title_embedding_model, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            title=excluded.title,
                            source_type=excluded.source_type,
                            source_path=excluded.source_path,
                            metadata_json=excluded.metadata_json,
                            title_embedding_json=excluded.title_embedding_json,
                            title_embedding_model=excluded.title_embedding_model,
                            updated_at=excluded.updated_at
                        """,
                        (
                            document_id,
                            title,
                            source_type,
                            source_path,
                            json.dumps(metadata, ensure_ascii=False),
                            title_embedding_json,
                            title_embedding_model,
                            now_iso,
                            now_iso,
                        ),
                    )
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or attempt == 4:
                    raise
                time.sleep(0.2 * (attempt + 1))

    def replace_chunks(
        self,
        *,
        document_id: str,
        chunks: List[Dict[str, Any]],
    ) -> None:
        for attempt in range(5):
            try:
                with self._connect() as conn:
                    old_chunk_ids = [
                        r[0]
                        for r in conn.execute(
                            "SELECT id FROM chunks WHERE document_id = ?",
                            (document_id,),
                        ).fetchall()
                    ]
                    conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
                    conn.executemany(
                        """
                        INSERT INTO chunks(
                            id, document_id, chunk_index, content, token_count, embedding_json, embedding_model, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                c["id"],
                                document_id,
                                c["chunk_index"],
                                c["content"],
                                c["token_count"],
                                c["embedding_json"],
                                c["embedding_model"],
                                c["created_at"],
                            )
                            for c in chunks
                        ],
                    )
                    self._bm25_apply_chunk_delta(conn, old_chunk_ids, chunks)
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or attempt == 4:
                    raise
                time.sleep(0.2 * (attempt + 1))

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if not row:
                return None
            chunk_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE document_id = ?", (document_id,)
            ).fetchone()["cnt"]
            data = dict(row)
            data["metadata"] = json.loads(data.pop("metadata_json") or "{}")
            data["chunk_count"] = int(chunk_count)
            return data

    def list_documents(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON d.id = c.document_id
                GROUP BY d.id
                ORDER BY d.updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for row in rows:
                d = dict(row)
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                out.append(d)
            return out

    def find_documents_by_title(
        self,
        title: str,
        *,
        exact: bool = True,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        norm_title = " ".join((title or "").strip().lower().split())
        if not norm_title:
            return []
        with self._connect() as conn:
            if exact:
                rows = conn.execute(
                    """
                    SELECT d.*, COUNT(c.id) AS chunk_count
                    FROM documents d
                    LEFT JOIN chunks c ON d.id = c.document_id
                    WHERE lower(trim(d.title)) = ?
                    GROUP BY d.id
                    ORDER BY d.updated_at DESC
                    LIMIT ?
                    """,
                    (norm_title, limit),
                ).fetchall()
            else:
                like_pattern = f"%{norm_title}%"
                rows = conn.execute(
                    """
                    SELECT d.*, COUNT(c.id) AS chunk_count
                    FROM documents d
                    LEFT JOIN chunks c ON d.id = c.document_id
                    WHERE lower(d.title) LIKE ?
                    GROUP BY d.id
                    ORDER BY d.updated_at DESC
                    LIMIT ?
                    """,
                    (like_pattern, limit),
                ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as conn:
            old_chunk_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT id FROM chunks WHERE document_id = ?",
                    (document_id,),
                ).fetchall()
            ]
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self._bm25_apply_chunk_delta(conn, old_chunk_ids, [])
            return cur.rowcount > 0

    def all_chunks(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    c.chunk_index,
                    c.content,
                    c.token_count,
                    c.embedding_json,
                    c.embedding_model,
                    d.title,
                    d.source_type,
                    d.source_path
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.document_id, c.chunk_index
                """
            ).fetchall()
            return [dict(r) for r in rows]

    # BM25 persistent inverted index
    def clear_bm25_index(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM bm25_chunk_stats")
            conn.execute("DELETE FROM bm25_postings")
            conn.execute("DELETE FROM bm25_terms")
            conn.execute("DELETE FROM bm25_meta")

    def get_chunk_text_rows(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id AS chunk_id, content FROM chunks ORDER BY id"
            ).fetchall()
            return [dict(r) for r in rows]

    def save_bm25_terms(self, term_rows: List[Dict[str, Any]]) -> None:
        if not term_rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO bm25_terms(term, df, idf)
                VALUES (?, ?, ?)
                ON CONFLICT(term) DO UPDATE SET
                    df=excluded.df,
                    idf=excluded.idf
                """,
                [(r["term"], int(r["df"]), float(r["idf"])) for r in term_rows],
            )

    def save_bm25_postings(self, posting_rows: List[Dict[str, Any]]) -> None:
        if not posting_rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO bm25_postings(term, chunk_id, tf, dl)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(term, chunk_id) DO UPDATE SET
                    tf=excluded.tf,
                    dl=excluded.dl
                """,
                [
                    (r["term"], r["chunk_id"], int(r["tf"]), int(r["dl"]))
                    for r in posting_rows
                ],
            )

    def save_bm25_chunk_stats(self, chunk_stat_rows: List[Dict[str, Any]]) -> None:
        if not chunk_stat_rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO bm25_chunk_stats(chunk_id, dl)
                VALUES (?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    dl=excluded.dl
                """,
                [(r["chunk_id"], int(r["dl"])) for r in chunk_stat_rows],
            )

    def set_bm25_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bm25_meta(key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, value),
            )

    def get_bm25_meta(self) -> Dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM bm25_meta").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def get_chunk_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def has_valid_bm25_index(self) -> bool:
        meta = self.get_bm25_meta()
        if not meta:
            return False
        try:
            indexed_chunk_count = int(meta.get("chunk_count", "0"))
            indexed_term_count = int(meta.get("term_count", "0"))
        except ValueError:
            return False
        if indexed_chunk_count <= 0 or indexed_term_count <= 0:
            return False
        return indexed_chunk_count == self.get_chunk_count()

    def query_bm25_postings(self, terms: List[str]) -> List[Dict[str, Any]]:
        if not terms:
            return []
        placeholders = ",".join("?" for _ in terms)
        sql = f"""
            SELECT
                p.term,
                p.chunk_id,
                p.tf,
                p.dl,
                t.idf,
                c.document_id,
                c.chunk_index,
                c.content,
                d.title,
                d.source_type,
                d.source_path
            FROM bm25_postings p
            JOIN bm25_terms t ON t.term = p.term
            JOIN chunks c ON c.id = p.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE p.term IN ({placeholders})
        """
        with self._connect() as conn:
            rows = conn.execute(sql, terms).fetchall()
        return [dict(r) for r in rows]

    # --- Internal incremental BM25 maintenance ---
    @staticmethod
    def _bm25_tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", (text or "").lower())

    @staticmethod
    def _bm25_idf(n_docs: int, df: int) -> float:
        if n_docs <= 0 or df <= 0:
            return 0.0
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _bm25_enabled(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT COUNT(*) FROM bm25_meta WHERE key='chunk_count'"
        ).fetchone()
        return bool(row and int(row[0]) > 0)

    def _bm25_apply_chunk_delta(
        self,
        conn: sqlite3.Connection,
        old_chunk_ids: List[str],
        new_chunks: List[Dict[str, Any]],
    ) -> None:
        if not self._bm25_enabled(conn):
            return
        # 1) collect decrement df by removed chunks
        dec_by_term: Dict[str, int] = {}
        removed_postings = 0
        removed_dl_total = 0
        if old_chunk_ids:
            placeholders = ",".join("?" for _ in old_chunk_ids)
            for r in conn.execute(
                f"""
                SELECT term, COUNT(*) AS cnt
                FROM bm25_postings
                WHERE chunk_id IN ({placeholders})
                GROUP BY term
                """,
                old_chunk_ids,
            ).fetchall():
                dec_by_term[r["term"]] = int(r["cnt"])
            removed_postings = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM bm25_postings WHERE chunk_id IN ({placeholders})",
                    old_chunk_ids,
                ).fetchone()[0]
            )
            removed_dl_total = int(
                conn.execute(
                    f"SELECT COALESCE(SUM(dl), 0) FROM bm25_chunk_stats WHERE chunk_id IN ({placeholders})",
                    old_chunk_ids,
                ).fetchone()[0]
            )
            conn.execute(
                f"DELETE FROM bm25_postings WHERE chunk_id IN ({placeholders})",
                old_chunk_ids,
            )
            conn.execute(
                f"DELETE FROM bm25_chunk_stats WHERE chunk_id IN ({placeholders})",
                old_chunk_ids,
            )

        # 2) add postings/stats for new chunks
        inc_by_term: Dict[str, int] = {}
        new_posting_rows: List[tuple] = []
        new_stats_rows: List[tuple] = []
        added_dl_total = 0
        for c in new_chunks:
            chunk_id = c["id"]
            tokens = self._bm25_tokenize(c.get("content", ""))
            dl = len(tokens)
            if dl <= 0:
                continue
            tf_counter: Dict[str, int] = {}
            for t in tokens:
                tf_counter[t] = tf_counter.get(t, 0) + 1
            for term, tf in tf_counter.items():
                new_posting_rows.append((term, chunk_id, int(tf), int(dl)))
                inc_by_term[term] = inc_by_term.get(term, 0) + 1
            new_stats_rows.append((chunk_id, int(dl)))
            added_dl_total += dl

        if new_posting_rows:
            conn.executemany(
                """
                INSERT INTO bm25_postings(term, chunk_id, tf, dl)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(term, chunk_id) DO UPDATE SET
                    tf=excluded.tf,
                    dl=excluded.dl
                """,
                new_posting_rows,
            )
        if new_stats_rows:
            conn.executemany(
                """
                INSERT INTO bm25_chunk_stats(chunk_id, dl)
                VALUES (?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    dl=excluded.dl
                """,
                new_stats_rows,
            )

        # 3) update terms(df/idf) only for affected terms
        affected_terms = set(dec_by_term.keys()) | set(inc_by_term.keys())
        if affected_terms:
            placeholders = ",".join("?" for _ in affected_terms)
            existing_df = {
                r["term"]: int(r["df"])
                for r in conn.execute(
                    f"SELECT term, df FROM bm25_terms WHERE term IN ({placeholders})",
                    list(affected_terms),
                ).fetchall()
            }
            chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            upsert_rows = []
            delete_terms = []
            for term in affected_terms:
                old_df = existing_df.get(term, 0)
                new_df = old_df - dec_by_term.get(term, 0) + inc_by_term.get(term, 0)
                if new_df <= 0:
                    delete_terms.append(term)
                    continue
                upsert_rows.append((term, int(new_df), float(self._bm25_idf(chunk_count, new_df))))
            if upsert_rows:
                conn.executemany(
                    """
                    INSERT INTO bm25_terms(term, df, idf)
                    VALUES (?, ?, ?)
                    ON CONFLICT(term) DO UPDATE SET
                        df=excluded.df,
                        idf=excluded.idf
                    """,
                    upsert_rows,
                )
            if delete_terms:
                placeholders = ",".join("?" for _ in delete_terms)
                conn.execute(
                    f"DELETE FROM bm25_terms WHERE term IN ({placeholders})",
                    delete_terms,
                )

        # 4) refresh meta
        chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        term_count = int(conn.execute("SELECT COUNT(*) FROM bm25_terms").fetchone()[0])
        posting_count = int(
            conn.execute("SELECT COALESCE(COUNT(*), 0) FROM bm25_postings").fetchone()[0]
        )
        total_dl = int(
            conn.execute("SELECT COALESCE(SUM(dl), 0) FROM bm25_chunk_stats").fetchone()[0]
        )
        avgdl = (total_dl / chunk_count) if chunk_count > 0 else 0.0
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
        meta_rows = [
            ("chunk_count", str(chunk_count)),
            ("term_count", str(term_count)),
            ("posting_count", str(posting_count)),
            ("avgdl", str(avgdl)),
            ("total_dl", str(total_dl)),
            ("tokenizer", r"\w+ lower"),
            ("built_at", now_iso),
        ]
        conn.executemany(
            """
            INSERT INTO bm25_meta(key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            meta_rows,
        )
