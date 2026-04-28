import os
import sqlite3
import time

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "batch_jobs.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS batch_history (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id        TEXT    UNIQUE NOT NULL,
            model           TEXT    NOT NULL DEFAULT '',
            total_files     INTEGER NOT NULL DEFAULT 0,
            created_at      TEXT    NOT NULL DEFAULT '',
            updated_at      TEXT    NOT NULL DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS batch_files (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id        TEXT    NOT NULL,
            custom_id       TEXT    NOT NULL DEFAULT '',
            original_name   TEXT    NOT NULL DEFAULT '',
            original_path   TEXT    NOT NULL DEFAULT '',
            file_uri        TEXT    NOT NULL DEFAULT '',
            mime_type       TEXT    NOT NULL DEFAULT '',
            status          TEXT    NOT NULL DEFAULT 'PENDING',
            error_message   TEXT    NOT NULL DEFAULT '',
            created_at      TEXT    NOT NULL DEFAULT '',
            FOREIGN KEY (batch_id) REFERENCES batch_history(batch_id)
        );

        CREATE INDEX IF NOT EXISTS idx_batch_files_batch_id ON batch_files(batch_id);
    """)
    conn.commit()
    conn.close()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --- batch_history ---

def insert_batch_history(batch_id, model, total_files):
    conn = get_connection()
    now = _now()
    conn.execute(
        """INSERT INTO batch_history (batch_id, model, total_files, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?)""",
        (batch_id, model, total_files, now, now),
    )
    conn.commit()
    conn.close()


def get_batch_history(batch_id):
    conn = get_connection()
    row = conn.execute("SELECT * FROM batch_history WHERE batch_id = ?", (batch_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def list_batch_history(limit=50):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM batch_history ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_batch_history(batch_id):
    conn = get_connection()
    conn.execute("DELETE FROM batch_files WHERE batch_id = ?", (batch_id,))
    conn.execute("DELETE FROM batch_history WHERE batch_id = ?", (batch_id,))
    conn.commit()
    conn.close()


# --- batch_files ---

def insert_batch_files(batch_id, uploaded_files):
    conn = get_connection()
    now = _now()
    rows = [
        (batch_id, f"session_{i+1}", uf.get("original_name", ""), uf["path"], uf.get("file_uri", ""), uf.get("mime_type", ""), "PENDING", "", now)
        for i, uf in enumerate(uploaded_files)
    ]
    conn.executemany(
        """INSERT INTO batch_files (batch_id, custom_id, original_name, original_path, file_uri, mime_type, status, error_message, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()
    conn.close()


def update_file_status(batch_id, custom_id, status, error_message=""):
    conn = get_connection()
    conn.execute(
        """UPDATE batch_files SET status = ?, error_message = ? WHERE batch_id = ? AND custom_id = ?""",
        (status, error_message, batch_id, custom_id),
    )
    conn.commit()
    conn.close()


def get_batch_files(batch_id):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM batch_files WHERE batch_id = ? ORDER BY custom_id", (batch_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_file_map(batch_id):
    """Return {custom_id: original_path} for a batch — replaces JSON file_map."""
    files = get_batch_files(batch_id)
    return {f["custom_id"]: f["original_path"] for f in files}
