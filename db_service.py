from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "leashai.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the generated_images table if it does not exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS generated_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_prompt TEXT NOT NULL,
                translated_prompt TEXT NOT NULL,
                final_prompt TEXT NOT NULL,
                style TEXT,
                aspect_ratio TEXT,
                seed INTEGER,
                model TEXT NOT NULL,
                image_url TEXT NOT NULL UNIQUE,
                file_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_generated_image(record: dict[str, Any]) -> dict[str, Any]:
    """Persist generated image metadata without creating duplicate entries."""
    init_db()
    created_at = record.get("created_at") or datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        existing = conn.execute(
            "SELECT * FROM generated_images WHERE image_url = ? OR file_path = ?",
            (record["image_url"], record["file_path"]),
        ).fetchone()
        if existing:
            return dict(existing)

        cur = conn.execute(
            """
            INSERT INTO generated_images (
                raw_prompt, translated_prompt, final_prompt, style,
                aspect_ratio, seed, model, image_url, file_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["raw_prompt"],
                record["translated_prompt"],
                record["final_prompt"],
                record.get("style"),
                record.get("aspect_ratio") or "1:1",
                record.get("seed"),
                record["model"],
                record["image_url"],
                record["file_path"],
                created_at,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM generated_images WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return dict(row) if row else {**record, "id": cur.lastrowid, "created_at": created_at}


def list_generated_images(limit: int = 60) -> list[dict[str, Any]]:
    """Return the most recently generated images."""
    init_db()
    safe_limit = max(1, min(int(limit), 200))
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM generated_images ORDER BY id DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_generated_image(image_id: int) -> bool:
    """Delete an image record by ID and remove its local file if present."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT file_path FROM generated_images WHERE id = ?",
            (image_id,),
        ).fetchone()
        if not row:
            return False
        file_path = Path(row["file_path"])
        conn.execute("DELETE FROM generated_images WHERE id = ?", (image_id,))
        conn.commit()

    try:
        if file_path.is_file():
            file_path.unlink()
    except OSError:
        pass
    return True
