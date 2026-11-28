from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover - optional unless DATABASE_URL uses Postgres
    psycopg = None
    dict_row = None

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "leashai.db"
_DB_INITIALIZED = False


def _get_database_url() -> str:
    return (os.getenv("DATABASE_URL") or "").strip()


def _is_postgres() -> bool:
    url = _get_database_url().lower()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def _resolve_sqlite_path() -> Path:
    url = _get_database_url()
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///"):]
        path = Path(raw)
        return path if path.is_absolute() else (Path(__file__).resolve().parent / path)
    return DEFAULT_DB_PATH


@contextmanager
def _get_conn() -> Iterator[tuple[Any, bool]]:
    """Yield (connection, is_postgres) and close cleanly."""
    if _is_postgres():
        if psycopg is None:
            raise RuntimeError("DATABASE_URL is PostgreSQL, but 'psycopg' is not installed.")
        dsn = _get_database_url()
        if dsn.startswith("postgres://"):
            dsn = "postgresql://" + dsn[len("postgres://"):]
        conn = psycopg.connect(dsn, row_factory=dict_row)
        try:
            yield conn, True
        finally:
            conn.close()
    else:
        db_path = _resolve_sqlite_path()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn, False
        finally:
            conn.close()


def _sql(query: str, is_pg: bool) -> str:
    return query.replace("?", "%s") if is_pg else query


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    """Create required tables and run safe column migrations if needed."""
    global _DB_INITIALIZED
    with _get_conn() as (conn, is_pg):
        id_col = "SERIAL PRIMARY KEY" if is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_key TEXT PRIMARY KEY,
                    telegram_user_id TEXT,
                    username TEXT,
                    first_name TEXT,
                    display_name TEXT,
                    memory_notes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            if not is_pg:
                u_cols = {r["name"] for r in cur.execute("PRAGMA table_info(users)").fetchall()}
                if "display_name" not in u_cols:
                    cur.execute("ALTER TABLE users ADD COLUMN display_name TEXT")
                if "memory_notes" not in u_cols:
                    cur.execute("ALTER TABLE users ADD COLUMN memory_notes TEXT")
            else:
                cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS display_name TEXT")
                cur.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS memory_notes TEXT")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    user_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_sessions_user ON chat_sessions (user_key, updated_at)"
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id {id_col},
                    chat_id TEXT NOT NULL,
                    user_key TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_messages_chat ON chat_messages (chat_id, id)"
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS generated_images (
                    id {id_col},
                    raw_prompt TEXT NOT NULL,
                    translated_prompt TEXT NOT NULL,
                    final_prompt TEXT NOT NULL,
                    style TEXT,
                    aspect_ratio TEXT,
                    seed BIGINT,
                    model TEXT NOT NULL,
                    image_url TEXT NOT NULL UNIQUE,
                    file_path TEXT NOT NULL,
                    telegram_user_id TEXT,
                    user_key TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            if not is_pg:
                cols = {r["name"] for r in cur.execute("PRAGMA table_info(generated_images)").fetchall()}
                if "telegram_user_id" not in cols:
                    cur.execute("ALTER TABLE generated_images ADD COLUMN telegram_user_id TEXT")
                if "user_key" not in cols:
                    cur.execute("ALTER TABLE generated_images ADD COLUMN user_key TEXT")
            else:
                cur.execute("ALTER TABLE generated_images ADD COLUMN IF NOT EXISTS telegram_user_id TEXT")
                cur.execute("ALTER TABLE generated_images ADD COLUMN IF NOT EXISTS user_key TEXT")

            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_generated_images_user ON generated_images (user_key, id)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_usage (
                    telegram_user_id TEXT NOT NULL,
                    usage_date TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (telegram_user_id, usage_date)
                )
                """
            )
    _DB_INITIALIZED = True


def _ensure_db() -> None:
    if not _DB_INITIALIZED:
        init_db()


def upsert_user(
    user_key: str,
    telegram_user_id: int | str | None = None,
    username: str | None = None,
    first_name: str | None = None,
) -> dict[str, Any]:
    """Create or update a user profile keyed by user_key."""
    _ensure_db()
    now = _now_iso()
    tg_uid = str(telegram_user_id) if telegram_user_id else None
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        if is_pg:
            cur.execute(
                """
                INSERT INTO users (user_key, telegram_user_id, username, first_name, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_key) DO UPDATE SET
                    telegram_user_id = COALESCE(EXCLUDED.telegram_user_id, users.telegram_user_id),
                    username = COALESCE(EXCLUDED.username, users.username),
                    first_name = COALESCE(EXCLUDED.first_name, users.first_name),
                    updated_at = EXCLUDED.updated_at
                RETURNING *
                """,
                (user_key, tg_uid, username, first_name, now, now),
            )
            row = cur.fetchone()
            conn.commit()
            return dict(row)
        cur.execute(
            """
            INSERT INTO users (user_key, telegram_user_id, username, first_name, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (user_key) DO UPDATE SET
                telegram_user_id = COALESCE(excluded.telegram_user_id, users.telegram_user_id),
                username = COALESCE(excluded.username, users.username),
                first_name = COALESCE(excluded.first_name, users.first_name),
                updated_at = excluded.updated_at
            """,
            (user_key, tg_uid, username, first_name, now, now),
        )
        conn.commit()
        cur.execute("SELECT * FROM users WHERE user_key = ?", (user_key,))
        row = cur.fetchone()
        return dict(row)


def get_user_profile(user_key: str) -> dict[str, Any] | None:
    """Return user profile including display_name and memory_notes."""
    _ensure_db()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(_sql("SELECT * FROM users WHERE user_key = ?", is_pg), (user_key,))
        row = cur.fetchone()
        return dict(row) if row else None


def update_user_profile(
    user_key: str,
    display_name: str | None = None,
    memory_notes: str | None = None,
    clear_memory: bool = False,
) -> dict[str, Any]:
    """Update user's display_name and/or memory_notes."""
    upsert_user(user_key)
    now = _now_iso()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        if clear_memory:
            cur.execute(
                _sql("UPDATE users SET display_name = NULL, memory_notes = NULL, updated_at = ? WHERE user_key = ?", is_pg),
                (now, user_key),
            )
        else:
            if display_name is not None:
                clean_name = display_name.strip()[:80] or None
                cur.execute(
                    _sql("UPDATE users SET display_name = ?, updated_at = ? WHERE user_key = ?", is_pg),
                    (clean_name, now, user_key),
                )
            if memory_notes is not None:
                clean_notes = memory_notes.strip()[:1500] or None
                cur.execute(
                    _sql("UPDATE users SET memory_notes = ?, updated_at = ? WHERE user_key = ?", is_pg),
                    (clean_notes, now, user_key),
                )
        conn.commit()
        cur.execute(_sql("SELECT * FROM users WHERE user_key = ?", is_pg), (user_key,))
        return dict(cur.fetchone())


def append_user_memory(
    user_key: str,
    new_display_name: str | None = None,
    new_facts: list[str] | None = None,
) -> dict[str, Any]:
    """Merge extracted name and facts into the user's persistent profile."""
    profile = upsert_user(user_key)
    existing_notes = (profile.get("memory_notes") or "").strip()
    existing_lines = [line.strip() for line in existing_notes.splitlines() if line.strip()]
    seen_lower = {line.lstrip("-• ").strip().lower() for line in existing_lines}

    for fact in new_facts or []:
        clean_fact = (fact or "").strip().lstrip("-• ").strip()
        if clean_fact and clean_fact.lower() not in seen_lower:
            seen_lower.add(clean_fact.lower())
            existing_lines.append(f"- {clean_fact}")

    merged_notes = "\n".join(existing_lines)[-1500:] if existing_lines else None
    target_name = new_display_name.strip()[:80] if new_display_name and new_display_name.strip() else None
    return update_user_profile(
        user_key,
        display_name=target_name if target_name is not None else None,
        memory_notes=merged_notes if new_facts else None,
    )


def list_chat_sessions(user_key: str, limit: int = 50) -> list[dict[str, Any]]:
    """List chat sessions belonging only to user_key, newest first."""
    _ensure_db()
    safe_limit = max(1, min(int(limit), 200))
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(
            _sql(
                """
                SELECT s.id, s.user_key, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM chat_sessions s
                LEFT JOIN chat_messages m ON m.chat_id = s.id AND m.user_key = s.user_key
                WHERE s.user_key = ?
                GROUP BY s.id, s.user_key, s.title, s.created_at, s.updated_at
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                is_pg,
            ),
            (user_key, safe_limit),
        )
        return [dict(r) for r in cur.fetchall()]


def get_chat_session(chat_id: str, user_key: str) -> dict[str, Any] | None:
    """Return a single chat session and its messages if owned by user_key."""
    _ensure_db()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(
            _sql("SELECT * FROM chat_sessions WHERE id = ? AND user_key = ?", is_pg),
            (chat_id, user_key),
        )
        session = cur.fetchone()
        if not session:
            return None
        cur.execute(
            _sql(
                "SELECT id, role, content, created_at FROM chat_messages WHERE chat_id = ? AND user_key = ? ORDER BY id ASC",
                is_pg,
            ),
            (chat_id, user_key),
        )
        messages = [dict(m) for m in cur.fetchall()]
        result = dict(session)
        result["messages"] = messages
        return result


def save_chat_session(
    chat_id: str,
    user_key: str,
    title: str,
    messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Create or update a chat session and optionally replace its messages for user_key."""
    _ensure_db()
    now = _now_iso()
    clean_title = (title or "Yangi suhbat").strip()[:80] or "Yangi suhbat"

    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(_sql("SELECT user_key, created_at FROM chat_sessions WHERE id = ?", is_pg), (chat_id,))
        existing = cur.fetchone()
        if existing and existing["user_key"] != user_key:
            raise PermissionError("Bu chat boshqa foydalanuvchiga tegishli")

        if existing:
            cur.execute(
                _sql("UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ? AND user_key = ?", is_pg),
                (clean_title, now, chat_id, user_key),
            )
            created_at = existing["created_at"]
        else:
            created_at = now
            cur.execute(
                _sql(
                    "INSERT INTO chat_sessions (id, user_key, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    is_pg,
                ),
                (chat_id, user_key, clean_title, created_at, now),
            )

        if messages is not None:
            cur.execute(
                _sql("DELETE FROM chat_messages WHERE chat_id = ? AND user_key = ?", is_pg),
                (chat_id, user_key),
            )
            for msg in messages:
                role = msg.get("role")
                content = msg.get("content")
                if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                    cur.execute(
                        _sql(
                            "INSERT INTO chat_messages (chat_id, user_key, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                            is_pg,
                        ),
                        (chat_id, user_key, role, content, now),
                    )
        conn.commit()
    return {
        "id": chat_id,
        "user_key": user_key,
        "title": clean_title,
        "created_at": created_at,
        "updated_at": now,
    }


def delete_chat_session(chat_id: str, user_key: str) -> bool:
    """Delete a chat session and its messages if owned by user_key."""
    _ensure_db()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(
            _sql("SELECT id FROM chat_sessions WHERE id = ? AND user_key = ?", is_pg),
            (chat_id, user_key),
        )
        if not cur.fetchone():
            return False
        cur.execute(
            _sql("DELETE FROM chat_messages WHERE chat_id = ? AND user_key = ?", is_pg),
            (chat_id, user_key),
        )
        cur.execute(
            _sql("DELETE FROM chat_sessions WHERE id = ? AND user_key = ?", is_pg),
            (chat_id, user_key),
        )
        conn.commit()
    return True


def save_generated_image(record: dict[str, Any]) -> dict[str, Any]:
    """Persist generated image metadata scoped to user_key without creating duplicates."""
    _ensure_db()
    created_at = record.get("created_at") or _now_iso()
    tg_uid = str(record["telegram_user_id"]) if record.get("telegram_user_id") else None
    user_key = (record.get("user_key") or (f"tg:{tg_uid}" if tg_uid else None))

    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(
            _sql("SELECT * FROM generated_images WHERE image_url = ? OR file_path = ?", is_pg),
            (record["image_url"], record["file_path"]),
        )
        existing = cur.fetchone()
        if existing:
            return dict(existing)

        insert_sql = """
            INSERT INTO generated_images (
                raw_prompt, translated_prompt, final_prompt, style,
                aspect_ratio, seed, model, image_url, file_path, telegram_user_id, user_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        if is_pg:
            insert_sql += " RETURNING *"

        params = (
            record["raw_prompt"],
            record["translated_prompt"],
            record["final_prompt"],
            record.get("style"),
            record.get("aspect_ratio") or "1:1",
            record.get("seed"),
            record["model"],
            record["image_url"],
            record["file_path"],
            tg_uid,
            user_key,
            created_at,
        )
        cur.execute(_sql(insert_sql, is_pg), params)
        if is_pg:
            row = cur.fetchone()
            conn.commit()
            return dict(row)

        last_id = cur.lastrowid
        conn.commit()
        cur.execute("SELECT * FROM generated_images WHERE id = ?", (last_id,))
        row = cur.fetchone()
        return dict(row) if row else {**record, "id": last_id, "user_key": user_key, "created_at": created_at}


def list_generated_images(
    user_key: str,
    limit: int = 60,
    query: str | None = None,
) -> list[dict[str, Any]]:
    """Return the most recently generated images owned strictly by user_key."""
    _ensure_db()
    safe_limit = max(1, min(int(limit), 200))
    clean_q = (query or "").strip()

    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        if clean_q:
            like = f"%{clean_q}%"
            op = "ILIKE" if is_pg else "LIKE"
            cur.execute(
                _sql(
                    f"""
                    SELECT * FROM generated_images
                    WHERE user_key = ?
                      AND (raw_prompt {op} ? OR translated_prompt {op} ? OR COALESCE(style, '') {op} ?)
                    ORDER BY id DESC LIMIT ?
                    """,
                    is_pg,
                ),
                (user_key, like, like, like, safe_limit),
            )
        else:
            cur.execute(
                _sql("SELECT * FROM generated_images WHERE user_key = ? ORDER BY id DESC LIMIT ?", is_pg),
                (user_key, safe_limit),
            )
        return [dict(r) for r in cur.fetchall()]


def list_user_prompt_history(user_key: str, limit: int = 8) -> list[str]:
    """Return distinct recent raw prompts for user_key."""
    _ensure_db()
    safe_limit = max(1, min(int(limit), 25))
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(
            _sql(
                """
                SELECT raw_prompt FROM generated_images
                WHERE user_key = ?
                ORDER BY id DESC
                LIMIT 50
                """,
                is_pg,
            ),
            (user_key,),
        )
        seen: set[str] = set()
        prompts: list[str] = []
        for row in cur.fetchall():
            p = (row["raw_prompt"] or "").strip()
            if p and p not in seen:
                seen.add(p)
                prompts.append(p)
                if len(prompts) >= safe_limit:
                    break
        return prompts


def get_generated_image(image_id: int, user_key: str | None = None) -> dict[str, Any] | None:
    """Return a single generated image record by ID, optionally enforcing user_key ownership."""
    _ensure_db()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        if user_key:
            cur.execute(
                _sql("SELECT * FROM generated_images WHERE id = ? AND user_key = ?", is_pg),
                (image_id, user_key),
            )
        else:
            cur.execute(_sql("SELECT * FROM generated_images WHERE id = ?", is_pg), (image_id,))
        row = cur.fetchone()
        return dict(row) if row else None


def delete_generated_image(image_id: int, user_key: str) -> bool:
    """Delete an image record by ID if owned by user_key, and remove its local file if present."""
    _ensure_db()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(
            _sql("SELECT file_path FROM generated_images WHERE id = ? AND user_key = ?", is_pg),
            (image_id, user_key),
        )
        row = cur.fetchone()
        if not row:
            return False
        file_path = Path(row["file_path"])
        cur.execute(
            _sql("DELETE FROM generated_images WHERE id = ? AND user_key = ?", is_pg),
            (image_id, user_key),
        )
        conn.commit()

    try:
        if file_path.is_file():
            file_path.unlink()
    except OSError:
        pass
    return True


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def get_daily_usage(telegram_user_id: int | str | None, limit: int) -> dict[str, Any]:
    """Return today's generation usage and remaining quota for a Telegram user."""
    _ensure_db()
    if not telegram_user_id or limit <= 0:
        return {"used": 0, "limit": max(0, limit), "remaining": max(0, limit), "allowed": True}

    uid = str(telegram_user_id)
    today = _today_utc()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        cur.execute(
            _sql("SELECT count FROM daily_usage WHERE telegram_user_id = ? AND usage_date = ?", is_pg),
            (uid, today),
        )
        row = cur.fetchone()
        used = int(row["count"]) if row else 0

    remaining = max(0, limit - used)
    return {"used": used, "limit": limit, "remaining": remaining, "allowed": used < limit}


def increment_daily_usage(telegram_user_id: int | str | None) -> int:
    """Increment today's generation count for a Telegram user and return new total."""
    _ensure_db()
    if not telegram_user_id:
        return 0

    uid = str(telegram_user_id)
    today = _today_utc()
    with _get_conn() as (conn, is_pg):
        cur = conn.cursor()
        if is_pg:
            cur.execute(
                """
                INSERT INTO daily_usage (telegram_user_id, usage_date, count)
                VALUES (%s, %s, 1)
                ON CONFLICT (telegram_user_id, usage_date)
                DO UPDATE SET count = daily_usage.count + 1
                RETURNING count
                """,
                (uid, today),
            )
            new_count = int(cur.fetchone()["count"])
        else:
            cur.execute(
                """
                INSERT INTO daily_usage (telegram_user_id, usage_date, count)
                VALUES (?, ?, 1)
                ON CONFLICT (telegram_user_id, usage_date)
                DO UPDATE SET count = daily_usage.count + 1
                """,
                (uid, today),
            )
            cur.execute(
                "SELECT count FROM daily_usage WHERE telegram_user_id = ? AND usage_date = ?",
                (uid, today),
            )
            new_count = int(cur.fetchone()["count"])
        conn.commit()
    return new_count
