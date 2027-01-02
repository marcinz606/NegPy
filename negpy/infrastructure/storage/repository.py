import sqlite3
import json
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, List, Optional
import numpy as np
from negpy.domain.models import ExportPreset, WorkspaceConfig
from negpy.domain.interfaces import IRepository
from negpy.features.process.models import ProcessMode
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

# Parsed edits kept in memory. One with thousands of retouch points takes over a megabyte, so it is read again instead.
_KEPT_EDITS, _KEPT_EDIT_CHARS = 512, 32_768
# What Clear Saved Edits empties.
_EDIT_TABLES = ["file_settings", "edit_history", "work_prints", "file_marks", "scan_setups", "upright_turns", "auto_wb_marks"]


class StorageRepository(IRepository):
    """
    SQLite backend for settings.
    """

    def __init__(self, edits_db_path: str, settings_db_path: str) -> None:
        self.edits_db_path = edits_db_path
        self.settings_db_path = settings_db_path
        # Raw JSON per key, loaded on first read. This process is the only writer of
        # global_settings, so write-through keeps it exact; values parse per read, so a
        # caller that mutates its result cannot reach the cache.
        self._global_json: Optional[dict[str, str]] = None
        self._global_parsed: dict[str, tuple[str, Any]] = {}
        # History panel refreshes re-read every step; WorkspaceConfig is frozen, so a parse keyed
        # by its JSON text is safe to share and needs no invalidation.
        self._history_parse: dict[str, WorkspaceConfig] = {}
        # The same for saved edits, by file hash: one change to a roll reads each frame's several times.
        self._settings_parse: dict[str, tuple[str, WorkspaceConfig]] = {}
        # Hashes whose edit row was written ("*" for every row) and global keys whose value changed,
        # since the last take_*_writes(): what tells a reader that a frame other than its own moved.
        self._edit_writes: set[str] = set()
        self._setting_writes: set[str] = set()
        # One open connection per thread and database: opening one costs more than most queries.
        # Handles stay open between calls, so a caller that removes the database files closes first.
        self._connections: dict[tuple[int, str], sqlite3.Connection] = {}
        self._in_use: dict[sqlite3.Connection, int] = {}
        self._conn_lock = threading.Lock()
        self._close_idle = False

    @contextmanager
    def _connect(self, path: str):
        """The thread's connection to *path*; commits on success, rolls back on an error."""
        key = (threading.get_ident(), path)
        with self._conn_lock:
            conn = self._connections.get(key)
            if conn is None:
                # check_same_thread=False: one connection per thread serves its own queries,
                # but close() runs on whatever thread tears the repository down.
                conn = sqlite3.connect(path, check_same_thread=False)
                # Under WAL, NORMAL cannot corrupt the database; a power loss can lose only the last commit.
                conn.execute("PRAGMA synchronous=NORMAL")
                self._connections[key] = conn
            self._in_use[conn] = self._in_use.get(conn, 0) + 1
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            self._release(conn, key)

    def _release(self, conn: sqlite3.Connection, key: tuple[int, str]) -> None:
        with self._conn_lock:
            left = self._in_use.get(conn, 1) - 1
            if left > 0:
                self._in_use[conn] = left
                return
            self._in_use.pop(conn, None)
            if self._close_idle or self._connections.get(key) is not conn:
                self._connections.pop(key, None)
                conn.close()

    def close(self) -> None:
        """Stop caching connections and close the open handles; a later call opens new ones.

        A handle a call still uses closes when that call returns.
        """
        with self._conn_lock:
            self._close_idle = True
            for key, conn in list(self._connections.items()):
                if conn not in self._in_use:
                    self._connections.pop(key, None)
                    conn.close()

    def initialize(self) -> None:
        """
        Ensures DB tables exist.
        """
        os.makedirs(os.path.dirname(self.edits_db_path), exist_ok=True)

        with self._connect(self.edits_db_path) as conn:
            # WAL persists on the DB file; per-call connections inherit it
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS file_settings (
                    file_hash TEXT PRIMARY KEY,
                    settings_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS edit_history (
                    file_hash TEXT,
                    step_index INTEGER,
                    settings_json TEXT,
                    PRIMARY KEY (file_hash, step_index)
                )
            """)

            # Named versions of one frame's edit. Deliberately not a column on edit_history: an edit
            # after stepping back truncates the future branch, so a named step would be deleted by
            # the very thing it is meant to survive.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS work_prints (
                    file_hash TEXT,
                    name TEXT,
                    created_at REAL,
                    settings_json TEXT,
                    PRIMARY KEY (file_hash, name)
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS file_marks (
                    file_hash TEXT PRIMARY KEY,
                    mark TEXT NOT NULL
                )
            """)

            # How each scan was made (capture, light, White Balance), keyed by its base hash: one row
            # for every roll fork and half of a scan. origin says who decided it, for the Setup card's hint.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scan_setups (
                    file_hash TEXT PRIMARY KEY,
                    capture TEXT NOT NULL,
                    light TEXT NOT NULL,
                    linear_raw INTEGER NOT NULL,
                    origin TEXT NOT NULL,
                    file_path TEXT
                )
            """)

            # Which way up Auto Orient found each photo: the stored rotation that shows it upright
            # unmirrored, or NULL when it could not tell. A row also says the photo was looked at.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS upright_turns (
                    file_hash TEXT PRIMARY KEY,
                    rotation INTEGER
                )
            """)

            # ML AWB on a photo with no saved edit: on or off, and the film contrast it goes by
            # (JSON, NULL for the default one). A row also says the photo was looked at.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS auto_wb_marks (
                    file_hash TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL,
                    contrast TEXT
                )
            """)

            # One CLIP vector per frame, for "search by meaning" (semantic_model.py).
            # model_version keys it to the model it was computed with, so swapping
            # models leaves old vectors unread instead of scored against a new one.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS image_embeddings (
                    file_hash TEXT PRIMARY KEY,
                    embedding BLOB,
                    model_version TEXT
                )
            """)

            # Migration: add file_path so a mark resolves without the file's hash. Library search
            # joins by path and never hashes, so it would otherwise be blind to triage marks on
            # frames it has not loaded.
            try:
                conn.execute("ALTER TABLE file_marks ADD COLUMN file_path TEXT")
            except sqlite3.OperationalError:
                pass  # already exists

            # Migration: add file_path column for path-based settings recovery
            try:
                conn.execute("ALTER TABLE file_settings ADD COLUMN file_path TEXT")
            except sqlite3.OperationalError:
                pass  # already exists

            # Migration: index on file_path for path-based fallback queries
            conn.execute("CREATE INDEX IF NOT EXISTS idx_file_settings_path ON file_settings(file_path)")

            # Migration: add file_path so a whole-library semantic search can open a match
            # it has never hashed before -- image_embeddings otherwise only round-trips
            # through a hash a caller already holds.
            try:
                conn.execute("ALTER TABLE image_embeddings ADD COLUMN file_path TEXT")
            except sqlite3.OperationalError:
                pass  # already exists

        with self._connect(self.settings_db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS global_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT
                )
            """)

    def save_file_mark(self, file_hash: str, mark: Optional[str], file_path: str = "") -> None:
        """Persists a triage mark ('keeper'/'excluded'); None clears it."""
        with self._connect(self.edits_db_path) as conn:
            if mark:
                conn.execute(
                    "INSERT OR REPLACE INTO file_marks (file_hash, mark, file_path) VALUES (?, ?, ?)",
                    (file_hash, mark, file_path),
                )
            else:
                conn.execute("DELETE FROM file_marks WHERE file_hash = ?", (file_hash,))

    def load_file_marks(self) -> dict[str, str]:
        """Returns all triage marks as {file_hash: mark}."""
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute("SELECT file_hash, mark FROM file_marks")
            return {row[0]: row[1] for row in cursor.fetchall()}

    def load_file_marks_by_path(self) -> dict[str, str]:
        """Triage marks as {file_path: mark}, for lookups that have no hash in hand.
        Marks written before the path column exists are absent, not wrong."""
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute("SELECT file_path, mark FROM file_marks WHERE file_path IS NOT NULL AND file_path != ''")
            return {str(row[0]): str(row[1]) for row in cursor.fetchall()}

    def save_scan_setups(self, rows: list[tuple[str, str, str, bool, str, str]]) -> None:
        """Store (file_hash, capture, light, linear_raw, origin, file_path) rows in one transaction, replacing any."""
        if not rows:
            return
        with self._connect(self.edits_db_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO scan_setups (file_hash, capture, light, linear_raw, origin, file_path) VALUES (?, ?, ?, ?, ?, ?)",
                [(h, c, light, int(bool(lr)), o, p) for h, c, light, lr, o, p in rows],
            )

    def load_scan_setups(self, file_hashes: list[str]) -> dict[str, tuple[str, str, bool, str]]:
        """{file_hash: (capture, light, linear_raw, origin)} for those of *file_hashes* that have a row."""
        out: dict[str, tuple[str, str, bool, str]] = {}
        keys = list(dict.fromkeys(file_hashes))
        with self._connect(self.edits_db_path) as conn:
            for i in range(0, len(keys), 500):
                chunk = keys[i : i + 500]
                cursor = conn.execute(
                    f"SELECT file_hash, capture, light, linear_raw, origin FROM scan_setups WHERE file_hash IN ({','.join('?' * len(chunk))})",
                    chunk,
                )
                for file_hash, capture, light, linear_raw, origin in cursor.fetchall():
                    out[str(file_hash)] = (str(capture), str(light), bool(linear_raw), str(origin))
        return out

    def save_upright_turns(self, turns: dict[str, Optional[int]]) -> None:
        """Store {file_hash: rotation, or None for a photo with no clear way up}. None never replaces a rotation."""
        with self._connect(self.edits_db_path) as conn:
            conn.executemany(
                "INSERT INTO upright_turns (file_hash, rotation) VALUES (?, ?) "
                "ON CONFLICT(file_hash) DO UPDATE SET rotation = COALESCE(excluded.rotation, rotation)",
                list(turns.items()),
            )

    def load_upright_turns(self, file_hashes: list[str]) -> dict[str, Optional[int]]:
        """{file_hash: rotation or None} for those of *file_hashes* that Auto Orient looked at."""
        out: dict[str, Optional[int]] = {}
        keys = list(dict.fromkeys(file_hashes))
        with self._connect(self.edits_db_path) as conn:
            for i in range(0, len(keys), 500):
                chunk = keys[i : i + 500]
                cursor = conn.execute(
                    f"SELECT file_hash, rotation FROM upright_turns WHERE file_hash IN ({','.join('?' * len(chunk))}) "
                    "AND typeof(rotation) IN ('integer', 'null')",
                    chunk,
                )
                out.update((str(h), None if r is None else int(r)) for h, r in cursor.fetchall())
        return out

    def save_auto_wb_marks(self, marks: dict[str, tuple[bool, Optional[tuple]]]) -> None:
        """Store {file_hash: (ML AWB on, film contrast)}."""
        rows = [(h, int(on), None if contrast is None else json.dumps(contrast)) for h, (on, contrast) in marks.items()]
        with self._connect(self.edits_db_path) as conn:
            conn.executemany("INSERT OR REPLACE INTO auto_wb_marks (file_hash, enabled, contrast) VALUES (?, ?, ?)", rows)

    def load_auto_wb_marks(self, file_hashes: list[str]) -> dict[str, tuple[bool, Optional[tuple]]]:
        """{file_hash: (ML AWB on, film contrast)} for those of *file_hashes* that have a mark."""
        out: dict[str, tuple[bool, Optional[tuple]]] = {}
        keys = list(dict.fromkeys(file_hashes))
        with self._connect(self.edits_db_path) as conn:
            for i in range(0, len(keys), 500):
                chunk = keys[i : i + 500]
                query = f"SELECT file_hash, enabled, contrast FROM auto_wb_marks WHERE file_hash IN ({','.join('?' * len(chunk))})"
                for file_hash, on, contrast in conn.execute(query, chunk):
                    out[str(file_hash)] = bool(on), None if contrast is None else tuple(json.loads(contrast))
        return out

    def delete_auto_wb_marks(self, file_hashes: list[str]) -> None:
        with self._connect(self.edits_db_path) as conn:
            conn.executemany("DELETE FROM auto_wb_marks WHERE file_hash = ?", [(h,) for h in file_hashes])

    def take_edit_writes(self) -> set[str]:
        """Hashes whose edit was written since the last call, "*" when every edit may have changed."""
        writes, self._edit_writes = self._edit_writes, set()
        return writes

    def take_setting_writes(self) -> set[str]:
        """Global setting keys whose value changed since the last call."""
        writes, self._setting_writes = self._setting_writes, set()
        return writes

    def save_file_settings(self, file_hash: str, settings: WorkspaceConfig, file_path: str = "") -> None:
        self._edit_writes.add(file_hash)
        with self._connect(self.edits_db_path) as conn:
            settings_json = json.dumps(settings.to_dict(), default=str)
            conn.execute(
                "INSERT OR REPLACE INTO file_settings (file_hash, settings_json, file_path) VALUES (?, ?, ?)",
                (file_hash, settings_json, file_path),
            )

    def load_file_settings(self, file_hash: str) -> Optional[WorkspaceConfig]:
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute(
                "SELECT settings_json FROM file_settings WHERE file_hash = ?",
                (file_hash,),
            )
            row = cursor.fetchone()
        if not row:
            return None
        text = row[0]
        kept = self._settings_parse.get(file_hash)
        if kept is not None and kept[0] == text:
            return kept[1]
        config = WorkspaceConfig.from_flat_dict(json.loads(text))
        if len(text) <= _KEPT_EDIT_CHARS:
            if len(self._settings_parse) >= _KEPT_EDITS:
                self._settings_parse.clear()
            self._settings_parse[file_hash] = (text, config)
        return config

    def path_for_file_hash(self, file_hash: str) -> Optional[str]:
        """The file this hash's edit was last saved against, or None."""
        with self._connect(self.edits_db_path) as conn:
            row = conn.execute(
                "SELECT file_path FROM file_settings WHERE file_hash = ? AND file_path IS NOT NULL AND file_path != ''",
                (file_hash,),
            ).fetchone()
        return str(row[0]) if row else None

    def delete_file_settings(self, file_hash: str) -> None:
        """Delete this hash's saved edit, its undo history and its work prints.

        The triage mark stays: a keep/reject is a judgement on the frame, not an edit.
        """
        self._edit_writes.add(file_hash)
        with self._connect(self.edits_db_path) as conn:
            for table in ("file_settings", "edit_history", "work_prints", "image_embeddings"):
                conn.execute(f"DELETE FROM {table} WHERE file_hash = ?", (file_hash,))

    def save_embedding(self, file_hash: str, vector: np.ndarray, model_version: str, file_path: str = "") -> None:
        with self._connect(self.edits_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO image_embeddings (file_hash, embedding, model_version, file_path) VALUES (?, ?, ?, ?)",
                (file_hash, np.asarray(vector, dtype=np.float32).tobytes(), model_version, file_path),
            )

    def load_embeddings_for(self, hashes: List[str], model_version: str) -> dict[str, np.ndarray]:
        """Cached vectors for many hashes in one round trip, like load_file_settings_many.
        A hash with no cached embedding, or one cached under a retired model_version, is
        simply absent -- indexing has not reached it yet (or needs to again)."""
        out: dict[str, np.ndarray] = {}
        if not hashes:
            return out
        with self._connect(self.edits_db_path) as conn:
            for start in range(0, len(hashes), 500):
                chunk = hashes[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                cursor = conn.execute(
                    f"SELECT file_hash, embedding FROM image_embeddings WHERE model_version = ? AND file_hash IN ({placeholders})",
                    [model_version, *chunk],
                )
                for file_hash, blob in cursor.fetchall():
                    out[str(file_hash)] = np.frombuffer(blob, dtype=np.float32)
        return out

    def load_all_embeddings(self, model_version: str) -> dict[str, tuple[str, np.ndarray]]:
        """Every cached vector under `model_version`, as {file_hash: (file_path, vector)} --
        the whole-library semantic search's candidate set, not scoped to any hash list the
        caller already holds. A row saved before the file_path column existed contributes
        no path and is simply unopenable from a library-wide match."""
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute(
                "SELECT file_hash, file_path, embedding FROM image_embeddings WHERE model_version = ?",
                (model_version,),
            )
            return {
                str(file_hash): (str(file_path or ""), np.frombuffer(blob, dtype=np.float32))
                for file_hash, file_path, blob in cursor.fetchall()
            }

    def load_file_settings_many(self, hashes: List[str]) -> dict[str, WorkspaceConfig]:
        """Saved edits for many hashes in one connection — the search facts for a whole
        roll cost one round trip, not one per frame. Hashes with no saved edit are absent
        from the result, which is what marks a frame as never edited."""
        out: dict[str, WorkspaceConfig] = {}
        if not hashes:
            return out
        with self._connect(self.edits_db_path) as conn:
            # Chunked to stay under SQLite's bound-variable limit on long rolls.
            for start in range(0, len(hashes), 500):
                chunk = hashes[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                cursor = conn.execute(
                    f"SELECT file_hash, settings_json FROM file_settings WHERE file_hash IN ({placeholders})",
                    chunk,
                )
                for file_hash, settings_json in cursor.fetchall():
                    out[str(file_hash)] = WorkspaceConfig.from_flat_dict(json.loads(settings_json))
        return out

    def saved_hashes(self, hashes: List[str]) -> set[str]:
        """The hashes among *hashes* that hold a saved edit, without parsing any of them."""
        out: set[str] = set()
        with self._connect(self.edits_db_path) as conn:
            for start in range(0, len(hashes), 500):
                chunk = hashes[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                cursor = conn.execute(f"SELECT file_hash FROM file_settings WHERE file_hash IN ({placeholders})", chunk)
                out.update(str(row[0]) for row in cursor.fetchall())
        return out

    def load_settings_by_path(self) -> dict[str, WorkspaceConfig]:
        """Every saved edit that knows its file path, as {file_path: config}.

        The bridge that lets a search join edit metadata onto files it has not opened —
        and the reason library search never needs a hash. Only edited files have a row,
        so this stays small next to the size of an archive.
        """
        out: dict[str, WorkspaceConfig] = {}
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute("SELECT file_path, settings_json FROM file_settings WHERE file_path IS NOT NULL AND file_path != ''")
            for file_path, settings_json in cursor.fetchall():
                out[str(file_path)] = WorkspaceConfig.from_flat_dict(json.loads(settings_json))
        return out

    def measured_color_bounds(self) -> list[tuple[tuple, tuple]]:
        """(floors, ceils) each saved color negative measured on its own with the film's own dyes and the
        meter's own white, so neither Crosstalk nor ML AWB is read back as film contrast."""
        query = """
            SELECT json_extract(settings_json, '$.local_floors'), json_extract(settings_json, '$.local_ceils')
            FROM file_settings
            WHERE json_extract(settings_json, '$.process_mode') = ?
              AND COALESCE(json_extract(settings_json, '$.crosstalk_strength'), 0) = 0
              AND COALESCE(json_extract(settings_json, '$.auto_wb'), 0) = 0
              AND json_extract(settings_json, '$.local_floors') IS NOT NULL
        """
        out = []
        with self._connect(self.edits_db_path) as conn:
            for floors, ceils in conn.execute(query, (ProcessMode.C41.value,)):
                pair = tuple(json.loads(floors)), tuple(json.loads(ceils or "[]"))
                if len(pair[0]) == len(pair[1]) == 3 and any(pair[0]):
                    out.append(pair)
        return out

    def file_hashes_for_path(self, file_path: str) -> list[str]:
        """Every hash an edit or a mark is saved under for *file_path*, suffixed ones included."""
        with self._connect(self.edits_db_path) as conn:
            rows = conn.execute(
                "SELECT file_hash FROM file_settings WHERE file_path = ? UNION SELECT file_hash FROM file_marks WHERE file_path = ?",
                (file_path, file_path),
            ).fetchall()
        return sorted(str(row[0]) for row in rows)

    def load_file_settings_by_path(self, file_path: str) -> Optional[tuple[str, WorkspaceConfig]]:
        """Look up settings by file path (fallback for when hash changed due to EXIF edits).
        Returns (old_hash, config) if found, or None."""
        if not file_path:
            return None
        with self._connect(self.edits_db_path) as conn:
            # Half-frame rows ('<hash>#<n>') share the scan's path, and rehoming one onto the
            # whole-file identity would steal that half's edit, so exclude them.
            cursor = conn.execute(
                "SELECT file_hash, settings_json FROM file_settings WHERE file_path = ? AND file_hash NOT LIKE '%#%'",
                (file_path,),
            )
            row = cursor.fetchone()
            if row:
                return str(row[0]), WorkspaceConfig.from_flat_dict(json.loads(row[1]))
        return None

    def rehome_file_settings(self, old_hash: str, new_hash: str, file_path: str) -> None:
        """Move settings, undo history and triage mark from old_hash to new_hash (with
        updated path). No-op if new_hash already holds an edit — a live edit is never
        clobbered by a rehome."""
        if old_hash == new_hash:
            return
        self._edit_writes.update((old_hash, new_hash))
        with self._connect(self.edits_db_path) as conn:
            if conn.execute("SELECT 1 FROM file_settings WHERE file_hash = ?", (new_hash,)).fetchone():
                return
            row = conn.execute(
                "SELECT settings_json FROM file_settings WHERE file_hash = ?",
                (old_hash,),
            ).fetchone()
            if not row:
                return
            conn.execute(
                "INSERT OR REPLACE INTO file_settings (file_hash, settings_json, file_path) VALUES (?, ?, ?)",
                (new_hash, row[0], file_path),
            )
            conn.execute("DELETE FROM file_settings WHERE file_hash = ?", (old_hash,))
            conn.execute("UPDATE OR REPLACE edit_history SET file_hash = ? WHERE file_hash = ?", (new_hash, old_hash))
            conn.execute("UPDATE OR REPLACE work_prints SET file_hash = ? WHERE file_hash = ?", (new_hash, old_hash))
            conn.execute("UPDATE OR REPLACE file_marks SET file_hash = ? WHERE file_hash = ?", (new_hash, old_hash))
            conn.execute("UPDATE OR REPLACE scan_setups SET file_hash = ? WHERE file_hash = ?", (new_hash, old_hash))
            conn.execute("UPDATE OR REPLACE upright_turns SET file_hash = ? WHERE file_hash = ?", (new_hash, old_hash))
            conn.execute("UPDATE OR REPLACE auto_wb_marks SET file_hash = ? WHERE file_hash = ?", (new_hash, old_hash))

    def copy_file_edits(
        self,
        old_hash: str,
        new_hash: str,
        file_path: str,
        transform: Callable[[WorkspaceConfig], WorkspaceConfig],
    ) -> bool:
        """Copy settings, undo history, work prints and triage mark from old_hash to new_hash,
        each edit passed through *transform*. The old rows stay. Returns False, copying
        nothing, when new_hash already holds an edit."""
        if old_hash == new_hash:
            return False

        def rewrite(settings_json: str) -> str:
            config = transform(WorkspaceConfig.from_flat_dict(json.loads(settings_json)))
            return json.dumps(config.to_dict(), default=str)

        self._edit_writes.add(new_hash)
        with self._connect(self.edits_db_path) as conn:
            if conn.execute("SELECT 1 FROM file_settings WHERE file_hash = ?", (new_hash,)).fetchone():
                return False
            row = conn.execute("SELECT settings_json FROM file_settings WHERE file_hash = ?", (old_hash,)).fetchone()
            if row:
                conn.execute(
                    "INSERT INTO file_settings (file_hash, settings_json, file_path) VALUES (?, ?, ?)",
                    (new_hash, rewrite(row[0]), file_path),
                )
            conn.execute("DELETE FROM edit_history WHERE file_hash = ?", (new_hash,))
            for step, settings_json in conn.execute(
                "SELECT step_index, settings_json FROM edit_history WHERE file_hash = ?", (old_hash,)
            ).fetchall():
                conn.execute(
                    "INSERT INTO edit_history (file_hash, step_index, settings_json) VALUES (?, ?, ?)",
                    (new_hash, step, rewrite(settings_json)),
                )
            for name, created_at, settings_json in conn.execute(
                "SELECT name, created_at, settings_json FROM work_prints WHERE file_hash = ?", (old_hash,)
            ).fetchall():
                conn.execute(
                    "INSERT OR REPLACE INTO work_prints (file_hash, name, created_at, settings_json) VALUES (?, ?, ?, ?)",
                    (new_hash, name, created_at, rewrite(settings_json)),
                )
            mark = conn.execute("SELECT mark FROM file_marks WHERE file_hash = ?", (old_hash,)).fetchone()
            if mark:
                conn.execute(
                    "INSERT OR REPLACE INTO file_marks (file_hash, mark, file_path) VALUES (?, ?, ?)",
                    (new_hash, mark[0], file_path),
                )
            conn.execute(
                "INSERT OR IGNORE INTO scan_setups (file_hash, capture, light, linear_raw, origin, file_path) "
                "SELECT ?, capture, light, linear_raw, origin, ? FROM scan_setups WHERE file_hash = ?",
                (new_hash, file_path, old_hash),
            )
            conn.execute(
                "INSERT OR IGNORE INTO upright_turns (file_hash, rotation) SELECT ?, rotation FROM upright_turns WHERE file_hash = ?",
                (new_hash, old_hash),
            )
            conn.execute(
                "INSERT OR IGNORE INTO auto_wb_marks (file_hash, enabled, contrast) "
                "SELECT ?, enabled, contrast FROM auto_wb_marks WHERE file_hash = ?",
                (new_hash, old_hash),
            )
        return True

    def rewrite_edits(self, file_hash: str, transform: Callable[[WorkspaceConfig], WorkspaceConfig]) -> None:
        """Pass the photo's saved edit, undo history and work prints through *transform*. An unreadable one stays as it is."""

        def rewritten(settings: str) -> Optional[str]:
            try:
                return json.dumps(transform(WorkspaceConfig.from_flat_dict(json.loads(settings))).to_dict(), default=str)
            except Exception:
                logger.warning("Could not read an edit of %s", file_hash, exc_info=True)
                return None

        self._edit_writes.add(file_hash)
        with self._connect(self.edits_db_path) as conn:
            for table in ("file_settings", "edit_history", "work_prints"):
                rows = conn.execute(f"SELECT rowid, settings_json FROM {table} WHERE file_hash = ?", (file_hash,)).fetchall()
                edits = [(rewritten(settings), rowid) for rowid, settings in rows]
                conn.executemany(f"UPDATE {table} SET settings_json = ? WHERE rowid = ?", [e for e in edits if e[0] is not None])

    def save_work_print(self, file_hash: str, name: str, settings: WorkspaceConfig) -> None:
        """Store (or replace) a named version of this frame's edit."""
        with self._connect(self.edits_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO work_prints (file_hash, name, created_at, settings_json) VALUES (?, ?, ?, ?)",
                (file_hash, name, time.time(), json.dumps(settings.to_dict(), default=str)),
            )

    def list_work_prints(self, file_hash: str) -> List[str]:
        """This frame's work-print names, newest first."""
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute(
                "SELECT name FROM work_prints WHERE file_hash = ? ORDER BY created_at DESC, rowid DESC",
                (file_hash,),
            )
            return [str(row[0]) for row in cursor.fetchall()]

    def load_work_print(self, file_hash: str, name: str) -> Optional[WorkspaceConfig]:
        with self._connect(self.edits_db_path) as conn:
            row = conn.execute(
                "SELECT settings_json FROM work_prints WHERE file_hash = ? AND name = ?",
                (file_hash, name),
            ).fetchone()
        return WorkspaceConfig.from_flat_dict(json.loads(row[0])) if row else None

    def rename_work_print(self, file_hash: str, name: str, new_name: str) -> None:
        with self._connect(self.edits_db_path) as conn:
            conn.execute(
                "UPDATE work_prints SET name = ? WHERE file_hash = ? AND name = ?",
                (new_name, file_hash, name),
            )

    def delete_work_print(self, file_hash: str, name: str) -> None:
        with self._connect(self.edits_db_path) as conn:
            conn.execute("DELETE FROM work_prints WHERE file_hash = ? AND name = ?", (file_hash, name))

    def save_history_step(self, file_hash: str, index: int, settings: WorkspaceConfig) -> None:
        with self._connect(self.edits_db_path) as conn:
            settings_json = json.dumps(settings.to_dict(), default=str)
            conn.execute(
                "INSERT OR REPLACE INTO edit_history (file_hash, step_index, settings_json) VALUES (?, ?, ?)",
                (file_hash, index, settings_json),
            )

    def load_history_step(self, file_hash: str, index: int) -> Optional[WorkspaceConfig]:
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute(
                "SELECT settings_json FROM edit_history WHERE file_hash = ? AND step_index = ?",
                (file_hash, index),
            )
            row = cursor.fetchone()
            if row:
                data = json.loads(row[0])
                return WorkspaceConfig.from_flat_dict(data)
        return None

    def load_all_history(self, file_hash: str) -> List[tuple[int, WorkspaceConfig]]:
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute(
                "SELECT step_index, settings_json FROM edit_history WHERE file_hash = ? ORDER BY step_index",
                (file_hash,),
            )
            rows = cursor.fetchall()
        if len(self._history_parse) > 4 * len(rows) + 256:
            self._history_parse.clear()
        out = []
        for idx, js in rows:
            config = self._history_parse.get(js)
            if config is None:
                config = self._history_parse[js] = WorkspaceConfig.from_flat_dict(json.loads(js))
            out.append((int(idx), config))
        return out

    def edited_file_names_under(self, folder: str) -> set[str]:
        """Base names of the edited files saved directly under *folder*. Paths compare in the
        platform's case rule (`os.path.normcase`)."""
        under = folder.rstrip("/\\") + os.sep
        with self._connect(self.edits_db_path) as conn:
            rows = conn.execute(
                "SELECT file_path FROM file_settings WHERE lower(substr(file_path, 1, ?)) = lower(?)", (len(under), under)
            ).fetchall()
        key = os.path.normcase(under)
        names = set()
        for (file_path,) in rows:
            path = str(file_path)
            if os.path.normcase(path[: len(under)]) == key and os.sep not in path[len(under) :]:
                names.add(os.path.basename(path))
        return names

    def rehome_path_prefix(self, old_prefix: str, new_prefix: str) -> None:
        """Repoint every path-keyed row under the folder *old_prefix* to *new_prefix*."""
        under = old_prefix + os.sep
        with self._connect(self.edits_db_path) as conn:
            for table in ("file_settings", "file_marks", "scan_setups", "image_embeddings"):
                conn.execute(
                    f"UPDATE {table} SET file_path = ? || substr(file_path, ?) WHERE file_path = ? OR substr(file_path, 1, ?) = ?",
                    (new_prefix, len(old_prefix) + 1, old_prefix, len(under), under),
                )

    def get_max_history_index(self, file_hash: str) -> int:
        with self._connect(self.edits_db_path) as conn:
            cursor = conn.execute("SELECT MAX(step_index) FROM edit_history WHERE file_hash = ?", (file_hash,))
            row = cursor.fetchone()
            if row and row[0] is not None:
                return int(row[0])
        return 0

    def clear_history(self, file_hash: str) -> None:
        with self._connect(self.edits_db_path) as conn:
            conn.execute("DELETE FROM edit_history WHERE file_hash = ?", (file_hash,))

    def truncate_history_above(self, file_hash: str, index: int) -> None:
        """Deletes all history steps with step_index > index (orphaned future branch)."""
        with self._connect(self.edits_db_path) as conn:
            conn.execute(
                "DELETE FROM edit_history WHERE file_hash = ? AND step_index > ?",
                (file_hash, index),
            )

    def prune_history(self, file_hash: str, max_steps: int = 10) -> None:
        with self._connect(self.edits_db_path) as conn:
            # Delete steps older than (current_max_index - max_steps). Find the current max index
            # for this file first.
            cursor = conn.execute("SELECT MAX(step_index) FROM edit_history WHERE file_hash = ?", (file_hash,))
            row = cursor.fetchone()
            if row and row[0] is not None:
                max_idx = row[0]
                conn.execute(
                    "DELETE FROM edit_history WHERE file_hash = ? AND step_index <= ?",
                    (file_hash, max_idx - max_steps),
                )

    def save_global_setting(self, key: str, value: Any) -> None:
        self.save_global_settings({key: value})

    def save_global_settings(self, settings: dict[str, Any]) -> None:
        """Writes many global settings in one transaction (one connection, one commit)."""
        rows = [(k, json.dumps(v, default=str)) for k, v in settings.items()]
        self._setting_writes.update(k for k, raw in rows if self._global_raw(k) != raw)
        with self._connect(self.settings_db_path) as conn:
            conn.executemany("INSERT OR REPLACE INTO global_settings (key, value_json) VALUES (?, ?)", rows)
        if self._global_json is not None:
            self._global_json.update(rows)

    def _global_raw(self, key: str) -> Optional[str]:
        if self._global_json is None:
            with self._connect(self.settings_db_path) as conn:
                self._global_json = dict(conn.execute("SELECT key, value_json FROM global_settings").fetchall())
        return self._global_json.get(key)

    def get_global_setting(self, key: str, default: Any = None) -> Any:
        raw = self._global_raw(key)
        return default if raw is None else json.loads(raw)

    def read_global_setting(self, key: str, default: Any = None) -> Any:
        """get_global_setting parsed once per stored value and shared between calls: never mutate it."""
        raw = self._global_raw(key)
        if raw is None:
            return default
        hit = self._global_parsed.get(key)
        if hit is None or hit[0] is not raw:
            hit = (raw, json.loads(raw))
            self._global_parsed[key] = hit
        return hit[1]

    def save_export_presets(self, presets: List[ExportPreset]) -> None:
        self.save_global_setting("export_presets", [p.to_dict() for p in presets])

    def load_export_presets(self) -> List[ExportPreset]:
        from negpy.domain.models import ExportFormat, ExportResolutionMode

        raw = self.get_global_setting("export_presets", default=None)
        if raw is None:
            return [
                ExportPreset(
                    name="JPEG",
                    enabled=True,
                    export_fmt=ExportFormat.JPEG,
                    jpeg_quality=90,
                    export_resolution_mode=ExportResolutionMode.ORIGINAL.value,
                ),
                ExportPreset(
                    name="TIFF", enabled=False, export_fmt=ExportFormat.TIFF, export_resolution_mode=ExportResolutionMode.ORIGINAL.value
                ),
                ExportPreset(
                    name="PNG", enabled=False, export_fmt=ExportFormat.PNG, export_resolution_mode=ExportResolutionMode.ORIGINAL.value
                ),
            ]
        result = []
        for d in raw:
            try:
                result.append(ExportPreset.from_dict(d))
            except Exception:
                pass
        return result

    # Database management (view and clear), behind the DB Management dialog.

    @staticmethod
    def _count(conn: sqlite3.Connection, table: str) -> int:
        try:
            return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        except sqlite3.OperationalError:
            return 0  # table not created yet

    @staticmethod
    def _db_size_bytes(path: str) -> int:
        """On-disk footprint including the WAL/SHM sidecars (uncheckpointed writes
        live in -wal, so the bare .db size understates real usage)."""
        total = 0
        for suffix in ("", "-wal", "-shm"):
            try:
                total += os.path.getsize(path + suffix)
            except OSError:
                pass
        return total

    def database_stats(self) -> dict[str, int]:
        """Row counts per category plus on-disk sizes, for the management dialog.

        ``export_presets`` is one JSON row inside global_settings, so it's counted
        from that list and excluded from ``app_preferences`` to avoid double-counting.
        """
        with self._connect(self.edits_db_path) as conn:
            file_settings = self._count(conn, "file_settings")
            edit_history = self._count(conn, "edit_history")
            work_prints = self._count(conn, "work_prints")
            file_marks = self._count(conn, "file_marks")

        with self._connect(self.settings_db_path) as conn:
            global_settings = self._count(conn, "global_settings")

        raw_presets = self.get_global_setting("export_presets", default=None)
        export_presets = len(raw_presets) if isinstance(raw_presets, list) else 0
        has_presets_row = raw_presets is not None

        return {
            "file_settings": file_settings,
            "edit_history": edit_history,
            "work_prints": work_prints,
            "file_marks": file_marks,
            "export_presets": export_presets,
            # global_settings rows minus the single export_presets row (if present).
            "app_preferences": max(0, global_settings - (1 if has_presets_row else 0)),
            "edits_db_bytes": self._db_size_bytes(self.edits_db_path),
            "settings_db_bytes": self._db_size_bytes(self.settings_db_path),
        }

    def _wipe(self, path: str, tables: list[str]) -> None:
        """Empty the given tables, then checkpoint + VACUUM so the disk footprint
        actually shrinks (WAL retains freed pages until checkpointed; VACUUM
        rebuilds the file). VACUUM must run outside a transaction; the commit that ends
        the DELETE leaves none open."""
        if "file_settings" in tables:
            self._edit_writes.add("*")
        with self._connect(path) as conn:
            for table in tables:
                try:
                    conn.execute(f"DELETE FROM {table}")
                except sqlite3.OperationalError:
                    pass  # table absent — nothing to clear
        with self._connect(path) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("VACUUM")

    def clear_saved_edits(self) -> None:
        """Drop per-image looks: saved edits, their undo history, work prints, keep/reject
        marks, scan setups, found rotations and ML AWB marks. Rig calibration, export
        presets, and app preferences are left intact — so a reloaded image starts from defaults without
        losing the user's tooling. Flat-field profiles live in the file store
        (APP_CONFIG.flatfield_dir), not here, so they are untouched too."""
        self._wipe(self.edits_db_path, _EDIT_TABLES)

    def reset_everything(self) -> None:
        """Full clean slate: every table in both databases. Export presets, rig
        profiles, roll baselines and all app preferences go too, the last three
        living in global_settings. Schema is preserved (rows only), so the app keeps
        working against the emptied databases without re-init. File-store assets
        (flat-field profiles, sensor/crosstalk matrices) are on disk, not in these
        databases, so they survive — as with a fresh install."""
        self._wipe(self.edits_db_path, _EDIT_TABLES)
        self._wipe(self.settings_db_path, ["global_settings"])
        self._global_json = None
