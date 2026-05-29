"""SQLite-backed cache for LLM schema analysis results.

Cache key: SHA-256 fingerprint from StatisticalProfiler.fingerprint().
Same fingerprint → same LLM result → no API call made.
Cache never expires; invalidation is explicit via clear() or --no-cache CLI flag.
"""

import sqlite3
from pathlib import Path

from synthforge.core.schema import SchemaProfile

_DDL = """
CREATE TABLE IF NOT EXISTS schema_cache (
    fingerprint  TEXT PRIMARY KEY,
    profile_json TEXT NOT NULL,
    created_at   TEXT DEFAULT (datetime('now')),
    model_used   TEXT,
    cost_usd     REAL
);
"""


class SchemaCache:
    """Persist and retrieve LLM-generated SchemaProfiles by fingerprint.

    Backed by a SQLite database at *db_path*
    (default: ``.synthforge_cache.db`` in the current working directory).
    Thread-safe for the typical single-writer pattern of a generation run.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path or Path(".synthforge_cache.db")
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(_DDL)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, fingerprint: str) -> SchemaProfile | None:
        """Return the cached profile for *fingerprint*, or None if absent."""
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT profile_json FROM schema_cache WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
        if row is None:
            return None
        return SchemaProfile.model_validate_json(row[0])

    def set(
        self,
        fingerprint: str,
        profile: SchemaProfile,
        model_used: str = "",
        cost_usd: float = 0.0,
    ) -> None:
        """Store *profile* under *fingerprint*, overwriting any existing entry."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO schema_cache
                   (fingerprint, profile_json, model_used, cost_usd)
                   VALUES (?, ?, ?, ?)""",
                (fingerprint, profile.model_dump_json(), model_used, cost_usd),
            )

    def clear(self) -> None:
        """Remove all cached entries."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM schema_cache")

    def size(self) -> int:
        """Return the number of cached entries."""
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM schema_cache").fetchone()
        return int(row[0]) if row else 0

    def contains(self, fingerprint: str) -> bool:
        """Return True if *fingerprint* is in the cache."""
        return self.get(fingerprint) is not None
