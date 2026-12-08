"""SQLite-backed cache for LLM schema analysis results.

Cache key: (dataset fingerprint, model, prompt version).
  - fingerprint     SHA-256 from StatisticalProfiler.fingerprint()
  - model           the model that produced the analysis
  - prompt_version  changes whenever the prompt or the output schema changes
Same key -> same LLM result -> no API call. Switching model or changing the
prompt is a cache miss, so a stale analysis is never served.
Entries never expire; invalidation is explicit via clear() or --no-cache.
"""

import sqlite3
from pathlib import Path

from synthforge.core.schema import SchemaProfile

# The table before model and prompt version were part of the key was named
# schema_cache. Its rows cannot be matched to a model or prompt, so they are
# left unused rather than migrated.
_DDL = """
CREATE TABLE IF NOT EXISTS schema_cache_v2 (
    fingerprint     TEXT NOT NULL,
    model           TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    profile_json    TEXT NOT NULL,
    created_at      TEXT DEFAULT (datetime('now')),
    cost_usd        REAL,
    PRIMARY KEY (fingerprint, model, prompt_version)
);
"""


class SchemaCache:
    """Persist and retrieve LLM-generated SchemaProfiles.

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

    def get(
        self, fingerprint: str, model: str = "", prompt_version: str = ""
    ) -> SchemaProfile | None:
        """Return the cached profile for this key, or None if absent."""
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute(
                "SELECT profile_json FROM schema_cache_v2 "
                "WHERE fingerprint = ? AND model = ? AND prompt_version = ?",
                (fingerprint, model, prompt_version),
            ).fetchone()
        if row is None:
            return None
        return SchemaProfile.model_validate_json(row[0])

    def set(
        self,
        fingerprint: str,
        profile: SchemaProfile,
        model: str = "",
        cost_usd: float | None = None,
        prompt_version: str = "",
    ) -> None:
        """Store *profile* under this key, overwriting any existing entry."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO schema_cache_v2
                   (fingerprint, model, prompt_version, profile_json, cost_usd)
                   VALUES (?, ?, ?, ?, ?)""",
                (fingerprint, model, prompt_version, profile.model_dump_json(), cost_usd),
            )

    def clear(self) -> None:
        """Remove all cached entries."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM schema_cache_v2")

    def size(self) -> int:
        """Return the number of cached entries."""
        with sqlite3.connect(self._db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM schema_cache_v2").fetchone()
        return int(row[0]) if row else 0

    def contains(self, fingerprint: str, model: str = "", prompt_version: str = "") -> bool:
        """Return True if this key is in the cache."""
        return self.get(fingerprint, model, prompt_version) is not None
