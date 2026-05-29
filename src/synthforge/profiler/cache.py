"""SQLite-backed cache for LLM schema analysis results — Phase 2, Week 8.

Cache key: SHA-256 fingerprint from StatisticalProfiler.fingerprint().
Same fingerprint → same LLM result → no API call.
Cache never expires; invalidation is explicit via clear() or --no-cache CLI flag.
"""

from pathlib import Path

from synthforge.core.schema import SchemaProfile


class SchemaCache:
    """Persist and retrieve LLM-generated SchemaProfiles by fingerprint.

    Backed by a SQLite database at *db_path* (default: .synthforge_cache.db).
    Implemented in Phase 2, Week 8.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path or Path(".synthforge_cache.db")

    def get(self, fingerprint: str) -> SchemaProfile | None:
        """Return the cached profile for *fingerprint*, or None if not cached."""
        raise NotImplementedError("SchemaCache.get() — Phase 2")

    def set(
        self,
        fingerprint: str,
        profile: SchemaProfile,
        model_used: str,
        cost_usd: float,
    ) -> None:
        """Store *profile* under *fingerprint*."""
        raise NotImplementedError("SchemaCache.set() — Phase 2")

    def clear(self) -> None:
        """Remove all cached entries."""
        raise NotImplementedError("SchemaCache.clear() — Phase 2")
