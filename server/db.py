"""
server/db.py — SQLite persistence layer for the aggregation server.

Tables:
  - ontology_versions: full OntologySnapshot JSON per version
  - pending_deltas: WeightDelta submissions awaiting next aggregation round
  - practice_keys: practice_id → api_key_hash for authentication
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import List, Optional

from core.ontology import OntologySnapshot, WeightDelta

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("federated_hedge.db")


class FederatedDB:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS ontology_versions (
                version     INTEGER PRIMARY KEY,
                snapshot    TEXT NOT NULL,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pending_deltas (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                practice_id TEXT NOT NULL,
                delta_json  TEXT NOT NULL,
                submitted_at TEXT NOT NULL,
                aggregated  INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS practice_keys (
                practice_id TEXT PRIMARY KEY,
                key_hash    TEXT NOT NULL,
                created_at  TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self.conn.commit()

    # ── Ontology ──────────────────────────────────────────────────────────────

    def save_snapshot(self, snapshot: OntologySnapshot):
        self.conn.execute(
            "INSERT OR REPLACE INTO ontology_versions (version, snapshot, created_at) VALUES (?, ?, ?)",
            (snapshot.version, snapshot.model_dump_json(), snapshot.created_at.isoformat()),
        )
        self.conn.commit()
        logger.info("Saved ontology version %d", snapshot.version)

    def load_snapshot(self, version: Optional[int] = None) -> Optional[OntologySnapshot]:
        if version is None:
            row = self.conn.execute(
                "SELECT snapshot FROM ontology_versions ORDER BY version DESC LIMIT 1"
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT snapshot FROM ontology_versions WHERE version = ?", (version,)
            ).fetchone()
        if row is None:
            return None
        return OntologySnapshot.model_validate_json(row["snapshot"])

    def list_versions(self) -> List[int]:
        rows = self.conn.execute(
            "SELECT version FROM ontology_versions ORDER BY version"
        ).fetchall()
        return [r["version"] for r in rows]

    def latest_version(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS v FROM ontology_versions"
        ).fetchone()
        return row["v"]

    # ── Deltas ────────────────────────────────────────────────────────────────

    def save_delta(self, delta: WeightDelta):
        self.conn.execute(
            "INSERT INTO pending_deltas (practice_id, delta_json, submitted_at) VALUES (?, ?, ?)",
            (delta.practice_id, delta.model_dump_json(), delta.submitted_at.isoformat()),
        )
        self.conn.commit()

    def load_pending_deltas(self) -> List[WeightDelta]:
        rows = self.conn.execute(
            "SELECT delta_json FROM pending_deltas WHERE aggregated = 0"
        ).fetchall()
        return [WeightDelta.model_validate_json(r["delta_json"]) for r in rows]

    def count_pending_deltas(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS c FROM pending_deltas WHERE aggregated = 0"
        ).fetchone()
        return row["c"]

    def mark_deltas_aggregated(self):
        self.conn.execute("UPDATE pending_deltas SET aggregated = 1 WHERE aggregated = 0")
        self.conn.commit()

    # ── Auth ──────────────────────────────────────────────────────────────────

    def register_practice(self, practice_id: str, api_key: str):
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        self.conn.execute(
            "INSERT OR REPLACE INTO practice_keys (practice_id, key_hash) VALUES (?, ?)",
            (practice_id, key_hash),
        )
        self.conn.commit()

    def authenticate(self, practice_id: str, api_key: str) -> bool:
        row = self.conn.execute(
            "SELECT key_hash FROM practice_keys WHERE practice_id = ?", (practice_id,)
        ).fetchone()
        if row is None:
            return False
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        return key_hash == row["key_hash"]

    def close(self):
        self.conn.close()
