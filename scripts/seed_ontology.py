"""
scripts/seed_ontology.py — Bootstrap the global ontology from MEL's existing schema.

Loads SQL migration files from ~/patient-talk-summary/packages/backend/src/db/migrations/
and extracts concept definitions and initial LLR weights.

Usage:
    python scripts/seed_ontology.py [--migrations-dir PATH] [--db-path PATH]
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.ontology import Concept, LLRWeight, OntologySnapshot
from server.db import FederatedDB

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_MIGRATIONS_DIR = Path.home() / "patient-talk-summary/packages/backend/src/db/migrations"
DEFAULT_DB_PATH = Path("federated_hedge.db")


def extract_concepts_from_sql(sql_content: str) -> list[Concept]:
    """
    Heuristically extract concept-like rows from INSERT statements.
    Looks for tables named: diagnoses, hypotheses, evidence_types, symptoms, findings.
    """
    concepts = []

    # Match INSERT INTO <table> ... VALUES rows
    pattern = re.compile(
        r"INSERT INTO\s+(?P<table>\w+)\s*\((?P<cols>[^)]+)\)\s*VALUES\s*(?P<values_block>[^;]+);",
        re.IGNORECASE | re.DOTALL,
    )

    concept_tables = {"diagnoses", "hypotheses", "evidence_types", "symptoms", "findings", "conditions"}

    for match in pattern.finditer(sql_content):
        table = match.group("table").lower()
        if table not in concept_tables:
            continue

        cols = [c.strip().strip("`'\"") for c in match.group("cols").split(",")]
        values_block = match.group("values_block")

        # Extract individual value tuples
        row_pattern = re.compile(r"\(([^)]+)\)")
        for row_match in row_pattern.finditer(values_block):
            raw_values = [v.strip().strip("'\"") for v in row_match.group(1).split(",")]
            if len(raw_values) != len(cols):
                continue

            row = dict(zip(cols, raw_values))
            concept_id = row.get("id") or row.get("uuid") or row.get("code")
            name = row.get("name") or row.get("label") or row.get("description")

            if not concept_id or not name:
                continue

            concept_type = "hypothesis" if table in {"diagnoses", "hypotheses", "conditions"} else "evidence"
            domain = row.get("domain") or row.get("category") or "general"

            concepts.append(
                Concept(id=concept_id, name=name, concept_type=concept_type, domain=domain)
            )

    return concepts


def extract_weights_from_sql(sql_content: str) -> list[LLRWeight]:
    """
    Extract LLR weights from INSERT statements.
    Looks for tables named: llr_weights, hypothesis_evidence, evidence_weights.
    """
    weights = []

    pattern = re.compile(
        r"INSERT INTO\s+(?P<table>\w+)\s*\((?P<cols>[^)]+)\)\s*VALUES\s*(?P<values_block>[^;]+);",
        re.IGNORECASE | re.DOTALL,
    )

    weight_tables = {"llr_weights", "hypothesis_evidence", "evidence_weights", "bayes_weights"}

    for match in pattern.finditer(sql_content):
        table = match.group("table").lower()
        if table not in weight_tables:
            continue

        cols = [c.strip().strip("`'\"") for c in match.group("cols").split(",")]
        values_block = match.group("values_block")

        row_pattern = re.compile(r"\(([^)]+)\)")
        for row_match in row_pattern.finditer(values_block):
            raw_values = [v.strip().strip("'\"") for v in row_match.group(1).split(",")]
            if len(raw_values) != len(cols):
                continue

            row = dict(zip(cols, raw_values))

            hyp_id = row.get("hypothesis_id") or row.get("diagnosis_id") or row.get("condition_id")
            ev_id = row.get("evidence_id") or row.get("symptom_id") or row.get("finding_id")
            llr_pos = row.get("llr_pos") or row.get("lr_pos") or row.get("positive_lr")
            llr_neg = row.get("llr_neg") or row.get("lr_neg") or row.get("negative_lr")

            if not all([hyp_id, ev_id, llr_pos, llr_neg]):
                continue

            try:
                weights.append(
                    LLRWeight(
                        hypothesis_id=hyp_id,
                        evidence_id=ev_id,
                        llr_pos=float(llr_pos),
                        llr_neg=float(llr_neg),
                    )
                )
            except (ValueError, TypeError):
                continue

    return weights


def seed_from_migrations(migrations_dir: Path, db_path: Path):
    logger.info("Loading migrations from: %s", migrations_dir)

    if not migrations_dir.exists():
        logger.warning("Migrations dir not found: %s — seeding with demo data", migrations_dir)
        _seed_demo(db_path)
        return

    sql_files = sorted(migrations_dir.glob("*.sql"))
    if not sql_files:
        logger.warning("No SQL files found in %s — seeding with demo data", migrations_dir)
        _seed_demo(db_path)
        return

    all_concepts = []
    all_weights = []

    for sql_file in sql_files:
        logger.info("Processing: %s", sql_file.name)
        content = sql_file.read_text(encoding="utf-8", errors="ignore")
        all_concepts.extend(extract_concepts_from_sql(content))
        all_weights.extend(extract_weights_from_sql(content))

    logger.info("Extracted %d concepts, %d weights", len(all_concepts), len(all_weights))

    snapshot = OntologySnapshot(version=1)
    for c in all_concepts:
        snapshot = snapshot.add_concept(c)
    for w in all_weights:
        snapshot = snapshot.set_weight(w)

    db = FederatedDB(db_path)
    db.save_snapshot(snapshot)
    logger.info("Seeded global ontology v1 with %d concepts, %d weights", len(all_concepts), len(all_weights))


def _seed_demo(db_path: Path):
    """Seed a minimal demo ontology for simulation use."""
    from core.ontology import Concept, LLRWeight, OntologySnapshot

    concepts = [
        Concept(id="hyp-pneumonia", name="Pneumonia", concept_type="hypothesis", domain="pulmonology"),
        Concept(id="hyp-flu", name="Influenza", concept_type="hypothesis", domain="infectious"),
        Concept(id="hyp-covid", name="COVID-19", concept_type="hypothesis", domain="infectious"),
        Concept(id="ev-fever", name="Fever", concept_type="evidence", domain="vital"),
        Concept(id="ev-cough", name="Cough", concept_type="evidence", domain="respiratory"),
        Concept(id="ev-dyspnea", name="Dyspnea", concept_type="evidence", domain="respiratory"),
        Concept(id="ev-anosmia", name="Anosmia", concept_type="evidence", domain="neurological"),
        Concept(id="ev-xray-infiltrate", name="CXR Infiltrate", concept_type="evidence", domain="radiology"),
    ]

    weights = [
        LLRWeight(hypothesis_id="hyp-pneumonia", evidence_id="ev-fever", llr_pos=1.2, llr_neg=-0.5),
        LLRWeight(hypothesis_id="hyp-pneumonia", evidence_id="ev-cough", llr_pos=1.0, llr_neg=-0.8),
        LLRWeight(hypothesis_id="hyp-pneumonia", evidence_id="ev-dyspnea", llr_pos=1.5, llr_neg=-0.3),
        LLRWeight(hypothesis_id="hyp-pneumonia", evidence_id="ev-xray-infiltrate", llr_pos=2.5, llr_neg=-1.2),
        LLRWeight(hypothesis_id="hyp-flu", evidence_id="ev-fever", llr_pos=1.8, llr_neg=-0.9),
        LLRWeight(hypothesis_id="hyp-flu", evidence_id="ev-cough", llr_pos=1.3, llr_neg=-0.6),
        LLRWeight(hypothesis_id="hyp-flu", evidence_id="ev-dyspnea", llr_pos=0.7, llr_neg=-0.2),
        LLRWeight(hypothesis_id="hyp-covid", evidence_id="ev-fever", llr_pos=1.4, llr_neg=-0.7),
        LLRWeight(hypothesis_id="hyp-covid", evidence_id="ev-cough", llr_pos=1.1, llr_neg=-0.5),
        LLRWeight(hypothesis_id="hyp-covid", evidence_id="ev-anosmia", llr_pos=3.0, llr_neg=-0.5),
        LLRWeight(hypothesis_id="hyp-covid", evidence_id="ev-dyspnea", llr_pos=1.3, llr_neg=-0.4),
    ]

    snapshot = OntologySnapshot(version=1)
    for c in concepts:
        snapshot = snapshot.add_concept(c)
    for w in weights:
        snapshot = snapshot.set_weight(w)

    db = FederatedDB(db_path)
    db.save_snapshot(snapshot)
    logger.info("Seeded demo ontology v1: %d concepts, %d weights", len(concepts), len(weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed federated-hedge global ontology")
    parser.add_argument("--migrations-dir", type=Path, default=DEFAULT_MIGRATIONS_DIR)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()
    seed_from_migrations(args.migrations_dir, args.db_path)
