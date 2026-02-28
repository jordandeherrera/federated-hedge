"""
core/ontology.py — Shared ontology schema for federated-hedge.

Defines the Pydantic models that represent:
  - Concept: a hypothesis (diagnosis) or evidence type (symptom, test, finding)
  - LLRWeight: the Bayesian log-likelihood ratio weight linking evidence → hypothesis
  - OntologySnapshot: a fully serializable point-in-time view of the ontology
  - WeightDelta: the diff between a local ontology and the global baseline (what gets shared)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Concept(BaseModel):
    """A hypothesis (diagnosis) or evidence type (symptom, test, finding)."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    concept_type: Literal["hypothesis", "evidence"] = "hypothesis"
    domain: str = "general"
    description: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = ConfigDict(frozen=True)


class LLRWeight(BaseModel):
    """
    Log-likelihood ratio weight encoding how evidence_id affects hypothesis_id.

    llr_pos: LLR when evidence IS present  (positive finding)
    llr_neg: LLR when evidence is ABSENT   (negative finding)
    """

    hypothesis_id: str
    evidence_id: str
    llr_pos: float
    llr_neg: float
    version: int = 1
    source_practice_count: int = 1  # how many practices contributed to this weight

    model_config = ConfigDict(frozen=True)


class OntologySnapshot(BaseModel):
    """Full serializable ontology at a point in time."""

    version: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    concepts: Dict[str, Concept] = Field(default_factory=dict)
    # key: "hypothesis_id::evidence_id"
    weights: Dict[str, LLRWeight] = Field(default_factory=dict)

    @staticmethod
    def weight_key(hypothesis_id: str, evidence_id: str) -> str:
        return f"{hypothesis_id}::{evidence_id}"

    def add_concept(self, concept: Concept) -> "OntologySnapshot":
        concepts = dict(self.concepts)
        concepts[concept.id] = concept
        return self.model_copy(update={"concepts": concepts})

    def set_weight(self, weight: LLRWeight) -> "OntologySnapshot":
        weights = dict(self.weights)
        key = self.weight_key(weight.hypothesis_id, weight.evidence_id)
        weights[key] = weight
        return self.model_copy(update={"weights": weights})

    def get_weight(self, hypothesis_id: str, evidence_id: str) -> Optional[LLRWeight]:
        return self.weights.get(self.weight_key(hypothesis_id, evidence_id))


class WeightDeltaEntry(BaseModel):
    """Delta for a single (hypothesis, evidence) pair."""

    hypothesis_id: str
    evidence_id: str
    delta_llr_pos: float  # local_llr_pos - global_llr_pos
    delta_llr_neg: float  # local_llr_neg - global_llr_neg


class WeightDelta(BaseModel):
    """
    The diff between a local ontology and the global baseline.
    This is the unit of federation — shared without exposing raw patient data.
    """

    practice_id: str
    n_encounters: int  # used for weighted averaging
    base_version: int  # global ontology version this delta is relative to
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    entries: List[WeightDeltaEntry] = Field(default_factory=list)
    # DP metadata
    epsilon: float = 1.0
    delta_dp: float = 1e-5
    dp_applied: bool = False
