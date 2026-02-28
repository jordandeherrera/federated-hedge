"""Tests for core/ontology.py"""

import pytest
from core.ontology import Concept, LLRWeight, OntologySnapshot, WeightDelta, WeightDeltaEntry


def make_snapshot(version: int = 1) -> OntologySnapshot:
    snap = OntologySnapshot(version=version)
    snap = snap.add_concept(Concept(id="hyp-1", name="Hyp One", concept_type="hypothesis"))
    snap = snap.add_concept(Concept(id="ev-1", name="Evidence One", concept_type="evidence"))
    snap = snap.set_weight(LLRWeight(hypothesis_id="hyp-1", evidence_id="ev-1", llr_pos=1.5, llr_neg=-0.5))
    return snap


def test_concept_creation():
    c = Concept(id="hyp-test", name="Test Diagnosis", concept_type="hypothesis", domain="cardiology")
    assert c.id == "hyp-test"
    assert c.concept_type == "hypothesis"
    assert c.domain == "cardiology"


def test_llr_weight_creation():
    w = LLRWeight(hypothesis_id="h1", evidence_id="e1", llr_pos=2.0, llr_neg=-1.0)
    assert w.llr_pos == 2.0
    assert w.llr_neg == -1.0
    assert w.version == 1
    assert w.source_practice_count == 1


def test_ontology_snapshot_add_concept():
    snap = OntologySnapshot(version=1)
    c = Concept(id="hyp-x", name="X", concept_type="hypothesis")
    snap2 = snap.add_concept(c)
    assert "hyp-x" in snap2.concepts
    assert "hyp-x" not in snap.concepts  # immutable


def test_ontology_snapshot_set_weight():
    snap = OntologySnapshot(version=1)
    w = LLRWeight(hypothesis_id="h1", evidence_id="e1", llr_pos=1.0, llr_neg=-0.5)
    snap2 = snap.set_weight(w)
    key = OntologySnapshot.weight_key("h1", "e1")
    assert key in snap2.weights
    assert key not in snap.weights


def test_ontology_get_weight():
    snap = make_snapshot()
    w = snap.get_weight("hyp-1", "ev-1")
    assert w is not None
    assert w.llr_pos == 1.5
    assert w.llr_neg == -0.5


def test_ontology_get_weight_missing():
    snap = make_snapshot()
    w = snap.get_weight("hyp-nonexistent", "ev-nonexistent")
    assert w is None


def test_weight_key_format():
    key = OntologySnapshot.weight_key("hyp-1", "ev-1")
    assert key == "hyp-1::ev-1"


def test_weight_delta_creation():
    entries = [
        WeightDeltaEntry(hypothesis_id="h1", evidence_id="e1", delta_llr_pos=0.3, delta_llr_neg=-0.1)
    ]
    delta = WeightDelta(practice_id="p1", n_encounters=500, base_version=1, entries=entries)
    assert delta.practice_id == "p1"
    assert delta.n_encounters == 500
    assert len(delta.entries) == 1
    assert not delta.dp_applied


def test_snapshot_serialization():
    snap = make_snapshot()
    json_str = snap.model_dump_json()
    snap2 = OntologySnapshot.model_validate_json(json_str)
    assert snap2.version == snap.version
    assert len(snap2.weights) == len(snap.weights)
    assert len(snap2.concepts) == len(snap.concepts)
