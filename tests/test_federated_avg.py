"""Tests for core/federated_avg.py"""

import math
import pytest
import numpy as np

from core.ontology import Concept, LLRWeight, OntologySnapshot, WeightDelta, WeightDeltaEntry
from core.federated_avg import (
    aggregate_deltas,
    apply_differential_privacy,
    compute_delta,
    _gaussian_sigma,
    LLR_SENSITIVITY,
)


def make_baseline() -> OntologySnapshot:
    snap = OntologySnapshot(version=1)
    snap = snap.add_concept(Concept(id="hyp-1", name="H1", concept_type="hypothesis"))
    snap = snap.add_concept(Concept(id="ev-1", name="E1", concept_type="evidence"))
    snap = snap.add_concept(Concept(id="ev-2", name="E2", concept_type="evidence"))
    snap = snap.set_weight(LLRWeight(hypothesis_id="hyp-1", evidence_id="ev-1", llr_pos=1.0, llr_neg=-0.5))
    snap = snap.set_weight(LLRWeight(hypothesis_id="hyp-1", evidence_id="ev-2", llr_pos=0.8, llr_neg=-0.3))
    return snap


def make_local(llr_pos_1: float = 1.5, llr_neg_1: float = -0.7) -> OntologySnapshot:
    snap = make_baseline()
    snap = snap.set_weight(
        LLRWeight(hypothesis_id="hyp-1", evidence_id="ev-1", llr_pos=llr_pos_1, llr_neg=llr_neg_1)
    )
    return snap


# ── compute_delta ─────────────────────────────────────────────────────────────

def test_compute_delta_basic():
    baseline = make_baseline()
    local = make_local(llr_pos_1=1.5, llr_neg_1=-0.7)
    delta = compute_delta(local, baseline, "p1", 500)

    assert delta.practice_id == "p1"
    assert delta.n_encounters == 500
    assert delta.base_version == 1

    # Only ev-1 changed
    assert len(delta.entries) == 1
    entry = delta.entries[0]
    assert entry.hypothesis_id == "hyp-1"
    assert entry.evidence_id == "ev-1"
    assert abs(entry.delta_llr_pos - 0.5) < 1e-9
    assert abs(entry.delta_llr_neg - (-0.2)) < 1e-9


def test_compute_delta_no_changes():
    baseline = make_baseline()
    # local == baseline
    delta = compute_delta(baseline, baseline, "p1", 100)
    assert len(delta.entries) == 0


def test_compute_delta_new_weight():
    baseline = make_baseline()
    local = baseline.set_weight(
        LLRWeight(hypothesis_id="hyp-1", evidence_id="ev-new", llr_pos=2.0, llr_neg=-0.5)
    )
    delta = compute_delta(local, baseline, "p1", 100)
    keys = [(e.hypothesis_id, e.evidence_id) for e in delta.entries]
    assert ("hyp-1", "ev-new") in keys


# ── apply_differential_privacy ────────────────────────────────────────────────

def test_gaussian_sigma():
    sigma = _gaussian_sigma(LLR_SENSITIVITY, epsilon=1.0, delta=1e-5)
    expected = LLR_SENSITIVITY * math.sqrt(2 * math.log(1.25 / 1e-5)) / 1.0
    assert abs(sigma - expected) < 1e-9


def test_apply_dp_marks_applied():
    baseline = make_baseline()
    local = make_local()
    delta = compute_delta(local, baseline, "p1", 500)
    dp_delta = apply_differential_privacy(delta, epsilon=1.0, rng=np.random.default_rng(0))
    assert dp_delta.dp_applied
    assert dp_delta.epsilon == 1.0


def test_apply_dp_adds_noise():
    baseline = make_baseline()
    local = make_local()
    delta = compute_delta(local, baseline, "p1", 500)

    rng = np.random.default_rng(42)
    dp_delta = apply_differential_privacy(delta, epsilon=1.0, rng=rng)

    # The noised entry should differ from the original (with overwhelming probability)
    orig_entry = delta.entries[0]
    noised_entry = dp_delta.entries[0]
    assert noised_entry.delta_llr_pos != orig_entry.delta_llr_pos or \
           noised_entry.delta_llr_neg != orig_entry.delta_llr_neg


def test_apply_dp_preserves_structure():
    baseline = make_baseline()
    local = make_local()
    delta = compute_delta(local, baseline, "p1", 500)
    dp_delta = apply_differential_privacy(delta, rng=np.random.default_rng(0))
    assert len(dp_delta.entries) == len(delta.entries)
    assert dp_delta.practice_id == delta.practice_id
    assert dp_delta.n_encounters == delta.n_encounters


# ── aggregate_deltas ──────────────────────────────────────────────────────────

def test_aggregate_deltas_basic():
    baseline = make_baseline()

    # Two practices, same direction update
    local1 = make_local(llr_pos_1=1.4, llr_neg_1=-0.6)  # delta: +0.4, -0.1
    local2 = make_local(llr_pos_1=1.6, llr_neg_1=-0.8)  # delta: +0.6, -0.3

    d1 = compute_delta(local1, baseline, "p1", n_encounters=1000)
    d2 = compute_delta(local2, baseline, "p2", n_encounters=1000)

    new_global = aggregate_deltas([d1, d2], baseline)

    assert new_global.version == 2

    key = OntologySnapshot.weight_key("hyp-1", "ev-1")
    w = new_global.weights[key]

    # Weighted average: both have 1000 encounters, so simple mean
    # delta_pos = (0.4 + 0.6) / 2 = 0.5 → new llr_pos = 1.0 + 0.5 = 1.5
    # delta_neg = (-0.1 + -0.3) / 2 = -0.2 → new llr_neg = -0.5 + -0.2 = -0.7
    assert abs(w.llr_pos - 1.5) < 1e-6
    assert abs(w.llr_neg - -0.7) < 1e-6


def test_aggregate_deltas_weighted():
    baseline = make_baseline()

    local1 = make_local(llr_pos_1=2.0, llr_neg_1=-0.5)  # delta: +1.0
    local2 = make_local(llr_pos_1=1.2, llr_neg_1=-0.5)  # delta: +0.2

    d1 = compute_delta(local1, baseline, "p1", n_encounters=900)  # 90%
    d2 = compute_delta(local2, baseline, "p2", n_encounters=100)  # 10%

    new_global = aggregate_deltas([d1, d2], baseline)
    key = OntologySnapshot.weight_key("hyp-1", "ev-1")
    w = new_global.weights[key]

    # Weighted avg delta: (1.0 * 900 + 0.2 * 100) / 1000 = 0.92
    # new llr_pos = 1.0 + 0.92 = 1.92
    assert abs(w.llr_pos - 1.92) < 1e-6


def test_aggregate_empty_deltas():
    baseline = make_baseline()
    result = aggregate_deltas([], baseline)
    assert result.version == baseline.version


def test_aggregate_preserves_untouched_weights():
    baseline = make_baseline()
    # Only update ev-1, leave ev-2 alone
    local = make_local(llr_pos_1=1.5, llr_neg_1=-0.7)
    delta = compute_delta(local, baseline, "p1", 500)
    new_global = aggregate_deltas([delta], baseline)

    # ev-2 should be unchanged
    key2 = OntologySnapshot.weight_key("hyp-1", "ev-2")
    assert abs(new_global.weights[key2].llr_pos - 0.8) < 1e-9
    assert abs(new_global.weights[key2].llr_neg - -0.3) < 1e-9


def test_aggregate_increments_version():
    baseline = make_baseline()
    local = make_local()
    delta = compute_delta(local, baseline, "p1", 100)
    new_global = aggregate_deltas([delta], baseline)
    assert new_global.version == baseline.version + 1


def test_full_federation_loop():
    """Integration test: baseline → local learning → delta → aggregate → improvement."""
    baseline = make_baseline()

    # Ground truth: llr_pos should be ~1.5 for hyp-1::ev-1
    # Practices all converge toward 1.5 from different starting points
    locals_and_encounters = [
        (make_local(1.4, -0.6), 500),
        (make_local(1.6, -0.7), 800),
        (make_local(1.5, -0.65), 300),
    ]

    deltas = [
        compute_delta(local, baseline, f"p{i}", n)
        for i, (local, n) in enumerate(locals_and_encounters)
    ]

    new_global = aggregate_deltas(deltas, baseline)

    key = OntologySnapshot.weight_key("hyp-1", "ev-1")
    new_w = new_global.weights[key]
    base_w = baseline.weights[key]

    # Should have moved closer to ~1.5
    total = sum(n for _, n in locals_and_encounters)
    expected_pos = sum(local.weights[key].llr_pos * n for local, n in locals_and_encounters) / total
    # The aggregated value should be baseline + weighted_avg_delta
    expected_final = base_w.llr_pos + (expected_pos - base_w.llr_pos)
    assert abs(new_w.llr_pos - expected_final) < 1e-5
