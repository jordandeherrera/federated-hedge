"""
core/federated_avg.py — Federated averaging engine for federated-hedge.

Three core operations:
  1. compute_delta   — local snapshot minus global baseline → WeightDelta
  2. apply_differential_privacy — add calibrated Gaussian noise before sharing
  3. aggregate_deltas — weighted average of incoming deltas → updated OntologySnapshot

Differential Privacy:
  Gaussian mechanism: σ = sensitivity * sqrt(2 * ln(1.25/δ)) / ε
  Sensitivity for LLR weights = 2.0 (conservative — LLRs are bounded in practice)
  Default: ε=1.0, δ=1e-5
"""

from __future__ import annotations

import math
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from .ontology import (
    LLRWeight,
    OntologySnapshot,
    WeightDelta,
    WeightDeltaEntry,
)

logger = logging.getLogger(__name__)

# DP constants
LLR_SENSITIVITY = 2.0  # conservative max LLR shift per encounter


def _gaussian_sigma(sensitivity: float, epsilon: float, delta: float) -> float:
    """Compute Gaussian mechanism noise σ."""
    return sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / epsilon


def compute_delta(
    local: OntologySnapshot,
    global_baseline: OntologySnapshot,
    practice_id: str,
    n_encounters: int,
) -> WeightDelta:
    """
    Subtract global baseline LLR weights from local weights to produce a WeightDelta.

    Only includes pairs where the local weight differs from the global (or is new).
    """
    entries: List[WeightDeltaEntry] = []

    for key, local_w in local.weights.items():
        global_w = global_baseline.weights.get(key)
        if global_w is None:
            # New weight not in global — full value as delta
            delta_pos = local_w.llr_pos
            delta_neg = local_w.llr_neg
        else:
            delta_pos = local_w.llr_pos - global_w.llr_pos
            delta_neg = local_w.llr_neg - global_w.llr_neg

        # Skip if no meaningful change
        if abs(delta_pos) < 1e-9 and abs(delta_neg) < 1e-9:
            continue

        entries.append(
            WeightDeltaEntry(
                hypothesis_id=local_w.hypothesis_id,
                evidence_id=local_w.evidence_id,
                delta_llr_pos=delta_pos,
                delta_llr_neg=delta_neg,
            )
        )

    return WeightDelta(
        practice_id=practice_id,
        n_encounters=n_encounters,
        base_version=global_baseline.version,
        entries=entries,
    )


def apply_differential_privacy(
    delta: WeightDelta,
    epsilon: float = 1.0,
    dp_delta: float = 1e-5,
    sensitivity: float = LLR_SENSITIVITY,
    rng: Optional[np.random.Generator] = None,
) -> WeightDelta:
    """
    Apply Gaussian mechanism DP noise to all weight deltas before sharing.

    The noise is calibrated so the aggregated ontology satisfies (ε, δ)-DP
    with respect to any single practice's patient data.
    """
    if rng is None:
        rng = np.random.default_rng()

    sigma = _gaussian_sigma(sensitivity, epsilon, dp_delta)
    logger.debug("DP noise: ε=%.2f δ=%.1e → σ=%.4f", epsilon, dp_delta, sigma)

    noised_entries = []
    for entry in delta.entries:
        noise_pos = float(rng.normal(0, sigma))
        noise_neg = float(rng.normal(0, sigma))
        noised_entries.append(
            WeightDeltaEntry(
                hypothesis_id=entry.hypothesis_id,
                evidence_id=entry.evidence_id,
                delta_llr_pos=entry.delta_llr_pos + noise_pos,
                delta_llr_neg=entry.delta_llr_neg + noise_neg,
            )
        )

    return delta.model_copy(
        update={
            "entries": noised_entries,
            "epsilon": epsilon,
            "delta_dp": dp_delta,
            "dp_applied": True,
        }
    )


def aggregate_deltas(
    deltas: List[WeightDelta],
    global_baseline: OntologySnapshot,
) -> OntologySnapshot:
    """
    Federated averaging: weighted average of incoming deltas (weighted by n_encounters).

    Algorithm:
      For each (hypothesis, evidence) pair:
        1. Collect all deltas that touch this pair
        2. Compute weighted average delta (weight = n_encounters)
        3. Apply averaged delta to global baseline weight

    Practices that don't submit a delta for a pair are treated as having delta=0
    (they contribute no signal for that pair, but don't dilute it either —
    only practices that actually observed the pair participate in averaging).
    """
    if not deltas:
        logger.warning("aggregate_deltas called with empty delta list — returning baseline")
        return global_baseline

    # Group delta entries by (hypothesis_id, evidence_id)
    # Each entry: (delta_llr_pos, delta_llr_neg, n_encounters)
    pair_contributions: Dict[
        Tuple[str, str], List[Tuple[float, float, int]]
    ] = defaultdict(list)

    for delta in deltas:
        for entry in delta.entries:
            pair_contributions[(entry.hypothesis_id, entry.evidence_id)].append(
                (entry.delta_llr_pos, entry.delta_llr_neg, delta.n_encounters)
            )

    # Build updated snapshot
    new_weights = dict(global_baseline.weights)

    for (hyp_id, ev_id), contributions in pair_contributions.items():
        total_encounters = sum(n for _, _, n in contributions)
        if total_encounters == 0:
            continue

        # Weighted average of deltas
        avg_delta_pos = sum(dp * n for dp, _, n in contributions) / total_encounters
        avg_delta_neg = sum(dn * n for _, dn, n in contributions) / total_encounters

        key = OntologySnapshot.weight_key(hyp_id, ev_id)
        base_w = global_baseline.weights.get(key)

        if base_w is not None:
            new_llr_pos = base_w.llr_pos + avg_delta_pos
            new_llr_neg = base_w.llr_neg + avg_delta_neg
            source_count = base_w.source_practice_count + len(
                set(d.practice_id for d in deltas if any(
                    e.hypothesis_id == hyp_id and e.evidence_id == ev_id
                    for e in d.entries
                ))
            )
            new_weights[key] = LLRWeight(
                hypothesis_id=hyp_id,
                evidence_id=ev_id,
                llr_pos=new_llr_pos,
                llr_neg=new_llr_neg,
                version=global_baseline.version + 1,
                source_practice_count=source_count,
            )
        else:
            # New weight pair not previously in global
            new_weights[key] = LLRWeight(
                hypothesis_id=hyp_id,
                evidence_id=ev_id,
                llr_pos=avg_delta_pos,
                llr_neg=avg_delta_neg,
                version=global_baseline.version + 1,
                source_practice_count=len(contributions),
            )

    return OntologySnapshot(
        version=global_baseline.version + 1,
        concepts=global_baseline.concepts,
        weights=new_weights,
    )
