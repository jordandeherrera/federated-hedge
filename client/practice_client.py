"""
client/practice_client.py — Client library for MEL practices to interact with
the federated-hedge aggregation server.

Usage:
    from client.practice_client import PracticeClient
    from core.ontology import OntologySnapshot

    client = PracticeClient(
        server_url="https://federated-hedge.example.com",
        practice_id="practice-001",
        api_key="secret",
    )

    # Pull latest global ontology
    global_ontology = client.pull_global_ontology()

    # After local learning, submit your improvements
    client.compute_and_submit_delta(local_snapshot, n_encounters=500)

    # Merge global improvements into local
    merged = client.merge_global_into_local(global_ontology, local_snapshot)
"""

from __future__ import annotations

import logging
from typing import Optional

import requests

from core.federated_avg import apply_differential_privacy, compute_delta
from core.ontology import LLRWeight, OntologySnapshot, WeightDelta

logger = logging.getLogger(__name__)


class PracticeClient:
    def __init__(
        self,
        server_url: str,
        practice_id: str,
        api_key: str,
        epsilon: float = 1.0,
        dp_delta: float = 1e-5,
        timeout: int = 30,
    ):
        self.server_url = server_url.rstrip("/")
        self.practice_id = practice_id
        self.api_key = api_key
        self.epsilon = epsilon
        self.dp_delta = dp_delta
        self.timeout = timeout
        self._cached_global: Optional[OntologySnapshot] = None

    # ── Pull ──────────────────────────────────────────────────────────────────

    def pull_global_ontology(self) -> OntologySnapshot:
        """Fetch the latest global ontology from the aggregation server."""
        resp = requests.get(
            f"{self.server_url}/global-ontology",
            timeout=self.timeout,
        )
        resp.raise_for_status()
        snapshot = OntologySnapshot.model_validate(resp.json())
        self._cached_global = snapshot
        logger.info("Pulled global ontology v%d", snapshot.version)
        return snapshot

    def pull_diff(self, since_version: int) -> dict:
        """Fetch only weights that changed since a given version."""
        resp = requests.get(
            f"{self.server_url}/global-ontology/diff",
            params={"since_version": since_version},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    # ── Submit ────────────────────────────────────────────────────────────────

    def compute_and_submit_delta(
        self,
        local_snapshot: OntologySnapshot,
        n_encounters: int,
        global_baseline: Optional[OntologySnapshot] = None,
        apply_dp: bool = True,
    ) -> dict:
        """
        Compute the delta between local and global, apply DP noise, and submit.

        If global_baseline is not provided, fetches from server first.
        Returns the server's response dict.
        """
        if global_baseline is None:
            global_baseline = self._cached_global or self.pull_global_ontology()

        delta = compute_delta(local_snapshot, global_baseline, self.practice_id, n_encounters)

        if apply_dp:
            delta = apply_differential_privacy(delta, epsilon=self.epsilon, dp_delta=self.dp_delta)
            logger.info(
                "Applied DP noise (ε=%.2f δ=%.1e) to %d weight entries",
                self.epsilon,
                self.dp_delta,
                len(delta.entries),
            )

        payload = {
            "credentials": {
                "practice_id": self.practice_id,
                "api_key": self.api_key,
            },
            "delta": delta.model_dump(mode="json"),
        }

        resp = requests.post(
            f"{self.server_url}/submit-delta",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        result = resp.json()
        logger.info(
            "Submitted delta: %d entries, server response: %s",
            len(delta.entries),
            result.get("message", ""),
        )
        return result

    # ── Merge ─────────────────────────────────────────────────────────────────

    def merge_global_into_local(
        self,
        global_snapshot: OntologySnapshot,
        local_snapshot: OntologySnapshot,
        local_weight: float = 0.3,
    ) -> OntologySnapshot:
        """
        Merge global ontology improvements into the local snapshot.

        Strategy: for each weight pair, blend global and local using a weighted average.
        Local specializations are preserved — the local snapshot keeps its edge
        for conditions it sees frequently.

        local_weight: how much to trust local weights vs global (default 0.3 = slight global bias)
        """
        global_weight = 1.0 - local_weight
        merged_weights = dict(local_snapshot.weights)

        for key, global_w in global_snapshot.weights.items():
            local_w = local_snapshot.weights.get(key)

            if local_w is None:
                # New weight from global — adopt it
                merged_weights[key] = global_w
            else:
                # Blend: preserve local specialization, absorb global signal
                blended_pos = local_weight * local_w.llr_pos + global_weight * global_w.llr_pos
                blended_neg = local_weight * local_w.llr_neg + global_weight * global_w.llr_neg
                merged_weights[key] = LLRWeight(
                    hypothesis_id=local_w.hypothesis_id,
                    evidence_id=local_w.evidence_id,
                    llr_pos=blended_pos,
                    llr_neg=blended_neg,
                    version=max(local_w.version, global_w.version),
                    source_practice_count=max(local_w.source_practice_count, global_w.source_practice_count),
                )

        # Merge concepts: add new global concepts not in local
        merged_concepts = dict(local_snapshot.concepts)
        for cid, concept in global_snapshot.concepts.items():
            if cid not in merged_concepts:
                merged_concepts[cid] = concept

        return OntologySnapshot(
            version=global_snapshot.version,
            concepts=merged_concepts,
            weights=merged_weights,
        )
