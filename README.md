# federated-hedge

**Federated intelligence layer for the HEDGE Bayesian reasoning engine.**

> *Share the lesson, not the experience.*

---

## What Is This?

HEDGE (Hypothesis-Evidence-Driven-Graph-Evaluation) is a Bayesian clinical reasoning engine powering MEL (Medical Error Limiter). Each MEL practice runs a local HEDGE instance that maintains:

- **Hypotheses** (diagnoses) with prior probabilities
- **Evidence types** (symptoms, tests, findings)
- **LLR weights** — log-likelihood ratios encoding how each piece of evidence shifts belief in each hypothesis
- **Patient threads** — longitudinal belief state per encounter

Over time, each practice accumulates outcome data that improves its local LLR weights. The binding constraint: this data is protected patient information (HIPAA). You can't just pool it.

**federated-hedge solves this** using federated learning: practices share only *weight deltas* — the difference between their locally-improved LLRs and the global baseline. A central aggregation server runs federated averaging. Every practice benefits from collective intelligence without exposing a single patient record.

The lesson propagates. The experience stays private.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     MEL Practice Network                        │
│                                                                 │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐        │
│  │  Practice A  │   │  Practice B  │   │  Practice C  │        │
│  │  (local      │   │  (local      │   │  (local      │        │
│  │   HEDGE)     │   │   HEDGE)     │   │   HEDGE)     │        │
│  └──────┬───────┘   └──────┬───────┘   └──────┬───────┘        │
│         │ WeightDelta       │ WeightDelta       │ WeightDelta   │
│         │ + DP noise        │ + DP noise        │ + DP noise    │
└─────────┼───────────────────┼───────────────────┼───────────────┘
          │                   │                   │
          └───────────────────▼───────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │  Aggregation       │
                    │  Server            │
                    │                   │
                    │  POST /submit-delta│
                    │  federated_avg()   │
                    │  SQLite store      │
                    │                   │
                    │  GET /global-      │
                    │      ontology      │
                    └─────────┬──────────┘
                              │ Updated OntologySnapshot
          ┌───────────────────▼───────────────────┐
          │         Practice pulls & merges        │
          │  local specialization preserved        │
          └────────────────────────────────────────┘
```

### Components

| Module | Purpose |
|--------|---------|
| `core/ontology.py` | Pydantic schemas: Concept, LLRWeight, OntologySnapshot, WeightDelta |
| `core/federated_avg.py` | compute_delta, apply_differential_privacy, aggregate_deltas |
| `server/aggregation_server.py` | FastAPI server — delta ingestion, global ontology, aggregation |
| `server/db.py` | SQLite persistence layer |
| `client/practice_client.py` | MEL client library — pull, submit, merge |
| `scripts/seed_ontology.py` | Bootstrap from MEL SQL migrations |
| `scripts/simulate_federation.py` | End-to-end simulation with 3 practices |

---

## Privacy Guarantees

federated-hedge uses the **Gaussian mechanism** for (ε, δ)-differential privacy:

```
σ = sensitivity × √(2 × ln(1.25/δ)) / ε
```

- **Sensitivity**: 2.0 (conservative bound on max LLR change per encounter)
- **Default**: ε=1.0, δ=1e-5
- **What this means**: Even if an adversary sees the submitted delta, they cannot distinguish whether any specific patient was included in the practice's dataset, with confidence ε/δ.

DP is applied *at the practice* before transmission. The aggregation server never sees raw weights — only noised deltas.

---

## Quick Start

### Install

```bash
cd federated-hedge
pip install -r requirements.txt
```

### Run the simulation

The fastest way to validate the architecture:

```bash
python scripts/simulate_federation.py
```

This spins up 3 simulated practices, runs the full federation loop, and prints a before/after weight comparison vs ground truth.

### Seed the global ontology (from MEL migrations)

```bash
python scripts/seed_ontology.py \
  --migrations-dir ~/patient-talk-summary/packages/backend/src/db/migrations/ \
  --db-path federated_hedge.db
```

If migrations aren't available, the script falls back to a demo clinical ontology (pneumonia, influenza, COVID-19).

### Run the aggregation server

```bash
uvicorn server.aggregation_server:app --host 0.0.0.0 --port 8000 --reload
```

Or via Docker:

```bash
docker-compose up
```

### Run tests

```bash
pytest tests/ -v
```

---

## MEL Practice Integration

```python
from client.practice_client import PracticeClient
from core.ontology import OntologySnapshot

# Initialize client for this practice
client = PracticeClient(
    server_url="https://federated-hedge.example.com",
    practice_id="practice-001",
    api_key="your-api-key",
    epsilon=1.0,       # DP privacy budget
    dp_delta=1e-5,     # DP delta parameter
)

# 1. Pull latest global ontology (e.g., at startup or daily)
global_ontology = client.pull_global_ontology()

# 2. Merge into local HEDGE instance (preserves local specializations)
#    local_snapshot = your practice's current OntologySnapshot
merged = client.merge_global_into_local(global_ontology, local_snapshot)
# → use merged as your updated local HEDGE ontology

# 3. After accumulating outcomes, submit your improvements
#    (DP noise applied automatically before transmission)
client.compute_and_submit_delta(
    local_snapshot=local_snapshot,
    n_encounters=500,  # how many encounters since last submission
)
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/submit-delta` | POST | Submit a WeightDelta (practice_id + api_key required) |
| `/global-ontology` | GET | Current global OntologySnapshot |
| `/global-ontology/diff?since_version=N` | GET | Only weights changed since version N |
| `/admin/trigger-aggregation` | POST | Manually trigger federated averaging |
| `/admin/register-practice` | POST | Register a new practice (admin only) |
| `/health` | GET | Server health + pending delta count |

Auto-aggregation triggers when ≥ N practices have submitted deltas (configurable via `AUTO_AGGREGATE_THRESHOLD`, default 3).

---

## Federated Averaging

The aggregation algorithm:

1. For each `(hypothesis, evidence)` pair with submitted deltas:
   - Collect contributions from all practices that updated this pair
   - Compute weighted average delta (weight = `n_encounters`)
   - Apply averaged delta to global baseline weight
2. Practices that didn't submit a delta for a pair don't dilute it — only practices with observed data participate in averaging for that pair
3. New weight pairs (observed at a practice but not in global) are added to the global ontology

This is analogous to FedAvg but operating on LLR weight space rather than neural network parameters.

---

## Philosophy

The federated architecture encodes a clinical epistemology:

- **Local expertise is real**: a rural clinic sees different presentations than an urban ICU. Local specialization should be preserved.
- **Collective signal is valuable**: rare conditions, edge cases, novel presentations — each practice sees them occasionally; together, practices see them reliably.
- **Patient privacy is non-negotiable**: the Gaussian DP mechanism ensures that delta sharing cannot leak individual patient information.
- **Trust is federated**: no central authority sees patient data. The aggregation server sees only noised weight deltas.

---

## License

MIT
