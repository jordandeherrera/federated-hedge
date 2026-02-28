"""
server/aggregation_server.py — FastAPI aggregation server for federated-hedge.

Endpoints:
  POST /submit-delta              — practice submits a WeightDelta
  GET  /global-ontology           — returns current global OntologySnapshot
  GET  /global-ontology/diff      — returns weights changed since version N
  POST /admin/trigger-aggregation — manually trigger federated averaging round
  POST /admin/register-practice   — register a practice with an API key (dev/admin)

Auto-aggregation: triggers when >= AUTO_AGGREGATE_THRESHOLD pending deltas exist.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import uvicorn
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Header, status
from pydantic import BaseModel

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.federated_avg import aggregate_deltas
from core.ontology import OntologySnapshot, WeightDelta
from server.db import FederatedDB

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

AUTO_AGGREGATE_THRESHOLD = int(os.getenv("AUTO_AGGREGATE_THRESHOLD", "3"))
DB_PATH = Path(os.getenv("DB_PATH", "federated_hedge.db"))

db: FederatedDB = None  # initialized in lifespan


@asynccontextmanager
async def lifespan(app: FastAPI):
    global db
    db = FederatedDB(DB_PATH)
    logger.info("DB initialized at %s", DB_PATH)

    # Seed empty ontology if none exists
    if db.latest_version() == 0:
        seed = OntologySnapshot(version=1)
        db.save_snapshot(seed)
        logger.info("Seeded empty global ontology v1")

    yield
    db.close()


app = FastAPI(
    title="federated-hedge aggregation server",
    description="Federated intelligence layer for the HEDGE Bayesian reasoning engine",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Auth ──────────────────────────────────────────────────────────────────────

class PracticeCredentials(BaseModel):
    practice_id: str
    api_key: str


def verify_practice(credentials: PracticeCredentials) -> str:
    if not db.authenticate(credentials.practice_id, credentials.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid practice_id or api_key",
        )
    return credentials.practice_id


# ── Request / Response models ─────────────────────────────────────────────────

class SubmitDeltaRequest(BaseModel):
    credentials: PracticeCredentials
    delta: WeightDelta


class SubmitDeltaResponse(BaseModel):
    accepted: bool
    pending_count: int
    auto_aggregation_triggered: bool = False
    message: str = ""


class DiffResponse(BaseModel):
    since_version: int
    current_version: int
    changed_weight_keys: List[str]
    weights: Dict[str, dict]


class RegisterPracticeRequest(BaseModel):
    practice_id: str
    api_key: str


# ── Aggregation helper ────────────────────────────────────────────────────────

def run_aggregation() -> OntologySnapshot:
    pending = db.load_pending_deltas()
    if not pending:
        logger.warning("run_aggregation called with no pending deltas")
        return db.load_snapshot()

    baseline = db.load_snapshot()
    new_snapshot = aggregate_deltas(pending, baseline)
    db.save_snapshot(new_snapshot)
    db.mark_deltas_aggregated()
    logger.info(
        "Aggregation complete: v%d → v%d (%d deltas)",
        baseline.version,
        new_snapshot.version,
        len(pending),
    )
    return new_snapshot


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/submit-delta", response_model=SubmitDeltaResponse)
async def submit_delta(request: SubmitDeltaRequest, background_tasks: BackgroundTasks):
    practice_id = verify_practice(request.credentials)

    # Overwrite practice_id from credentials (don't trust payload)
    delta = request.delta.model_copy(update={"practice_id": practice_id})
    db.save_delta(delta)

    pending_count = db.count_pending_deltas()
    triggered = False

    if pending_count >= AUTO_AGGREGATE_THRESHOLD:
        background_tasks.add_task(run_aggregation)
        triggered = True
        logger.info(
            "Auto-aggregation triggered (%d pending >= threshold %d)",
            pending_count,
            AUTO_AGGREGATE_THRESHOLD,
        )

    return SubmitDeltaResponse(
        accepted=True,
        pending_count=pending_count,
        auto_aggregation_triggered=triggered,
        message="Delta accepted. Aggregation triggered." if triggered else "Delta accepted.",
    )


@app.get("/global-ontology", response_model=OntologySnapshot)
async def get_global_ontology():
    snapshot = db.load_snapshot()
    if snapshot is None:
        raise HTTPException(status_code=404, detail="No ontology found")
    return snapshot


@app.get("/global-ontology/diff", response_model=DiffResponse)
async def get_ontology_diff(since_version: int = 0):
    current = db.load_snapshot()
    if current is None:
        raise HTTPException(status_code=404, detail="No ontology found")

    since = db.load_snapshot(since_version) if since_version > 0 else None

    if since is None:
        # Return everything
        changed_keys = list(current.weights.keys())
    else:
        changed_keys = [
            k
            for k, w in current.weights.items()
            if k not in since.weights
            or since.weights[k].llr_pos != w.llr_pos
            or since.weights[k].llr_neg != w.llr_neg
        ]

    return DiffResponse(
        since_version=since_version,
        current_version=current.version,
        changed_weight_keys=changed_keys,
        weights={k: current.weights[k].model_dump() for k in changed_keys},
    )


@app.post("/admin/trigger-aggregation")
async def trigger_aggregation(x_admin_key: str = Header(default="")):
    admin_key = os.getenv("ADMIN_KEY", "dev-admin-key")
    if x_admin_key != admin_key:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid admin key")

    pending_count = db.count_pending_deltas()
    if pending_count == 0:
        return {"aggregated": False, "message": "No pending deltas", "version": db.latest_version()}

    new_snapshot = run_aggregation()
    return {
        "aggregated": True,
        "new_version": new_snapshot.version,
        "deltas_processed": pending_count,
        "message": f"Aggregated {pending_count} deltas → v{new_snapshot.version}",
    }


@app.post("/admin/register-practice")
async def register_practice(
    request: RegisterPracticeRequest,
    x_admin_key: str = Header(default=""),
):
    admin_key = os.getenv("ADMIN_KEY", "dev-admin-key")
    if x_admin_key != admin_key:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid admin key")

    db.register_practice(request.practice_id, request.api_key)
    return {"registered": True, "practice_id": request.practice_id}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "latest_version": db.latest_version(),
        "pending_deltas": db.count_pending_deltas(),
    }


if __name__ == "__main__":
    uvicorn.run("server.aggregation_server:app", host="0.0.0.0", port=8000, reload=True)
