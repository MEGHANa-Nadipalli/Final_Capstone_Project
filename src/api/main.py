from __future__ import annotations

import os
import random
import time
from collections import defaultdict, deque
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from src.security.guardrails import sanitize_and_check_input

from src.mcp_agent.agent import SupplyChainAgent
from src.ml.llm_structured_classifier import DelayRiskAssessment, _heuristic_fallback
from src.observability.tracing import trace_span
from src.rag.sla_rag import SlaHybridRag

RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60"))
_client_hits: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(title="Supply Chain Risk Intelligence API", version="1.0.0")
_rag: SlaHybridRag | None = None
_agent: SupplyChainAgent | None = None


def _get_rag() -> SlaHybridRag:
    global _rag
    if _rag is None:
        _rag = SlaHybridRag()
    return _rag


def _get_agent() -> SupplyChainAgent:
    global _agent
    if _agent is None:
        _agent = SupplyChainAgent(session_id="api_session")
    return _agent


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    q = _client_hits[client_ip]
    while q and (now - q[0]) > RATE_LIMIT_WINDOW_SEC:
        q.popleft()
    if len(q) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")
    q.append(now)
    return await call_next(request)


def _generate_with_backoff_and_fallback(
    prompt: str, shipment_payload: dict[str, object]
) -> DelayRiskAssessment:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return _heuristic_fallback(shipment_payload)

    client = genai.Client()
    models = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
    base_delay = 0.5

    for model_name in models:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_json_schema=DelayRiskAssessment.model_json_schema(),
                    ),
                )
                return DelayRiskAssessment.model_validate_json(resp.text or "{}")
            except (RuntimeError, ValueError, OSError):
                sleep_sec = base_delay * (2**attempt) + random.uniform(0.0, 0.25)
                time.sleep(sleep_sec)

    return _heuristic_fallback(shipment_payload)


class RiskScoreRequest(BaseModel):
    shipment_id: str
    carrier: str
    transport_mode: str
    delay_reason_clean: str = "NONE"
    damage_flag: bool = False
    rolling_10_otif_pct: float = Field(default=85.0, ge=0.0, le=100.0)
    notes: str = ""


class RagQueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, ge=1, le=8)


class AgentStepRequest(BaseModel):
    question: str
    po_id: str | None = None
    reason: str = "Delay escalation"
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    approved: bool = False
    action_type: Literal["read_only", "propose_expedite"] = "read_only"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/risk/score")
def score_risk(req: RiskScoreRequest) -> dict[str, object]:
    guard = sanitize_and_check_input(req.notes)
    if not guard.allowed:
        raise HTTPException(status_code=400, detail={"blocked_reasons": guard.reasons})

    payload = req.model_dump()
    payload["notes"] = guard.cleaned_text
    with trace_span("api.risk.score", {"shipment_id": req.shipment_id}) as span:
        result = _generate_with_backoff_and_fallback(
            f"Assess delay risk for shipment: {payload}",
            payload,
        )
        return {"assessment": result.model_dump(), "latency_ms": span.duration_ms}


@app.post("/rag/query")
def query_rag(req: RagQueryRequest) -> dict[str, object]:
    guard = sanitize_and_check_input(req.question)
    if not guard.allowed:
        raise HTTPException(status_code=400, detail={"blocked_reasons": guard.reasons})

    with trace_span("api.rag.query", {"top_k": req.top_k}) as span:
        chunks = _get_rag().retrieve_and_rerank(guard.cleaned_text, top_k=req.top_k)
        return {"results": chunks, "latency_ms": span.duration_ms}


@app.post("/agent/step")
def agent_step(req: AgentStepRequest) -> dict[str, object]:
    guard = sanitize_and_check_input(req.question)
    if not guard.allowed:
        raise HTTPException(status_code=400, detail={"blocked_reasons": guard.reasons})

    agent = _get_agent()
    with trace_span(
        "api.agent.step", {"action_type": req.action_type, "approved": req.approved}
    ) as span:
        read_res = agent.ask_risk_and_sla(guard.cleaned_text, limit=5)
        action_res = None
        if req.action_type == "propose_expedite":
            if not req.po_id:
                raise HTTPException(
                    status_code=422, detail="po_id is required when action_type='propose_expedite'"
                )
            action_res = agent.execute_with_approval_gate(
                po_id=req.po_id,
                reason=req.reason,
                estimated_cost_usd=req.estimated_cost_usd,
                approver_fn=lambda _proposal: req.approved,
            )
        return {
            "read_result": read_res,
            "action_result": action_res,
            "latency_ms": span.duration_ms,
        }
