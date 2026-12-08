from dotenv import load_dotenv

load_dotenv()
"""
server.py — FastAPI Microservice for TerraCortex Neuro-Symbolic LangGraph Engine.
Exposes REST endpoints on port 8000 for Next.js frontend and scientific evaluation tools.
100% backward-compatible with CopilotAgentModal while exposing full Neuro-Symbolic CSP telemetry.
"""

import json
import logging
import os
import urllib.request
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.graph import ask_copilot_agent, run_diagnostics_pipeline
from app.llm_client import get_configured_model
from app.schemas import AblationMode

logger = logging.getLogger(__name__)

app = FastAPI(
    title="TerraCortex Neuro-Symbolic LangGraph Operations Engine",
    description="Multi-Agent Neuro-Symbolic CSP Diagnostic & Maintenance Dispatch Service for Heavy Mining Excavators",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DiagnoseRequest(BaseModel):
    unit_id: str = "EX-04"
    telemetry: Optional[Dict[str, Any]] = None
    unit_model: Optional[str] = None
    telemetry_observation: Optional[Dict[str, Any]] = None
    excavator_window: Optional[List[List[float]]] = None
    hydraulic_window: Optional[List[List[float]]] = None
    ablation_mode: AblationMode = "proposed"
    max_iterations: int = Field(default=3, ge=1, le=5)
    allow_offline_fallback: bool = False


class ChatRequest(BaseModel):
    unit_id: str = "EX-04"
    query: str
    context: Optional[Dict[str, Any]] = None


@app.get("/health")
def healthcheck():
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    model_name = get_configured_model()
    return {
        "status": "healthy",
        "service": "TerraCortex Neuro-Symbolic Multi-Agent CSP Engine",
        "version": "2.0.0",
        "llm_model": model_name,
        "llm_engine": f"Gemini Structured Output ({model_name})" if gemini_key else "API Key Missing (Requires GEMINI_API_KEY)",
        "active_graph_nodes": [
            "direct_llm",
            "ingest_telemetry",
            "diagnose_dtc",
            "check_sap_inventory",
            "synthesize_dispatch",
            "symbolic_constraint_verifier",
            "deterministic_failsafe",
            "post_hoc_audit",
        ],
    }


def _persist_verification_trace(state: Dict[str, Any]) -> bool:
    """
    Best-effort persistence of Neuro-Symbolic CSP audit log to Supabase
    `agent_verification_traces` when SUPABASE_URL & SUPABASE_ANON_KEY are configured.
    """
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = os.environ.get("SUPABASE_ANON_KEY", "").strip()
    if not url or not key:
        return False

    payload = {
        "unit_id": state.get("unit_id", "EX-04"),
        "unit_model": state.get("unit_model", "XCMG XE4000"),
        "ablation_mode": state.get("ablation_mode", "proposed"),
        "perception_source": state.get("perception_source", "legacy_scalar_adapter"),
        "telemetry_observation": state.get("telemetry_observation") or {},
        "candidate_decision": state.get("candidate_decision") or {},
        "csp_satisfied": bool(state.get("csp_satisfied", False)),
        "violated_constraints": state.get("violated_constraints") or {},
        "reflexion_history": state.get("reflexion_history") or [],
        "fail_safe_triggered": bool(state.get("fail_safe_triggered", False)),
        "llm_model": state.get("llm_model", ""),
        "llm_call_count": int(state.get("llm_call_count", 0)),
        "latency_ms": float(state.get("latency_ms", 0.0)),
    }
    req = urllib.request.Request(
        f"{url}/rest/v1/agent_verification_traces",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=2.0):
            return True
    except Exception as exc:
        logger.warning("Skipping agent_verification_traces persistence: %s", exc)
        return False


@app.post("/api/agent/diagnose")
def diagnose_excavator(req: DiagnoseRequest):
    try:
        state = run_diagnostics_pipeline(
            unit_id=req.unit_id,
            telemetry=req.telemetry,
            unit_model=req.unit_model,
            telemetry_observation=req.telemetry_observation,
            excavator_window=req.excavator_window,
            hydraulic_window=req.hydraulic_window,
            ablation_mode=req.ablation_mode,
            max_iterations=req.max_iterations,
            allow_offline_fallback=req.allow_offline_fallback,
        )
        trace_persisted = _persist_verification_trace(dict(state))
        return {
            # Legacy keys (100% backward-compatible with CopilotAgentModal.tsx)
            "success": True,
            "unit_id": state.get("unit_id"),
            "cmsi_score": state.get("cmsi_score"),
            "telemetry": state.get("telemetry"),
            "diagnosis": state.get("diagnosis_findings"),
            "work_order": state.get("work_order_draft"),
            "spare_parts": state.get("spare_parts"),
            "execution_trace": state.get("execution_trace"),
            # Neuro-Symbolic CSP & Observability fields (Phase 2 & 4)
            "unit_model": state.get("unit_model"),
            "perception_source": state.get("perception_source"),
            "telemetry_observation": state.get("telemetry_observation"),
            "candidate_decision": state.get("candidate_decision"),
            "csp_verification": {
                "csp_satisfied": state.get("csp_satisfied"),
                "violated_constraints": state.get("violated_constraints"),
                "symbolic_error_trace": state.get("symbolic_error_trace"),
                "pre_failsafe_violations": state.get("pre_failsafe_violations"),
                "post_hoc_audit": state.get("post_hoc_audit"),
            },
            "reflexion_history": state.get("reflexion_history"),
            "fail_safe_triggered": state.get("fail_safe_triggered", False),
            "ablation_mode": state.get("ablation_mode"),
            "llm_model": state.get("llm_model"),
            "llm_call_count": state.get("llm_call_count", 0),
            "latency_ms": state.get("latency_ms", 0.0),
            "trace_persisted": trace_persisted,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/agent/chat")
def chat_copilot(req: ChatRequest):
    try:
        reply = ask_copilot_agent(unit_id=req.unit_id, query=req.query, context=req.context)
        return {
            "success": True,
            "unit_id": req.unit_id,
            "query": req.query,
            "reply": reply,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="0.0.0.0", port=8000, reload=True)
