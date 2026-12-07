"""
graph.py — Stateful Cyclic Neuro-Symbolic StateGraph Assembly for TerraCortex.
Mendukung 4 mode studi ablasi secara murni dalam satu graf terkompilasi:
1. direct_llm         : START -> direct_llm -> post_hoc_audit -> END
2. linear_no_verifier : START -> ingest -> diagnose_dtc -> check_sap -> synthesize_dispatch -> post_hoc_audit -> END
3. no_confounder      : START -> ingest -> [diagnose -> sap -> dispatch -> verifier (no C_phys confounder)]^<=K -> fail_safe/END
4. proposed           : START -> ingest -> [diagnose -> sap -> dispatch -> verifier (full CSP)]^<=K -> fail_safe/END
"""

import time
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from app.failsafe import deterministic_failsafe_node
from app.llm_client import get_configured_model
from app.nodes import (
    chat_reasoning_engine,
    check_sap_inventory_node,
    diagnose_dtc_node,
    direct_llm_node,
    ingest_telemetry_node,
    synthesize_dispatch_node,
)
from app.schemas import DEFAULT_SHIFT_WAIT_HOURS
from app.state import AgentOperationalState
from app.verifier import post_hoc_audit_node, symbolic_constraint_verifier_node


def _route_entry(state: AgentOperationalState) -> str:
    if str(state.get("ablation_mode", "proposed")) == "direct_llm":
        return "direct_llm"
    return "ingest_telemetry"


def _route_after_dispatch(state: AgentOperationalState) -> str:
    if str(state.get("ablation_mode", "proposed")) == "linear_no_verifier":
        return "post_hoc_audit"
    return "symbolic_constraint_verifier"


def _route_after_verifier(state: AgentOperationalState) -> str:
    if bool(state.get("csp_satisfied", False)):
        return END
    iteration = int(state.get("iteration", 1))
    max_iterations = int(state.get("max_iterations", 3))
    if iteration <= max_iterations:
        return "diagnose_dtc"
    return "deterministic_failsafe"


def build_operations_graph():
    """Constructs and compiles the TerraCortex Cyclic Neuro-Symbolic StateGraph."""
    workflow = StateGraph(AgentOperationalState)

    # Register nodes
    workflow.add_node("direct_llm", direct_llm_node)
    workflow.add_node("ingest_telemetry", ingest_telemetry_node)
    workflow.add_node("diagnose_dtc", diagnose_dtc_node)
    workflow.add_node("check_sap_inventory", check_sap_inventory_node)
    workflow.add_node("synthesize_dispatch", synthesize_dispatch_node)
    workflow.add_node("symbolic_constraint_verifier", symbolic_constraint_verifier_node)
    workflow.add_node("deterministic_failsafe", deterministic_failsafe_node)
    workflow.add_node("post_hoc_audit", post_hoc_audit_node)

    # Entry routing
    workflow.add_conditional_edges(
        START,
        _route_entry,
        {
            "direct_llm": "direct_llm",
            "ingest_telemetry": "ingest_telemetry",
        },
    )

    # Baseline 1 path
    workflow.add_edge("direct_llm", "post_hoc_audit")
    workflow.add_edge("post_hoc_audit", END)

    # Multi-Agent pipeline path
    workflow.add_edge("ingest_telemetry", "diagnose_dtc")
    workflow.add_edge("diagnose_dtc", "check_sap_inventory")
    workflow.add_edge("check_sap_inventory", "synthesize_dispatch")

    workflow.add_conditional_edges(
        "synthesize_dispatch",
        _route_after_dispatch,
        {
            "post_hoc_audit": "post_hoc_audit",
            "symbolic_constraint_verifier": "symbolic_constraint_verifier",
        },
    )

    # Cyclic Reflexion Loop + Deterministic Fail-Safe
    workflow.add_conditional_edges(
        "symbolic_constraint_verifier",
        _route_after_verifier,
        {
            END: END,
            "diagnose_dtc": "diagnose_dtc",
            "deterministic_failsafe": "deterministic_failsafe",
        },
    )
    workflow.add_edge("deterministic_failsafe", END)

    return workflow.compile()


# Global compiled graph instance
compiled_graph = build_operations_graph()

# Memory cache to avoid re-diagnosing every time user asks a chat question
_STATE_CACHE: Dict[str, AgentOperationalState] = {}


def run_diagnostics_pipeline(
    unit_id: str = "EX-04",
    telemetry: Optional[Dict[str, Any]] = None,
    *,
    unit_model: Optional[str] = None,
    telemetry_observation: Optional[Dict[str, Any]] = None,
    excavator_window: Any = None,
    hydraulic_window: Any = None,
    sap_inventory_catalog: Optional[List[Dict[str, Any]]] = None,
    rig_schedule_snapshot: Optional[Dict[str, Any]] = None,
    shift_window_delays: Optional[Dict[str, float]] = None,
    ablation_mode: str = "proposed",
    max_iterations: int = 3,
    allow_offline_fallback: bool = False,
    llm_model: Optional[str] = None,
) -> AgentOperationalState:
    """Executes the compiled TerraCortex Neuro-Symbolic LangGraph pipeline and records latency."""
    t0 = time.perf_counter()
    initial_state: AgentOperationalState = {
        "unit_id": unit_id,
        "telemetry": dict(telemetry or {}),
        "ablation_mode": ablation_mode,
        "max_iterations": max_iterations,
        "allow_offline_fallback": allow_offline_fallback,
        "iteration": 1,
        "llm_call_count": 0,
        "llm_model": llm_model or get_configured_model(),
        "shift_window_delays": dict(shift_window_delays or DEFAULT_SHIFT_WAIT_HOURS),
        "execution_trace": [],
    }
    if unit_model:
        initial_state["unit_model"] = unit_model
    if telemetry_observation is not None:
        initial_state["telemetry_observation"] = dict(telemetry_observation)
    if excavator_window is not None:
        initial_state["excavator_window"] = excavator_window
    if hydraulic_window is not None:
        initial_state["hydraulic_window"] = hydraulic_window
    if sap_inventory_catalog is not None:
        initial_state["sap_inventory_catalog"] = list(sap_inventory_catalog)
    if rig_schedule_snapshot is not None:
        initial_state["rig_schedule_snapshot"] = dict(rig_schedule_snapshot)

    result: AgentOperationalState = compiled_graph.invoke(initial_state)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    _STATE_CACHE[unit_id.upper()] = result
    return result


def ask_copilot_agent(
    unit_id: str,
    query: str,
    state: Optional[AgentOperationalState] = None,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    """Conversational interface allowing superintendents to ask follow-up questions."""
    norm_id = (unit_id or "EX-04").strip().upper()
    if context:
        is_no_service = bool(
            context.get("no_service_needed")
            or (context.get("assigned_rig") and "no rig" in str(context.get("assigned_rig")).lower())
            or ("0x00" in str(context.get("dtc", "")) and float(context.get("cmsi", 0.0) or 0.0) < 85)
        )
        diag = {
            "component": context.get("component")
            or ("Ground Penetration Load (Hard Basalt Strata)" if is_no_service else "Hydraulic Component"),
            "diagnosis": context.get("diagnosis", ""),
            "dtc": context.get("dtc") or ("DTC_0x00" if is_no_service else "SPN 520204 / FMI 14"),
            "confidence": context.get("confidence", 95),
            "rul_hours": context.get("rul_hours") or (1200 if is_no_service else 4),
            "severity": "OPERATOR_DERATE" if is_no_service else "CRITICAL",
            "no_service_needed": is_no_service,
        }
        wo = {
            "unit": norm_id,
            "model": context.get("model", "XCMG XE4000"),
            "diagnosis": context.get("diagnosis", ""),
            "dtc": diag["dtc"],
            "component": diag["component"],
            "part_name": context.get("part_name", "No Replacement Parts Required" if is_no_service else "OEM Service Kit"),
            "part_sap_code": context.get("part_sap_code", "N/A" if is_no_service else "SAP-PARK-902-KIT"),
            "inventory_location": context.get("inventory_location", "Warehouse Bay 03"),
            "part_stock": context.get("part_stock", "Operational" if is_no_service else "In Stock"),
            "assigned_rig": context.get("assigned_rig", "No Rig Required" if is_no_service else "Mobile Rig Alpha"),
            "estimated_downtime": context.get("estimated_downtime", "0.0 Hours" if is_no_service else "2.5 Hours"),
            "operator_alert": context.get("operator_alert", ""),
            "shift_window": context.get("shift_window", "Continuous Operation"),
            "status": context.get("status", "OPERATIONAL_ADVISORY" if is_no_service else "READY_FOR_DISPATCH"),
        }
        state = {
            "unit_id": norm_id,
            "unit_model": context.get("model", "XCMG XE4000"),
            "cmsi_score": float(context.get("cmsi", 72.0 if is_no_service else 94.0)),
            "telemetry": context.get("telemetry", {}),
            "diagnosis_findings": diag,
            "work_order_draft": wo,
            "csp_satisfied": True,
            "execution_trace": ["context_hydration"],
        }
        _STATE_CACHE[norm_id] = state

    if not state or not state.get("work_order_draft"):
        state = _STATE_CACHE.get(norm_id) or run_diagnostics_pipeline(norm_id)
    return chat_reasoning_engine(query, state)
