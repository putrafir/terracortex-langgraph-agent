"""
state.py — Extended LangGraph Operational State Definition for TerraCortex Neuro-Symbolic CSP.
Menyimpan konteks persepsi O_t, snapshot katalog SAP MM & jadwal rig, kandidat keputusan v^(i),
status verifikasi CSP, riwayat Reflexion Loop, serta pencatatan pra-/pasca-fail-safe untuk
evaluasi 4 mode studi ablasi.
"""

from typing import Any, Dict, List, Optional, TypedDict


class AgentOperationalState(TypedDict, total=False):
    # Input & Identitas Aset
    unit_id: str
    unit_model: str
    telemetry: Dict[str, Any]
    excavator_window: Any  # Optional (5, 200) raw 100 Hz window
    hydraulic_window: Any  # Optional (4, 200) raw 100 Hz window

    # Modul Persepsi Terbekukan (O_t)
    telemetry_observation: Dict[str, Any]
    perception_source: str
    cmsi_score: float
    ml_anomalies: List[Dict[str, Any]]

    # Enterprise Snapshots (SAP MM & Mobile Workshop Rigs)
    sap_inventory_catalog: List[Dict[str, Any]]
    candidate_sap_items: List[Dict[str, Any]]
    rig_schedule_snapshot: Dict[str, Any]
    shift_window_delays: Dict[str, float]

    # Node 2-4 Reasoning & Decision Outputs
    diagnosis_findings: Dict[str, Any]
    spare_parts: List[Dict[str, Any]]
    inventory_resolution: Dict[str, Any]
    candidate_decision: Dict[str, Any]
    work_order_draft: Dict[str, Any]

    # Symbolic Constraint Verifier, Reflexion Loop & Fail-Safe
    ablation_mode: str  # "direct_llm" | "linear_no_verifier" | "no_confounder" | "proposed"
    max_iterations: int
    allow_offline_fallback: bool
    iteration: int
    csp_satisfied: bool
    violated_constraints: Dict[str, bool]
    symbolic_error_trace: List[str]
    all_error_traces: List[str]
    reflexion_history: List[Dict[str, Any]]
    pre_failsafe_decision: Optional[Dict[str, Any]]
    pre_failsafe_violations: Optional[Dict[str, bool]]
    fail_safe_triggered: bool
    post_hoc_audit: Dict[str, Any]

    # Interactive Chat & Execution Observability
    messages: List[Dict[str, str]]
    llm_model: str
    llm_call_count: int
    latency_ms: float
    execution_trace: List[str]
    error: Optional[str]
