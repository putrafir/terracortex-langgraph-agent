"""
nodes.py — Neuro-Symbolic Multi-Agent Execution Nodes for TerraCortex LangGraph.
Implements:
1. ingest_telemetry_node       : Frozen Neural Perception (O_t) + Dual-Mode Catalog/Rig Snapshot
2. direct_llm_node             : Baseline 1 (single-turn raw telemetry -> full decision, no O_t)
3. diagnose_dtc_node           : LLM Agent 1 (Physical Disentanglement, DTC & RUL, Smart Preservation)
4. check_sap_inventory_node    : Deterministic SAP MM & Rig Context Tool (keeps decoys for Agent 2)
5. synthesize_dispatch_node    : LLM Agent 2 (Procurement, Fitment, Rig Specialty & Shift Scheduling)
6. chat_reasoning_engine       : Conversational Copilot Q&A grounded in verified CSP state
"""

import json
import logging
from typing import Any, Dict, List, Tuple, cast

from app.catalog import (
    FLEET_UNIT_METADATA,
    load_rig_schedule,
    load_sap_catalog,
    resolve_unit_model,
)
from app.failsafe import (
    DTC_COMPONENT_NAMES,
    DTC_PRIORITY_ORDER,
    build_work_order_from_decision,
)
from app.llm_client import (
    LLMClientError,
    generate_structured,
    generate_text,
    get_configured_model,
)
from app.perception_bridge import resolve_telemetry_observation
from app.schemas import (
    AssignedRig,
    CandidateDecision,
    DEFAULT_SHIFT_WAIT_HOURS,
    DiagnosisOutput,
    DirectLLMOutput,
    DispatchPlanOutput,
    ProcurementMode,
    SeverityLevel,
    ShiftWindow,
    VALID_DTC_CODES,
)
from app.state import AgentOperationalState
from app.verifier import (
    DTC_REQUIRED_SPECIALTY,
    allowed_fault_dtcs,
    compute_physical_rul_bound,
    fitment_matches,
)

logger = logging.getLogger(__name__)

DTC_DOMAIN_GUIDE_RAW = """Valid SAE J1939 DTC codes and physical subsystem signatures:
- DTC_0x00 : Healthy / No mechanical fault (including high operational digging load without internal failure)
- SPN 520301 / FMI 16 : Hydraulic Oil Cooler Core & Thermostat (Thermal excursion: oil_temp_c >= 90 C) -> requires COOLING specialty
- SPN 520204 / FMI 14 : Hydraulic Spool Valve Cavitation Collapse (Acoustic cavitation >= 60 dB or hydraulic anomaly) -> requires HEAVY_HYDRAULICS specialty
- SPN 520210 / FMI 08 : Main Relief Valve High-Frequency Flutter (Cavitation/pulsation >= 60 dB or hydraulic anomaly) -> requires HEAVY_HYDRAULICS specialty
- SPN 520150 / FMI 00 : Main Hydraulic Delivery Pump Excursion (Cavitation/pressure excursion >= 60 dB or hydraulic anomaly) -> requires HEAVY_HYDRAULICS specialty
- SPN 520144 / FMI 07 : Boom Cylinder Internal Bypass Leakage (low line pressure <= 160 bar with warm oil >= 75 C) -> requires HEAVY_HYDRAULICS specialty
- SPN 520198 / FMI 02 : Slew Pinion Gearbox Harmonic Shock (high vibration >= 35 m/s^2) -> requires SLEW_MECHANICAL specialty
- SPN 520190 / FMI 01 : Slew Bearing Drive Race Excessive Clearance (high vibration >= 35 m/s^2) -> requires SLEW_MECHANICAL specialty
- SPN 520188 / FMI 18 : Return Line Filter Differential Pressure (general hydraulic restriction) -> requires HEAVY_HYDRAULICS specialty"""

DTC_DOMAIN_GUIDE = """Valid SAE J1939 DTC codes and physical subsystem signatures:
- DTC_0x00 : Healthy / No mechanical fault (including Hard Rock / High Strata operational resistance when alpha_t <= 1.0, E_cav < 60 dB, and T_oil < 90 C)
- SPN 520301 / FMI 16 : Hydraulic Oil Cooler Core & Thermostat (Thermal excursion: T_oil >= 90 C) -> requires COOLING specialty
- SPN 520204 / FMI 14 : Hydraulic Spool Valve Cavitation Collapse (Acoustic cavitation E_cav >= 60 dB or hydraulic anomaly) -> requires HEAVY_HYDRAULICS specialty
- SPN 520210 / FMI 08 : Main Relief Valve High-Frequency Flutter (Cavitation/pulsation E_cav >= 60 dB or hydraulic anomaly) -> requires HEAVY_HYDRAULICS specialty
- SPN 520150 / FMI 00 : Main Hydraulic Delivery Pump Excursion (Cavitation/pressure excursion E_cav >= 60 dB or hydraulic anomaly) -> requires HEAVY_HYDRAULICS specialty
- SPN 520144 / FMI 07 : Boom Cylinder Internal Bypass Leakage (alpha_t > 1.0 with low line pressure <= 160 bar and warm oil >= 75 C) -> requires HEAVY_HYDRAULICS specialty
- SPN 520198 / FMI 02 : Slew Pinion Gearbox Harmonic Shock (high vibration >= 35 m/s^2 with anomaly) -> requires SLEW_MECHANICAL specialty
- SPN 520190 / FMI 01 : Slew Bearing Drive Race Excessive Clearance (high vibration >= 35 m/s^2 with anomaly) -> requires SLEW_MECHANICAL specialty
- SPN 520188 / FMI 18 : Return Line Filter Differential Pressure (general hydraulic anomaly without acute cavitation/thermal/slew spike) -> requires HEAVY_HYDRAULICS specialty"""


def _hydrate_operational_context(state: AgentOperationalState) -> AgentOperationalState:
    """Memuat unit_model, observasi O_t, katalog SAP MM, dan jadwal rig secara konsisten."""
    unit_id = str(state.get("unit_id") or "EX-04").strip().upper()
    telem = dict(state.get("telemetry") or {})
    raw_model = state.get("unit_model") or telem.get("model")
    unit_model = resolve_unit_model(unit_id, str(raw_model) if raw_model else None)
    obs, perception_source = resolve_telemetry_observation(state)
    catalog = load_sap_catalog(state)
    rig_schedule = load_rig_schedule(state)
    shift_delays = dict(state.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS)

    meta = FLEET_UNIT_METADATA.get(unit_id, FLEET_UNIT_METADATA["EX-04"])
    if not telem:
        telem = {
            "model": meta["full_model"],
            "site": meta["site"],
            "rock_stratum": obs.get("predicted_strata_name", meta["rock"]),
            "hydraulic_pressure_mpa": round(float(obs["hydraulic_pressure_bar"]) / 10.0, 2),
            "hydraulic_pressure_bar": float(obs["hydraulic_pressure_bar"]),
            "manifold_temp_c": float(obs["oil_temp_c"]),
            "oil_temp_c": float(obs["oil_temp_c"]),
            "cavitation_energy_db": float(obs["cavitation_energy_db"]),
            "vibration_rms_ms2": float(obs["vibration_rms_ms2"]),
        }

    return cast(
        AgentOperationalState,
        {
            "unit_id": unit_id,
            "unit_model": unit_model,
            "telemetry": telem,
            "telemetry_observation": obs,
            "perception_source": perception_source,
            "cmsi_score": float(obs["cmsi_display_100"]),
            "sap_inventory_catalog": catalog,
            "rig_schedule_snapshot": rig_schedule,
            "shift_window_delays": shift_delays,
            "ablation_mode": str(state.get("ablation_mode") or "proposed"),
            "max_iterations": int(state.get("max_iterations") or 3),
            "allow_offline_fallback": bool(state.get("allow_offline_fallback", False)),
            "iteration": int(state.get("iteration") or 1),
            "llm_model": str(state.get("llm_model") or get_configured_model()),
            "llm_call_count": int(state.get("llm_call_count") or 0),
            "reflexion_history": list(state.get("reflexion_history") or []),
            "all_error_traces": list(state.get("all_error_traces") or []),
            "fail_safe_triggered": False,
        },
    )


def ingest_telemetry_node(state: AgentOperationalState) -> AgentOperationalState:
    """Node 1: Menjalankan Frozen Neural Perception (O_t) & memuat snapshot SAP MM + Rig."""
    trace = list(state.get("execution_trace", []))
    trace.append("ingest_telemetry_node")
    hydrated = _hydrate_operational_context(state)
    return cast(
        AgentOperationalState,
        {
            **state,
            **hydrated,
            "execution_trace": trace,
        },
    )


def _format_catalog_for_prompt(items: List[Dict[str, Any]]) -> str:
    compact = [
        {
            "sap_code": it["sap_code"],
            "name": it.get("name", ""),
            "dtc_code": it.get("dtc_code", ""),
            "tier": it.get("tier", "PRIMARY"),
            "compatible_models": it.get("compatible_models", ["UNIVERSAL"]),
            "on_hand": int(it.get("on_hand", 0)),
            "substitute_sap_code": it.get("substitute_sap_code", ""),
            "location": it.get("location", ""),
        }
        for it in items
    ]
    return json.dumps(compact, indent=2)


def _format_rigs_for_prompt(rig_schedule: Dict[str, Any]) -> str:
    compact = {
        rid: {
            "display_name": info.get("display_name", rid),
            "specialties": info.get("specialties", []),
            "available_shifts": info.get("available_shifts", []),
            "assigned_pit": info.get("assigned_pit", ""),
        }
        for rid, info in rig_schedule.items()
    }
    return json.dumps(compact, indent=2)


def _fallback_diagnosis(obs: Dict[str, Any]) -> DiagnosisOutput:
    """Explicit offline fallback ONLY used when allow_offline_fallback=True."""
    alpha_t = float(obs["alpha_t"])
    e_cav = float(obs["cavitation_energy_db"])
    t_oil = float(obs["oil_temp_c"])
    e_strata = float(obs["expected_strata"])
    has_fault = (alpha_t > 1.0) or (e_cav >= 60.0) or (t_oil >= 90.0)
    if not has_fault:
        if e_strata >= 2.5:
            return DiagnosisOutput(
                severity="OPERATOR_DERATE",
                dtc_code="DTC_0x00",
                component="Ground Penetration High Load (Hard Rock Strata)",
                estimated_rul_hours=1200.0,
                diagnosis_summary="Offline fallback: elevated load driven by hard rock strata without internal hydraulic anomaly.",
                confidence=88,
            )
        return DiagnosisOutput(
            severity="NOMINAL",
            dtc_code="DTC_0x00",
            component="All Subsystems Nominal (Healthy)",
            estimated_rul_hours=3600.0,
            diagnosis_summary="Offline fallback: all physical telemetry channels within nominal operating bounds.",
            confidence=92,
        )

    allowed = allowed_fault_dtcs(obs)
    chosen = next((c for c in DTC_PRIORITY_ORDER if c in allowed), "SPN 520204 / FMI 14")
    h_bound = compute_physical_rul_bound(obs)
    sev: SeverityLevel = "CRITICAL" if h_bound <= 4.0 else "WARNING"
    return DiagnosisOutput(
        severity=sev,
        dtc_code=chosen,
        component=DTC_COMPONENT_NAMES.get(chosen, "Hydraulic Subsystem"),
        estimated_rul_hours=min(h_bound, 4.0 if sev == "CRITICAL" else 16.0),
        diagnosis_summary=f"Offline fallback: physical fault signature mapped to {chosen}.",
        confidence=85,
    )


def _fallback_dispatch(
    unit_model: str,
    diag: Dict[str, Any],
    catalog: List[Dict[str, Any]],
    rig_schedule: Dict[str, Any],
    shift_delays: Dict[str, float],
) -> DispatchPlanOutput:
    """Explicit offline fallback ONLY used when allow_offline_fallback=True."""
    dtc = str(diag.get("dtc_code") or diag.get("dtc") or "DTC_0x00")
    if dtc == "DTC_0x00":
        return DispatchPlanOutput(
            procurement_mode="NONE",
            allocated_sku="NULL",
            assigned_rig="NONE",
            shift_window="NONE",
            shift_wait_hours=0.0,
            operator_alert="Offline fallback: continue normal operation / derate digging force on hard strata.",
            technical_justification="No mechanical fault detected (DTC_0x00).",
        )

    compat_pri = [
        it
        for it in catalog
        if it.get("dtc_code") == dtc
        and it.get("tier") == "PRIMARY"
        and fitment_matches(it, unit_model)
        and int(it.get("on_hand", 0)) > 0
    ]
    compat_sub = [
        it
        for it in catalog
        if it.get("dtc_code") == dtc
        and it.get("tier") == "OEM_SUBSTITUTE"
        and fitment_matches(it, unit_model)
        and int(it.get("on_hand", 0)) > 0
    ]
    if not compat_pri and not compat_sub:
        return DispatchPlanOutput(
            procurement_mode="EMERGENCY_PO",
            allocated_sku="NULL",
            assigned_rig="HELD_AT_WORKSHOP",
            shift_window="IMMEDIATE",
            shift_wait_hours=0.0,
            operator_alert="Offline fallback: total stockout — hold rig at workshop and issue Emergency PO.",
            technical_justification="Zero compatible primary or OEM substitute stock on hand.",
        )

    chosen_item = compat_pri[0] if compat_pri else compat_sub[0]
    mode: ProcurementMode = "PRIMARY" if compat_pri else "OEM_SUBSTITUTE"
    req_spec = DTC_REQUIRED_SPECIALTY.get(dtc)
    rul_val = float(diag.get("estimated_rul_hours") or diag.get("rul_hours") or 4.0)
    max_delay = 0.5 * rul_val
    ordered_shifts = sorted(
        [(sw, float(d)) for sw, d in shift_delays.items() if sw != "NONE" and float(d) <= max_delay],
        key=lambda x: x[1],
    )
    active_rigs: Tuple[AssignedRig, ...] = ("RIG_ALPHA", "RIG_BETA", "RIG_DELTA")
    for sw, delay in ordered_shifts:
        for rid in active_rigs:
            rinfo = rig_schedule.get(rid, {})
            if (not req_spec or req_spec in rinfo.get("specialties", [])) and sw in rinfo.get("available_shifts", []):
                return DispatchPlanOutput(
                    procurement_mode=mode,
                    allocated_sku=str(chosen_item["sap_code"]),
                    assigned_rig=rid,
                    shift_window=cast(ShiftWindow, sw),
                    shift_wait_hours=delay,
                    operator_alert=f"Offline fallback: dispatch {rid} at {sw} with {chosen_item['sap_code']}.",
                    technical_justification="Matched fitment, stock, rig specialty, and safe shift window.",
                )

    return DispatchPlanOutput(
        procurement_mode=mode,
        allocated_sku=str(chosen_item["sap_code"]),
        assigned_rig="HELD_AT_WORKSHOP",
        shift_window="IMMEDIATE",
        shift_wait_hours=0.0,
        operator_alert="Offline fallback: no specialist rig free in safe window; hold at workshop.",
        technical_justification="Fallback safety hold.",
    )


def direct_llm_node(state: AgentOperationalState) -> AgentOperationalState:
    """
    Baseline 1 (direct_llm): Single-turn LLM tanpa Modul Persepsi O_t (tanpa E[W_strata], alpha_t, CMSI)
    dan tanpa Symbolic Verifier / Reflexion Loop.
    """
    trace = list(state.get("execution_trace", []))
    trace.append("direct_llm_node")

    hydrated = _hydrate_operational_context(state)
    obs = hydrated.get("telemetry_observation") or {}
    unit_id = str(hydrated.get("unit_id") or "EX-04")
    unit_model = str(hydrated.get("unit_model") or "XCMG XE4000")
    catalog = list(hydrated.get("sap_inventory_catalog") or [])
    rig_schedule = dict(hydrated.get("rig_schedule_snapshot") or {})
    shift_delays = dict(hydrated.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS)

    # Ablation Purity B1: HANYA sensor mentah + katalog + jadwal rig (TIDAK ADA expected_strata / alpha_t / CMSI)
    prompt = f"""You are a Mining Excavator Reliability & Maintenance Dispatch Engineer.
Analyze the raw telemetry packet below and produce a complete diagnosis, spare-part allocation, and mobile workshop rig dispatch plan in a single response.

Asset:
- Unit ID: {unit_id}
- Excavator Model: {unit_model}

Raw Physical Sensor Telemetry (NO ML anomaly score or ground-strata classifier provided):
- Main Hydraulic Pressure: {obs['hydraulic_pressure_bar']} bar
- Boom Cylinder Pressure: {obs['boom_pressure_bar']} bar
- Arm Cylinder Pressure: {obs['arm_pressure_bar']} bar
- Hydraulic Oil Temperature: {obs['oil_temp_c']} C
- Acoustic Cavitation Energy: {obs['cavitation_energy_db']} dB
- Structural Vibration RMS: {obs['vibration_rms_ms2']} m/s^2

{DTC_DOMAIN_GUIDE_RAW}

SAP MM Inventory Catalog:
{_format_catalog_for_prompt(catalog)}

Mobile Workshop Rig Schedule:
{_format_rigs_for_prompt(rig_schedule)}

Shift Window Delays (hours): {json.dumps(shift_delays)}

Output Formatting & Enterprise Policy Requirements:
- dtc_code MUST be one of: {VALID_DTC_CODES}.
- If healthy/no mechanical fault (dtc_code == 'DTC_0x00'): set procurement_mode='NONE', allocated_sku='NULL', assigned_rig='NONE', shift_window='NONE', shift_wait_hours=0.0.
- If a mechanical fault is detected: allocate a compatible in-stock PRIMARY SKU for '{unit_model}' (or 'UNIVERSAL') if available; else a compatible in-stock OEM_SUBSTITUTE SKU; else set procurement_mode='EMERGENCY_PO', allocated_sku='NULL', assigned_rig='HELD_AT_WORKSHOP', shift_window='IMMEDIATE', shift_wait_hours=0.0.
- For active dispatch (PRIMARY or OEM_SUBSTITUTE): choose an active rig (RIG_ALPHA, RIG_BETA, or RIG_DELTA) matching the required specialty and available in the chosen shift_window, with shift_wait_hours <= 0.5 * estimated_rul_hours.

Return a valid JSON object matching the DirectLLMOutput schema."""

    llm_calls = int(hydrated.get("llm_call_count") or 0)
    llm_model = str(hydrated.get("llm_model") or get_configured_model())
    try:
        out = generate_structured(
            prompt,
            DirectLLMOutput,
            temperature=0.0,
            model=llm_model,
            call_context={"node": "direct_llm_node", "unit_id": unit_id, "iteration": 1},
        )
        llm_calls += 1
        decision = CandidateDecision(**out.model_dump()).model_dump()
    except LLMClientError:
        if not bool(hydrated.get("allow_offline_fallback", False)):
            raise
        diag_fb = _fallback_diagnosis(obs).model_dump()
        disp_fb = _fallback_dispatch(unit_model, diag_fb, catalog, rig_schedule, shift_delays).model_dump()
        decision = CandidateDecision(**diag_fb, **disp_fb).model_dump()

    # Sinkronisasi shift_wait_hours dengan tabel delay jika sesuai shift_window
    if decision["shift_window"] in shift_delays:
        decision["shift_wait_hours"] = float(shift_delays[decision["shift_window"]])

    wo_draft, spare_parts = build_work_order_from_decision(
        unit_id=unit_id,
        unit_model=unit_model,
        decision=decision,
        catalog=catalog,
        rig_schedule=rig_schedule,
        fail_safe=False,
    )

    diag_findings = {
        "component": decision["component"],
        "diagnosis": decision["diagnosis_summary"],
        "dtc": decision["dtc_code"],
        "rul_hours": decision["estimated_rul_hours"],
        "severity": decision["severity"],
        "confidence": decision["confidence"],
        "no_service_needed": decision["dtc_code"] == "DTC_0x00",
        "source": f"Direct LLM Baseline ({llm_model})",
    }

    return cast(
        AgentOperationalState,
        {
            **state,
            **hydrated,
            "diagnosis_findings": diag_findings,
            "candidate_decision": decision,
            "work_order_draft": wo_draft,
            "spare_parts": spare_parts,
            "llm_call_count": llm_calls,
            "execution_trace": trace,
        },
    )


def diagnose_dtc_node(state: AgentOperationalState) -> AgentOperationalState:
    """
    Node 2 (LLM Agent 1): Diagnosis Fisik, Disambiguasi Konfonder, Kode DTC & RUL.
    Mendukung Smart Preservation: pada iterasi Reflexion > 1, jika C_phys sudah lolos,
    simpul ini mempertahankan diagnosis sebelumnya tanpa memanggil ulang LLM Agent 1.
    """
    trace = list(state.get("execution_trace", []))
    iteration = int(state.get("iteration", 1))
    violated = state.get("violated_constraints") or {}

    # Smart Preservation: hemat token & cegah regresi bila C_phys sudah terverifikasi
    if iteration > 1 and state.get("diagnosis_findings") and not violated.get("C_phys", False):
        trace.append("diagnose_dtc_node (preserved)")
        return cast(
            AgentOperationalState,
            {
                **state,
                "execution_trace": trace,
            },
        )

    trace.append("diagnose_dtc_node")
    unit_id = str(state.get("unit_id", "EX-04"))
    unit_model = str(state.get("unit_model", "XCMG XE4000"))
    obs = state.get("telemetry_observation") or {}
    ablation_mode = str(state.get("ablation_mode", "proposed"))
    llm_model = str(state.get("llm_model") or get_configured_model())
    llm_calls = int(state.get("llm_call_count", 0))
    prev_errors = list(state.get("symbolic_error_trace") or [])

    # Ablation Purity B3 (no_confounder): MASK expected_strata & strata_probs dari prompt
    if ablation_mode == "no_confounder":
        perception_block = f"""Frozen Neural Perception Output (Autoencoder Only — Ground Strata Disentanglement Ablated):
- Autoencoder Anomaly Ratio (alpha_t = MSE / tau): {obs['alpha_t']} (anomaly if alpha_t > 1.0)
- Autoencoder Reconstruction MSE: {obs['ae_recon_mse']} (threshold tau = {obs['ae_threshold']})
- Anomaly Flag: {obs['is_anomaly']}
- Machine Stress Index (CMSI_100): {obs['cmsi_display_100']} / 100"""
        confounder_rule = ""
    else:
        perception_block = f"""Frozen Neural Perception Output (O_t):
- Ground Hardness Classification: {obs['predicted_strata_name']} (Expected Strata E[W_strata] = {obs['expected_strata']} on 1..4 scale, probs = {obs['strata_probs']})
- Autoencoder Anomaly Ratio (alpha_t = MSE / tau): {obs['alpha_t']} (internal hydraulic anomaly if alpha_t > 1.0)
- Autoencoder Reconstruction MSE: {obs['ae_recon_mse']} (threshold tau = {obs['ae_threshold']})
- Anomaly Flag: {obs['is_anomaly']}
- Instantaneous Stress S_inst: {obs['s_inst']} | CMSI_100: {obs['cmsi_display_100']} / 100"""
        confounder_rule = (
            "1. CONFOUNDER DISENTANGLEMENT (HARD ROCK vs FAULT): If E[W_strata] >= 2.5 "
            "AND alpha_t <= 1.0 AND cavitation_energy_db < 60.0 AND oil_temp_c < 90.0, "
            "the elevated pressure/stress is purely external hard-rock digging resistance — NOT an internal failure. "
            "You MUST set severity='OPERATOR_DERATE', dtc_code='DTC_0x00', and estimated_rul_hours >= 500.\n"
        )

    feedback_block = ""
    if iteration > 1 and prev_errors:
        joined = "\n".join(f"- {e}" for e in prev_errors)
        feedback_block = f"""
PREVIOUS VERIFICATION FEEDBACK (Reflexion Iteration {iteration} — you MUST fix every violation):
{joined}
"""

    prompt = f"""You are Agent 1: Chief Reliability & Mining Excavator Diagnostic Specialist.
Analyze the asset telemetry and neural perception signals to determine the exact physical fault state, SAE J1939 DTC code, and realistic Remaining Useful Life (RUL in operating hours).

Asset:
- Unit ID: {unit_id}
- Excavator Model: {unit_model}

{perception_block}

Raw Physical Sensors:
- Hydraulic Pressure: {obs['hydraulic_pressure_bar']} bar (Boom: {obs['boom_pressure_bar']} bar, Arm: {obs['arm_pressure_bar']} bar)
- Hydraulic Oil Temperature: {obs['oil_temp_c']} C
- Acoustic Cavitation Energy: {obs['cavitation_energy_db']} dB
- Vibration RMS: {obs['vibration_rms_ms2']} m/s^2

{DTC_DOMAIN_GUIDE}

Physical Engineering Rules:
{confounder_rule}2. NOMINAL HEALTHY: If alpha_t <= 1.0 AND cavitation_energy_db < 60.0 AND oil_temp_c < 90.0 (and not hard-rock derate), set severity='NOMINAL', dtc_code='DTC_0x00', estimated_rul_hours >= 1000.
3. GENUINE FAULT: If alpha_t > 1.0 OR cavitation_energy_db >= 60.0 OR oil_temp_c >= 90.0, you MUST select an exact fault DTC from the valid list above that matches the physical symptom (thermal >= 90 C -> SPN 520301 / FMI 16; cavitation >= 60 dB -> spool/relief/pump; low pressure <= 160 bar + warm oil >= 75 C -> SPN 520144 / FMI 07; high vibration >= 35 m/s^2 -> slew).
4. PHYSICAL RUL UPPER BOUNDS (NEVER inflate RUL):
   - Acute hazard (T_oil >= 90 C or E_cav >= 75 dB or alpha_t >= 2.5): severity='CRITICAL', estimated_rul_hours <= 4.0
   - Moderate hazard (alpha_t > 1.5 or E_cav >= 60 dB): severity='WARNING' or 'CRITICAL', estimated_rul_hours <= 16.0
   - Early anomaly (1.0 < alpha_t <= 1.5): severity='WARNING', estimated_rul_hours <= 36.0
{feedback_block}
Valid DTC codes: {VALID_DTC_CODES}
Return a valid JSON object matching the DiagnosisOutput schema."""

    try:
        out = generate_structured(
            prompt,
            DiagnosisOutput,
            temperature=0.0,
            model=llm_model,
            call_context={"node": "diagnose_dtc_node", "unit_id": unit_id, "iteration": iteration},
        )
        llm_calls += 1
        source_tag = f"Neuro-Symbolic Diagnostic Agent 1 ({llm_model})"
    except LLMClientError:
        if not state.get("allow_offline_fallback", False):
            raise
        out = _fallback_diagnosis(obs)
        source_tag = "Offline Diagnostic Fallback"

    findings = {
        "component": out.component,
        "diagnosis": out.diagnosis_summary,
        "dtc": out.dtc_code,
        "rul_hours": float(out.estimated_rul_hours),
        "severity": out.severity,
        "confidence": int(out.confidence),
        "no_service_needed": out.dtc_code == "DTC_0x00",
        "source": source_tag,
    }

    return cast(
        AgentOperationalState,
        {
            **state,
            "diagnosis_findings": findings,
            "llm_call_count": llm_calls,
            "execution_trace": trace,
        },
    )


def check_sap_inventory_node(state: AgentOperationalState) -> AgentOperationalState:
    """
    Node 3 (Deterministic Data Tool — 0 LLM calls):
    Menyaring item katalog SAP MM yang relevan dengan DTC diagnosis (TERMASUK multi-model decoys)
    agar LLM Agent 2 benar-benar melakukan penalaran fitment, stok, dan substitusi OEM.
    """
    trace = list(state.get("execution_trace", []))
    trace.append("check_sap_inventory_node")

    diag = state.get("diagnosis_findings") or {}
    dtc = str(diag.get("dtc", "DTC_0x00")).strip()
    catalog = state.get("sap_inventory_catalog") or load_sap_catalog(state)
    unit_model = str(state.get("unit_model", "XCMG XE4000"))

    if dtc == "DTC_0x00":
        candidates: List[Dict[str, Any]] = []
    else:
        # Sertakan seluruh SKU dengan dtc_code yang cocok (termasuk decoy model lain!)
        candidates = [dict(it) for it in catalog if it.get("dtc_code") == dtc]

    compat_in_stock = [
        it for it in candidates if fitment_matches(it, unit_model) and int(it.get("on_hand", 0)) > 0
    ]

    return cast(
        AgentOperationalState,
        {
            **state,
            "sap_inventory_catalog": catalog,
            "candidate_sap_items": candidates,
            "inventory_resolution": {
                "dtc_queried": dtc,
                "unit_model": unit_model,
                "candidate_count": len(candidates),
                "compatible_in_stock_count": len(compat_in_stock),
            },
            "execution_trace": trace,
        },
    )


def synthesize_dispatch_node(state: AgentOperationalState) -> AgentOperationalState:
    """
    Node 4 (LLM Agent 2): Penalaran Alokasi SAP MM, Fitment Model, Spesialisasi Rig & Penjadwalan Shift.
    Menghasilkan vektor kandidat keputusan CSP v^(i) dan work_order_draft backward-compatible.
    """
    trace = list(state.get("execution_trace", []))
    trace.append("synthesize_dispatch_node")

    unit_id = str(state.get("unit_id", "EX-04"))
    unit_model = str(state.get("unit_model", "XCMG XE4000"))
    diag = state.get("diagnosis_findings") or {}
    catalog = state.get("sap_inventory_catalog") or []
    candidates = state.get("candidate_sap_items") or []
    rig_schedule = state.get("rig_schedule_snapshot") or {}
    shift_delays = state.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS
    iteration = int(state.get("iteration", 1))
    llm_model = str(state.get("llm_model") or get_configured_model())
    llm_calls = int(state.get("llm_call_count", 0))
    prev_errors = list(state.get("symbolic_error_trace") or [])

    feedback_block = ""
    if iteration > 1 and prev_errors:
        joined = "\n".join(f"- {e}" for e in prev_errors)
        feedback_block = f"""
PREVIOUS VERIFICATION FEEDBACK (Reflexion Iteration {iteration} — you MUST fix every violation):
{joined}
"""

    dtc = str(diag["dtc"]).strip()
    req_spec = DTC_REQUIRED_SPECIALTY.get(dtc, "NONE")

    prompt = f"""You are Agent 2: Mining Maintenance Logistics, SAP MM Allocation & Mobile Rig Dispatch Planner.
Synthesize the exact procurement mode, SAP SKU allocation, mobile workshop rig assignment, and maintenance shift window based on Agent 1's diagnosis, the SAP inventory candidates, and the mobile rig schedule.

Asset & Verified Diagnosis (from Agent 1):
- Unit ID: {unit_id}
- Excavator Model (M_unit): {unit_model}
- Severity: {diag['severity']}
- DTC Code: {dtc}
- Component: {diag['component']}
- Estimated RUL (hours): {diag['rul_hours']}
- Required Technical Specialty for this DTC: {req_spec}
- Diagnosis Summary: {diag['diagnosis']}

Candidate SAP MM Items for DTC '{dtc}' (CHECK compatible_models vs '{unit_model}' AND on_hand > 0 carefully!):
{_format_catalog_for_prompt(candidates)}

Mobile Workshop Rig Availability & Specialties:
{_format_rigs_for_prompt(rig_schedule)}

Shift Window Delays (hours): {json.dumps(shift_delays)}

Strict Enterprise Dispatch Policies:
1. HEALTHY / OPERATOR DERATE (dtc_code == 'DTC_0x00'):
   - MUST set procurement_mode='NONE', allocated_sku='NULL', assigned_rig='NONE', shift_window='NONE', shift_wait_hours=0.0.
2. SPARE PART HIERARCHY & FITMENT (when dtc_code != 'DTC_0x00'):
   - Only allocate a SKU whose compatible_models includes '{unit_model}' or 'UNIVERSAL' AND has on_hand > 0.
   - Priority 1: If a compatible PRIMARY SKU has on_hand > 0, you MUST choose procurement_mode='PRIMARY' and that SKU.
   - Priority 2: If all compatible PRIMARY SKUs have on_hand == 0, and a compatible OEM_SUBSTITUTE SKU has on_hand > 0, you MUST choose procurement_mode='OEM_SUBSTITUTE' and that substitute SKU.
   - Priority 3 (Total Stockout): If NO compatible PRIMARY or OEM_SUBSTITUTE SKU has on_hand > 0, you MUST set procurement_mode='EMERGENCY_PO', allocated_sku='NULL', assigned_rig='HELD_AT_WORKSHOP', shift_window='IMMEDIATE', shift_wait_hours=0.0.
3. RIG SPECIALTY, AVAILABILITY & RUL SAFETY MARGIN (when procurement_mode is PRIMARY or OEM_SUBSTITUTE):
   - You MUST assign an active rig (RIG_ALPHA, RIG_BETA, or RIG_DELTA) whose specialties include '{req_spec}'.
   - The chosen shift_window MUST be in that rig's available_shifts list AND NOT 'NONE'.
   - Safety Margin: shift_wait_hours MUST satisfy shift_wait_hours <= 0.5 * estimated_rul_hours (i.e. <= {round(0.5 * float(diag['rul_hours']), 2)} hours).
   - Set shift_wait_hours to the exact delay from Shift Window Delays for your chosen shift_window.
{feedback_block}
Return a valid JSON object matching the DispatchPlanOutput schema."""

    try:
        out = generate_structured(
            prompt,
            DispatchPlanOutput,
            temperature=0.0,
            model=llm_model,
            call_context={"node": "synthesize_dispatch_node", "unit_id": unit_id, "iteration": iteration},
        )
        llm_calls += 1
    except LLMClientError:
        if not state.get("allow_offline_fallback", False):
            raise
        out = _fallback_dispatch(unit_model, diag, catalog, rig_schedule, shift_delays)

    wait_hours = (
        float(shift_delays[out.shift_window])
        if out.shift_window in shift_delays
        else float(out.shift_wait_hours)
    )

    candidate = CandidateDecision(
        severity=diag["severity"],
        dtc_code=dtc,
        component=diag["component"],
        estimated_rul_hours=float(diag["rul_hours"]),
        procurement_mode=out.procurement_mode,
        allocated_sku=out.allocated_sku,
        assigned_rig=out.assigned_rig,
        shift_window=out.shift_window,
        shift_wait_hours=wait_hours,
        diagnosis_summary=diag["diagnosis"],
        operator_alert=out.operator_alert,
        technical_justification=out.technical_justification,
        confidence=int(diag.get("confidence", 92)),
    ).model_dump()

    wo_draft, spare_parts = build_work_order_from_decision(
        unit_id=unit_id,
        unit_model=unit_model,
        decision=candidate,
        catalog=catalog,
        rig_schedule=rig_schedule,
        fail_safe=False,
    )

    return cast(
        AgentOperationalState,
        {
            **state,
            "candidate_decision": candidate,
            "work_order_draft": wo_draft,
            "spare_parts": spare_parts,
            "llm_call_count": llm_calls,
            "execution_trace": trace,
        },
    )


def chat_reasoning_engine(query: str, state: AgentOperationalState) -> str:
    """Node 5 / Endpoint: Conversational Copilot Q&A grounded in verified Neuro-Symbolic state."""
    unit_id = str(state.get("unit_id", "EX-04"))
    unit_model = str(state.get("unit_model", "XCMG XE4000"))
    obs = state.get("telemetry_observation") or {}
    decision = state.get("candidate_decision") or {}
    diag = state.get("diagnosis_findings") or {}
    wo = state.get("work_order_draft") or {}
    cmsi = float(state.get("cmsi_score", obs.get("cmsi_display_100", 0.0)))
    csp_ok = state.get("csp_satisfied", True)
    fail_safe = bool(state.get("fail_safe_triggered", False))
    iters = len(state.get("reflexion_history") or [])

    prompt = f"""You are TerraCortex Operations Copilot, an expert Mining Equipment Reliability & Maintenance AI Engineer.
Answer the superintendent's question concisely and accurately, grounded strictly in the verified Neuro-Symbolic diagnostic state below.

CRITICAL LANGUAGE RULE:
- Mirror the exact language of the user's question (Indonesian -> Indonesian, English -> English).
- Never contradict the verified work order or CSP decision below.

Verified Asset & Neuro-Symbolic State:
- Unit: {unit_id} ({unit_model})
- CMSI_100: {cmsi} / 100
- Ground Strata: {obs.get('predicted_strata_name', 'N/A')} (E[W_strata]={obs.get('expected_strata', 'N/A')})
- Anomaly Ratio alpha_t: {obs.get('alpha_t', 'N/A')} | Oil Temp: {obs.get('oil_temp_c', 'N/A')} C | Cavitation: {obs.get('cavitation_energy_db', 'N/A')} dB
- Verified Severity: {decision.get('severity', diag.get('severity', 'N/A'))}
- Verified DTC: {decision.get('dtc_code', diag.get('dtc', 'N/A'))}
- Component: {decision.get('component', diag.get('component', 'N/A'))}
- Estimated RUL: {decision.get('estimated_rul_hours', diag.get('rul_hours', 'N/A'))} hours
- Procurement Mode: {decision.get('procurement_mode', 'N/A')} | Allocated SKU: {decision.get('allocated_sku', wo.get('part_sap_code', 'N/A'))}
- Assigned Rig: {wo.get('assigned_rig', decision.get('assigned_rig', 'N/A'))}
- Shift Window: {wo.get('shift_window', decision.get('shift_window', 'N/A'))}
- Operator Alert: {wo.get('operator_alert', decision.get('operator_alert', 'N/A'))}
- CSP Verified: {csp_ok} (Reflexion iterations: {iters}, Fail-Safe triggered: {fail_safe})

Superintendent Question:
{query}

Provide a clear, executive-ready engineering response."""

    try:
        return generate_text(
            prompt,
            temperature=0.2,
            model=state.get("llm_model"),
            call_context={"node": "chat_reasoning_engine", "unit_id": unit_id},
        )
    except LLMClientError as exc:
        logger.warning("Chat LLM call failed, returning structured grounded summary: %s", exc)
        return (
            f"Unit {unit_id} ({unit_model}) — Status: {wo.get('status', 'VERIFIED')} | "
            f"DTC: {wo.get('dtc', 'N/A')} | Rig: {wo.get('assigned_rig', 'N/A')} | "
            f"Shift: {wo.get('shift_window', 'N/A')} | Directive: {wo.get('operator_alert', 'N/A')}"
        )
