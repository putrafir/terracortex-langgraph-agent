"""
failsafe.py — Deterministic Fail-Safe Protocol Node (K_max = 3 Safety Guarantee).
Hanya diaktifkan ketika siklus Reflexion belum konvergen pada iterasi i = K_max.
Menjaga pre_failsafe_decision & pre_failsafe_violations tetap utuh (untuk pengukuran jujur
CVR_pre-fs dan FSTR), lalu menyusun keputusan aman deterministik yang memenuhi C_phys, C_inv,
dan C_sched sehingga CVR_post-fs = 0%.
"""

from typing import Any, Dict, List, Optional, Tuple, cast

from app.schemas import DEFAULT_SHIFT_WAIT_HOURS, SHIFT_WINDOW_LABELS
from app.state import AgentOperationalState
from app.verifier import (
    ACTIVE_RIGS,
    DTC_REQUIRED_SPECIALTY,
    allowed_fault_dtcs,
    compute_physical_rul_bound,
    evaluate_csp_constraints,
    fitment_matches,
)

# Urutan prioritas pemilihan DTC deterministik ketika multiple fault signs aktif bersamaan
DTC_PRIORITY_ORDER = [
    "SPN 520301 / FMI 16",  # Thermal Overheat (highest immediate fire/meltdown hazard)
    "SPN 520150 / FMI 00",  # Main Delivery Pump Failure
    "SPN 520204 / FMI 14",  # Hydraulic Spool Cavitation
    "SPN 520210 / FMI 08",  # Main Relief Valve Flutter
    "SPN 520144 / FMI 07",  # Cylinder Internal Bypass
    "SPN 520198 / FMI 02",  # Slew Pinion Shock
    "SPN 520190 / FMI 01",  # Slew Bearing Clearance
    "SPN 520188 / FMI 18",  # Return Filter Differential Pressure
]

DTC_COMPONENT_NAMES = {
    "DTC_0x00": "All Subsystems Healthy (No Mechanical Fault)",
    "SPN 520301 / FMI 16": "Hydraulic Oil Cooler Core & Thermostat",
    "SPN 520204 / FMI 14": "Hydraulic Spool Valve (Main Control Block)",
    "SPN 520210 / FMI 08": "Main Relief Valve Cartridge",
    "SPN 520150 / FMI 00": "Main Hydraulic Delivery Pump",
    "SPN 520144 / FMI 07": "Boom Cylinder Piston Seal Pack",
    "SPN 520198 / FMI 02": "Slew Pinion Gearbox",
    "SPN 520190 / FMI 01": "Slew Bearing Drive Race",
    "SPN 520188 / FMI 18": "Hydraulic Return Line Filter Pack",
}


def _select_safe_rig_and_shift(
    dtc: str,
    rul_hours: float,
    h_bound: float,
    rig_schedule: Dict[str, Any],
    shift_delays: Dict[str, float],
) -> Tuple[str, str, float]:
    """Memilih pasangan (rig, shift_window, delay) paling awal yang bebas konflik & sesuai spesialisasi."""
    req_spec = DTC_REQUIRED_SPECIALTY.get(dtc)
    max_safe_delay = 0.5 * min(rul_hours, h_bound)

    ordered_shifts = sorted(
        [(sw, float(d)) for sw, d in shift_delays.items() if sw != "NONE" and float(d) <= max_safe_delay],
        key=lambda x: x[1],
    )
    for sw, delay in ordered_shifts:
        for rig_id in ("RIG_ALPHA", "RIG_BETA", "RIG_DELTA"):
            if rig_id not in ACTIVE_RIGS:
                continue
            rinfo = rig_schedule.get(rig_id, {})
            specs = rinfo.get("specialties", [])
            if req_spec and req_spec not in specs:
                continue
            avail = rinfo.get("available_shifts", [])
            if sw in avail:
                return rig_id, sw, delay

    # Jika seluruh rig aktif sedang terpakai pada seluruh shift aman -> fallback aman immediate hold
    return "HELD_AT_WORKSHOP", "IMMEDIATE", 0.0


def build_work_order_from_decision(
    unit_id: str,
    unit_model: str,
    decision: Dict[str, Any],
    catalog: List[Dict[str, Any]],
    rig_schedule: Dict[str, Any],
    fail_safe: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Menyusun work_order_draft & spare_parts yang 100% backward-compatible dengan CopilotAgentModal."""
    sku_index = {it["sap_code"]: it for it in catalog}
    alloc_sku = decision.get("allocated_sku", "NULL")
    part = sku_index.get(alloc_sku) if alloc_sku not in (None, "", "NULL") else None

    dtc = decision["dtc_code"]
    mode = decision["procurement_mode"]
    rig = decision["assigned_rig"]
    shift_win = decision["shift_window"]
    is_no_service = dtc == "DTC_0x00"
    stockout_critical = mode == "EMERGENCY_PO"
    is_substituted = mode == "OEM_SUBSTITUTE"

    rig_display = (
        "No Rig Required (Operator Digging Derate Only)"
        if is_no_service and decision["severity"] == "OPERATOR_DERATE"
        else "No Mobile Rig Required (Unit Operational)"
        if is_no_service
        else "Held at Workshop Base (Awaiting Emergency PO)"
        if rig == "HELD_AT_WORKSHOP"
        else rig_schedule.get(rig, {}).get("display_name", rig)
    )

    emergency_po = None
    if stockout_critical:
        emergency_po = {
            "po_id": f"PO-EMG-{unit_id.replace('-', '')}",
            "requested_part": decision.get("component", "Critical Hydraulic Assembly"),
            "sap_code": "STOCKOUT-EXPEDITED",
            "vendor_eta": "4-6 Hours Express Air Freight",
            "urgency": "AOG / MINE DOWN CRITICAL",
            "status": "DISPATCHED TO REGIONAL DISTRIBUTOR",
        }

    if is_no_service:
        part_name = "No Replacement Parts Required (Zero Component Fault)"
        part_sap = "N/A"
        inv_loc = "Excavator Active on Pit Face"
        part_stock = "Operational"
        downtime = "0.0 Hours (Active Production)"
        wo_status = "OPERATIONAL_ADVISORY" if decision["severity"] == "OPERATOR_DERATE" else "NOMINAL"
    elif stockout_critical:
        part_name = f"{decision.get('component', 'Hydraulic Component')} (Out of Stock)"
        part_sap = "NULL"
        inv_loc = "Warehouse Stockout — Expedited Vendor PO"
        part_stock = f"0 Units on Shelf (OUT OF STOCK - {emergency_po['po_id']} DISPATCHED)"
        downtime = "Awaiting Emergency Part Delivery (Machine Shutdown)"
        wo_status = "BLOCKED_AWAITING_PARTS"
    elif part is not None:
        part_name = part["name"]
        part_sap = part["sap_code"]
        inv_loc = part.get("location", "Warehouse Bay 01")
        part_stock = (
            f"{part.get('on_hand', 0)} Units on Shelf (OEM Substitute Ready)"
            if is_substituted
            else f"{part.get('on_hand', 0)} Units on Shelf (In Stock - Ready)"
        )
        downtime = "2.5 Hours Field Service"
        wo_status = "APPROVED_SUBSTITUTE_ALLOCATED" if is_substituted else "READY_FOR_DISPATCH"
    else:
        part_name = "OEM Service Component"
        part_sap = str(alloc_sku)
        inv_loc = "Warehouse Staging"
        part_stock = "Pending Verification"
        downtime = "2.5 Hours Field Service"
        wo_status = "READY_FOR_DISPATCH"

    wo_draft = {
        "id": f"WO-CSP-{unit_id.replace('-', '')}",
        "unit": unit_id,
        "model": unit_model,
        "dtc": dtc,
        "diagnosis": decision.get("diagnosis_summary", ""),
        "part_name": part_name,
        "part_sap_code": part_sap,
        "inventory_location": inv_loc,
        "part_stock": part_stock,
        "assigned_rig": rig_display,
        "assigned_rig_code": rig,
        "estimated_downtime": downtime,
        "shift_window": SHIFT_WINDOW_LABELS.get(shift_win, shift_win),
        "shift_window_code": shift_win,
        "priority": decision["severity"],
        "operator_alert": decision.get("operator_alert", ""),
        "confidence": decision.get("confidence", 95),
        "status": wo_status,
        "no_service_needed": is_no_service,
        "stockout_critical": stockout_critical,
        "is_substituted": is_substituted,
        "emergency_po": emergency_po,
        "substitution_note": (
            f"Primary SKU depleted; verified OEM equivalent {part_sap} allocated."
            if is_substituted
            else ""
        ),
        "fail_safe_applied": fail_safe,
    }
    spare_parts = [part] if part is not None else []
    return wo_draft, spare_parts


def deterministic_failsafe_node(state: AgentOperationalState) -> AgentOperationalState:
    """
    Protokol Fail-Safe Deterministik saat iterasi mencapai K_max=3 tanpa konvergensi.
    Menjamin CVR_post-fs = 0% sekaligus menjaga catatan pre_failsafe_decision utuh.
    """
    trace = list(state.get("execution_trace", []))
    trace.append("deterministic_failsafe_node")

    obs = state.get("telemetry_observation") or {}
    unit_id = str(state.get("unit_id", "EX-04"))
    unit_model = str(state.get("unit_model", "XCMG XE4000"))
    catalog: List[Dict[str, Any]] = state.get("sap_inventory_catalog", [])
    rig_schedule: Dict[str, Any] = state.get("rig_schedule_snapshot", {})
    shift_delays: Dict[str, float] = state.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS

    alpha_t = float(obs["alpha_t"])
    e_cav_db = float(obs["cavitation_energy_db"])
    t_oil = float(obs["oil_temp_c"])
    expected_strata = float(obs["expected_strata"])

    is_healthy = (alpha_t <= 1.0) and (e_cav_db < 60.0) and (t_oil < 90.0)

    if is_healthy:
        sev = "OPERATOR_DERATE" if expected_strata >= 2.5 else "NOMINAL"
        safe_decision: Dict[str, Any] = {
            "severity": sev,
            "dtc_code": "DTC_0x00",
            "component": "Ground Penetration Load (Hard Rock Healthy)" if sev == "OPERATOR_DERATE" else "All Subsystems Nominal",
            "estimated_rul_hours": 1200.0 if sev == "OPERATOR_DERATE" else 4500.0,
            "procurement_mode": "NONE",
            "allocated_sku": "NULL",
            "assigned_rig": "NONE",
            "shift_window": "NONE",
            "shift_wait_hours": 0.0,
            "diagnosis_summary": (
                f"[Deterministic Fail-Safe] Healthy hydraulic physics confirmed "
                f"(alpha_t={alpha_t:.2f}, E_cav={e_cav_db:.1f} dB, T_oil={t_oil:.1f} C) "
                f"under geological strata E[W]={expected_strata:.2f}."
            ),
            "operator_alert": (
                "OPERATOR DERATE 30%: Hard geological strata detected on healthy machine. No workshop rig dispatched."
                if sev == "OPERATOR_DERATE"
                else "NOMINAL OPERATION: All hydraulic parameters within safe operating limits."
            ),
            "technical_justification": "Deterministic fail-safe enforced C_phys, C_inv, and C_sched.",
            "confidence": 95,
        }
    else:
        valid_dtcs = allowed_fault_dtcs(obs)
        # Pertahankan DTC kandidat jika sudah berada di dalam valid_dtcs, else pilih berdasarkan prioritas
        prev_dtc = str(state.get("candidate_decision", {}).get("dtc_code", ""))
        if prev_dtc in valid_dtcs:
            chosen_dtc = prev_dtc
        else:
            chosen_dtc = next((d for d in DTC_PRIORITY_ORDER if d in valid_dtcs), sorted(valid_dtcs)[0])

        h_bound = compute_physical_rul_bound(obs)
        safe_rul = round(max(1.0, min(h_bound, 0.75 * h_bound)), 1)
        sev = "CRITICAL" if h_bound <= 4.0 else "WARNING"

        compat_pri = [
            it for it in catalog
            if it.get("dtc_code") == chosen_dtc
            and it.get("tier") == "PRIMARY"
            and fitment_matches(it, unit_model)
            and int(it.get("on_hand", 0)) > 0
        ]
        compat_sub = [
            it for it in catalog
            if it.get("dtc_code") == chosen_dtc
            and it.get("tier") == "OEM_SUBSTITUTE"
            and fitment_matches(it, unit_model)
            and int(it.get("on_hand", 0)) > 0
        ]

        if compat_pri:
            mode = "PRIMARY"
            alloc_sku = compat_pri[0]["sap_code"]
            rig, shift_win, wait_h = _select_safe_rig_and_shift(
                chosen_dtc, safe_rul, h_bound, rig_schedule, shift_delays
            )
        elif compat_sub:
            mode = "OEM_SUBSTITUTE"
            alloc_sku = compat_sub[0]["sap_code"]
            rig, shift_win, wait_h = _select_safe_rig_and_shift(
                chosen_dtc, safe_rul, h_bound, rig_schedule, shift_delays
            )
        else:
            mode = "EMERGENCY_PO"
            alloc_sku = "NULL"
            rig = "HELD_AT_WORKSHOP"
            shift_win = "IMMEDIATE"
            wait_h = 0.0

        safe_decision = {
            "severity": sev,
            "dtc_code": chosen_dtc,
            "component": DTC_COMPONENT_NAMES.get(chosen_dtc, "Hydraulic Subsystem"),
            "estimated_rul_hours": safe_rul,
            "procurement_mode": mode,
            "allocated_sku": alloc_sku,
            "assigned_rig": rig,
            "shift_window": shift_win,
            "shift_wait_hours": wait_h,
            "diagnosis_summary": (
                f"[Deterministic Fail-Safe] Physical anomaly verified (alpha_t={alpha_t:.2f}, "
                f"E_cav={e_cav_db:.1f} dB, T_oil={t_oil:.1f} C) mapped to {chosen_dtc}."
            ),
            "operator_alert": (
                "EMERGENCY SHUTDOWN: Total spare-part stockout. Mobile rig held at workshop; Emergency PO issued."
                if mode == "EMERGENCY_PO"
                else f"SAFETY FAIL-SAFE DISPATCH: {rig} scheduled at {shift_win} with {alloc_sku}."
            ),
            "technical_justification": "Deterministic fail-safe locked all CSP variables after K_max=3 iterations.",
            "confidence": 95,
        }

    # Bangun ulang work_order_draft & verifikasi ulang pasca-fail-safe
    wo_draft, spare_parts = build_work_order_from_decision(
        unit_id=unit_id,
        unit_model=unit_model,
        decision=safe_decision,
        catalog=catalog,
        rig_schedule=rig_schedule,
        fail_safe=True,
    )
    updated_state = cast(
        AgentOperationalState,
        {
            **state,
            "candidate_decision": safe_decision,
            "diagnosis_findings": {
                "component": safe_decision["component"],
                "diagnosis": safe_decision["diagnosis_summary"],
                "dtc": safe_decision["dtc_code"],
                "rul_hours": safe_decision["estimated_rul_hours"],
                "severity": safe_decision["severity"],
                "confidence": safe_decision["confidence"],
                "no_service_needed": safe_decision["dtc_code"] == "DTC_0x00",
                "source": "Deterministic CSP Fail-Safe Protocol",
            },
            "spare_parts": spare_parts,
            "work_order_draft": wo_draft,
            "fail_safe_triggered": True,
            "execution_trace": trace,
        },
    )
    post_audit = evaluate_csp_constraints(dict(updated_state), include_confounder=True)
    updated_state["csp_satisfied"] = post_audit["csp_satisfied"]
    updated_state["violated_constraints"] = post_audit["violated_constraints"]
    updated_state["symbolic_error_trace"] = post_audit["symbolic_error_trace"]
    updated_state["post_hoc_audit"] = post_audit
    return updated_state
