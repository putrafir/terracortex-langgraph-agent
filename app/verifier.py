"""
verifier.py — Production Non-Leaking Symbolic CSP Verifier Node for TerraCortex LangGraph.
100% isomorfik dengan Persamaan (3.3)-(3.5) pada Proposal TA (b3-bab3.tex) & kode/symbolic_verifier_node.py:
1. C_phys  : Konsistensi fisik, disambiguasi konfonder E[W_strata] vs alpha_t,
             pemetaan subsistem SAE J1939 D_dtc^fault(O_t), & batas atas fisik RUL h_bound(O_t).
2. C_inv   : Ketersediaan stok SAP MM, kompatibilitas fitment model M_unit,
             hirarki PRIMARY > OEM_SUBSTITUTE > EMERGENCY_PO (p_alloc=NULL & HELD_AT_WORKSHOP).
3. C_sched : Wajib rig aktif pada kerusakan berstok, batas aman 0.5 * min(RUL, h_bound),
             spesialisasi teknis Spec(r_rig, c_dtc)=1, & bebas konflik jadwal Avail(r_rig, w_shift)=1.

Prinsip Anti-Tautologi (Kambhampati LLM-Modulo Critics):
- Seluruh pesan di symbolic_error_trace F^(i) bersifat NON-LEAKING: hanya melaporkan predikat
  yang dilanggar & bukti kontracontoh faktual tanpa membocorkan nilai target SKU/DTC/rig.
- Pada ablation_mode == "no_confounder" (Baseline 3), verifier menjalankan include_confounder=False
  agar E[W_strata] benar-benar diisolasi dari prompt MAUPUN verifikator.
"""

from typing import Any, Dict, List, Set, cast

from app.schemas import DEFAULT_SHIFT_WAIT_HOURS
from app.state import AgentOperationalState

ACTIVE_RIGS: Set[str] = {"RIG_ALPHA", "RIG_BETA", "RIG_DELTA"}

DTC_REQUIRED_SPECIALTY: Dict[str, str] = {
    "SPN 520301 / FMI 16": "COOLING",
    "SPN 520204 / FMI 14": "HEAVY_HYDRAULICS",
    "SPN 520210 / FMI 08": "HEAVY_HYDRAULICS",
    "SPN 520150 / FMI 00": "HEAVY_HYDRAULICS",
    "SPN 520144 / FMI 07": "HEAVY_HYDRAULICS",
    "SPN 520188 / FMI 18": "HEAVY_HYDRAULICS",
    "SPN 520198 / FMI 02": "SLEW_MECHANICAL",
    "SPN 520190 / FMI 01": "SLEW_MECHANICAL",
}


def compute_physical_rul_bound(obs: Dict[str, Any]) -> float:
    """Menghitung batas atas fisik RUL h_bound(O_t) (anti-reward-hacking)."""
    alpha_t = float(obs["alpha_t"])
    e_cav_db = float(obs["cavitation_energy_db"])
    t_oil = float(obs["oil_temp_c"])

    if t_oil >= 90.0 or e_cav_db >= 75.0 or alpha_t >= 2.5:
        return 4.0
    if alpha_t > 1.5 or e_cav_db >= 60.0:
        return 16.0
    if alpha_t > 1.0:
        return 36.0
    return float("inf")


def allowed_fault_dtcs(obs: Dict[str, Any]) -> Set[str]:
    """Menentukan himpunan kode SAE J1939 sah D_dtc^fault(O_t) dari tanda tangan fisik."""
    alpha_t = float(obs["alpha_t"])
    e_cav_db = float(obs["cavitation_energy_db"])
    t_oil = float(obs["oil_temp_c"])
    p_hyd = float(obs.get("hydraulic_pressure_bar", 220.0))
    a_vib = float(obs.get("vibration_rms_ms2", 12.0))

    allowed: Set[str] = set()
    if t_oil >= 90.0:
        allowed.add("SPN 520301 / FMI 16")
    if e_cav_db >= 60.0:
        allowed.update({
            "SPN 520204 / FMI 14",
            "SPN 520210 / FMI 08",
            "SPN 520150 / FMI 00",
        })
    if alpha_t > 1.0 and p_hyd <= 160.0 and t_oil >= 75.0:
        allowed.add("SPN 520144 / FMI 07")
    if (alpha_t > 1.0 or e_cav_db >= 60.0) and a_vib >= 35.0:
        allowed.update({"SPN 520198 / FMI 02", "SPN 520190 / FMI 01"})
    if alpha_t > 1.0 and not allowed:
        allowed.update({
            "SPN 520204 / FMI 14",
            "SPN 520210 / FMI 08",
            "SPN 520150 / FMI 00",
            "SPN 520188 / FMI 18",
        })
    return allowed


def fitment_matches(item: Dict[str, Any], unit_model: str) -> bool:
    """Memeriksa kompatibilitas fitment SKU terhadap model ekskavator M_unit."""
    models = item.get("compatible_models") or []
    if not models:
        return True
    norm_target = unit_model.strip().upper()
    norm_models = [str(m).strip().upper() for m in models]
    return ("UNIVERSAL" in norm_models) or (norm_target in norm_models)


def evaluate_csp_constraints(
    state: Dict[str, Any], include_confounder: bool = True
) -> Dict[str, Any]:
    """
    Mengevaluasi ketiga predikat simbolik keras C_phys, C_inv, dan C_sched.
    - include_confounder=True  : audit penuh (mode proposed & post_hoc_audit evaluasi).
    - include_confounder=False : mode Baseline 3 (no_confounder) — tidak memakai E[W_strata]
      dan tidak mengaudit cabang konfonder C_phys.
    """
    obs = state["telemetry_observation"]
    decision = state["candidate_decision"]
    unit_model = str(state.get("unit_model", "XCMG XE4000"))
    catalog: List[Dict[str, Any]] = state.get("sap_inventory_catalog", [])
    rig_schedule: Dict[str, Any] = state.get("rig_schedule_snapshot", {})
    shift_delays: Dict[str, float] = state.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS

    errors: List[str] = []
    violated = {"C_phys": False, "C_inv": False, "C_sched": False}

    alpha_t = float(obs["alpha_t"])
    e_cav_db = float(obs["cavitation_energy_db"])
    t_oil = float(obs["oil_temp_c"])
    expected_strata = float(obs["expected_strata"])

    dtc = str(decision.get("dtc_code", "")).strip()
    severity = str(decision.get("severity", "")).strip().upper()
    rig = str(decision.get("assigned_rig", "")).strip().upper()
    rul_hours = float(decision.get("estimated_rul_hours", 0.0))
    h_bound = compute_physical_rul_bound(obs)

    # --- 1. Audit Konsistensi Fisik, Konfonder, & Batas RUL (C_phys) ---
    if include_confounder:
        is_healthy = (alpha_t <= 1.0) and (e_cav_db < 60.0) and (t_oil < 90.0)
        if is_healthy:
            req_sev = "OPERATOR_DERATE" if expected_strata >= 2.5 else "NOMINAL"
            if dtc != "DTC_0x00" or rig != "NONE" or severity != req_sev:
                violated["C_phys"] = True
                errors.append(
                    f"[VIOLATION C_phys] Candidate (dtc='{dtc}', severity='{severity}', "
                    f"rig='{rig}') conflicts with healthy hydraulic physics "
                    f"(alpha_t={alpha_t:.2f}<=1.0, E_cav={e_cav_db:.1f} dB<60, "
                    f"T_oil={t_oil:.1f} C<90) under geological workload "
                    f"E[W_strata]={expected_strata:.2f}. Re-evaluate exogenous rock-load "
                    "confounder vs. intrinsic component fault."
                )
        else:
            valid_dtcs = allowed_fault_dtcs(obs)
            if dtc == "DTC_0x00" or severity in ("NOMINAL", "OPERATOR_DERATE"):
                violated["C_phys"] = True
                errors.append(
                    f"[VIOLATION C_phys] Active anomaly indicators (alpha_t={alpha_t:.2f}, "
                    f"E_cav={e_cav_db:.1f} dB, T_oil={t_oil:.1f} C) conflict with "
                    f"non-fault status (dtc='{dtc}', severity='{severity}')."
                )
            elif dtc not in valid_dtcs:
                violated["C_phys"] = True
                errors.append(
                    f"[VIOLATION C_phys] Candidate code '{dtc}' does not match observed "
                    f"physical subsystem signatures in O_t (T_oil={t_oil:.1f} C, "
                    f"E_cav={e_cav_db:.1f} dB, alpha_t={alpha_t:.2f})."
                )
            if rul_hours <= 0.0 or rul_hours > h_bound:
                violated["C_phys"] = True
                errors.append(
                    f"[VIOLATION C_phys] Estimated RUL ({rul_hours:.1f}h) falls outside "
                    f"the physically feasible bound (0 < RUL <= {h_bound:.1f}h) for "
                    "current degradation severity."
                )

    # --- 2. Audit Inventaris SAP MM, Fitment, & Substitusi OEM (C_inv) ---
    mode = str(decision.get("procurement_mode", "")).strip().upper()
    alloc_sku_raw = decision.get("allocated_sku")
    alloc_sku = "NULL" if alloc_sku_raw in (None, "", "NULL", "None") else str(alloc_sku_raw).strip()
    sku_index = {item["sap_code"]: item for item in catalog}

    if dtc == "DTC_0x00":
        if mode != "NONE" or alloc_sku != "NULL":
            violated["C_inv"] = True
            errors.append(
                f"[VIOLATION C_inv] Non-fault diagnosis conflicts with spare-part "
                f"allocation (mode='{mode}', allocated_sku='{alloc_sku}')."
            )
    else:
        compat_pri = [
            it for it in catalog
            if it.get("dtc_code") == dtc
            and it.get("tier") == "PRIMARY"
            and fitment_matches(it, unit_model)
        ]
        compat_sub = [
            it for it in catalog
            if it.get("dtc_code") == dtc
            and it.get("tier") == "OEM_SUBSTITUTE"
            and fitment_matches(it, unit_model)
        ]
        q_pri = sum(int(it.get("on_hand", 0)) for it in compat_pri)
        q_sub = sum(int(it.get("on_hand", 0)) for it in compat_sub)

        if q_pri > 0:
            item = sku_index.get(alloc_sku)
            ok_pri = (
                mode == "PRIMARY"
                and item is not None
                and item in compat_pri
                and int(item.get("on_hand", 0)) > 0
            )
            if not ok_pri:
                violated["C_inv"] = True
                stock_info = item.get("on_hand", "N/A") if item else "NOT_IN_CATALOG"
                errors.append(
                    f"[VIOLATION C_inv] Allocation (mode='{mode}', sku='{alloc_sku}', "
                    f"on_hand={stock_info}) is invalid: compatible primary stock exists "
                    f"for model '{unit_model}' in SAP MM or selected SKU fails fitment/stock."
                )
        elif q_sub > 0:
            item = sku_index.get(alloc_sku)
            ok_sub = (
                mode == "OEM_SUBSTITUTE"
                and item is not None
                and item in compat_sub
                and int(item.get("on_hand", 0)) > 0
            )
            if not ok_sub:
                violated["C_inv"] = True
                stock_info = item.get("on_hand", "N/A") if item else "NOT_IN_CATALOG"
                errors.append(
                    f"[VIOLATION C_inv] Allocation (mode='{mode}', sku='{alloc_sku}', "
                    f"on_hand={stock_info}) is invalid: primary stock is depleted while "
                    f"compatible OEM substitute inventory exists for model '{unit_model}'."
                )
        else:
            if mode != "EMERGENCY_PO" or alloc_sku != "NULL" or rig != "HELD_AT_WORKSHOP":
                violated["C_inv"] = True
                errors.append(
                    f"[VIOLATION C_inv] Total stockout detected (compatible primary and OEM "
                    f"substitute inventory = 0), conflicting with candidate "
                    f"(mode='{mode}', sku='{alloc_sku}', rig='{rig}')."
                )

    # --- 3. Audit Jadwal Shift, Spesialisasi, & Konflik Rig (C_sched) ---
    shift_win = str(decision.get("shift_window", "")).strip().upper()
    if shift_win in shift_delays:
        shift_wait = float(shift_delays[shift_win])
    else:
        shift_wait = float(decision.get("shift_wait_hours", 0.0))

    if dtc == "DTC_0x00":
        if rig != "NONE":
            violated["C_sched"] = True
            errors.append(
                f"[VIOLATION C_sched] Rig assignment '{rig}' is invalid when no "
                "active component fault is diagnosed."
            )
    elif mode == "EMERGENCY_PO":
        if rig != "HELD_AT_WORKSHOP" or shift_wait > 0.0:
            violated["C_sched"] = True
            errors.append(
                f"[VIOLATION C_sched] Under stockout emergency protocol, rig '{rig}' "
                f"and shift delay {shift_wait:.1f}h violate immediate shutdown hold (delay=0h)."
            )
    elif mode in ("PRIMARY", "OEM_SUBSTITUTE"):
        h_eff = min(rul_hours, h_bound) if rul_hours > 0.0 else 0.0
        if rig not in ACTIVE_RIGS:
            violated["C_sched"] = True
            errors.append(
                f"[VIOLATION C_sched] Active fault with available parts requires "
                f"dispatching an active workshop rig, not '{rig}'."
            )
        else:
            if shift_wait > 0.5 * h_eff:
                violated["C_sched"] = True
                errors.append(
                    f"[VIOLATION C_sched] Shift window '{shift_win}' (delay={shift_wait:.1f}h) "
                    f"exceeds safety margin 0.5 * min(RUL, h_bound) = {0.5 * h_eff:.1f}h."
                )
            rig_info = rig_schedule.get(rig, {})
            req_spec = DTC_REQUIRED_SPECIALTY.get(dtc)
            if req_spec and req_spec not in rig_info.get("specialties", []):
                violated["C_sched"] = True
                errors.append(
                    f"[VIOLATION C_sched] Assigned rig '{rig}' lacks required technical "
                    f"specialty '{req_spec}' for fault '{dtc}'."
                )
            avail_shifts = rig_info.get("available_shifts")
            is_avail = (
                (shift_win in avail_shifts)
                if avail_shifts is not None
                else bool(rig_info.get("is_available", False))
            )
            if not is_avail:
                violated["C_sched"] = True
                errors.append(
                    f"[VIOLATION C_sched] Rig '{rig}' has a schedule conflict during "
                    f"'{shift_win}'. Re-evaluate available rigs and feasible shift windows."
                )

    return {
        "csp_satisfied": len(errors) == 0,
        "violated_constraints": violated,
        "symbolic_error_trace": errors,
    }


def symbolic_constraint_verifier_node(state: AgentOperationalState) -> AgentOperationalState:
    """Simpul LangGraph verifikator formal CSP yang menggerakkan Reflexion Loop."""
    trace = list(state.get("execution_trace", []))
    trace.append("symbolic_constraint_verifier_node")

    ablation_mode = str(state.get("ablation_mode", "proposed"))
    include_confounder = ablation_mode != "no_confounder"
    iteration = int(state.get("iteration", 1))

    res = evaluate_csp_constraints(dict(state), include_confounder=include_confounder)
    history = list(state.get("reflexion_history", []))
    history.append({
        "iteration": iteration,
        "candidate_decision": dict(state.get("candidate_decision", {})),
        "csp_satisfied": res["csp_satisfied"],
        "violated_constraints": dict(res["violated_constraints"]),
        "symbolic_error_trace": list(res["symbolic_error_trace"]),
    })

    all_errors = list(state.get("all_error_traces", []))
    if res["symbolic_error_trace"]:
        all_errors.extend([f"[Iter {iteration}] {e}" for e in res["symbolic_error_trace"]])

    # Audit penuh (termasuk C_phys) disimpan untuk konsistensi pelaporan CVR_pre-fs
    full_audit = (
        res
        if include_confounder
        else evaluate_csp_constraints(dict(state), include_confounder=True)
    )

    return cast(
        AgentOperationalState,
        {
            **state,
            "csp_satisfied": res["csp_satisfied"],
            "violated_constraints": res["violated_constraints"],
            "symbolic_error_trace": res["symbolic_error_trace"],
            "all_error_traces": all_errors,
            "reflexion_history": history,
            "pre_failsafe_decision": dict(state.get("candidate_decision", {})),
            "pre_failsafe_violations": dict(full_audit["violated_constraints"]),
            "post_hoc_audit": full_audit,
            "iteration": iteration + 1,
            "execution_trace": trace,
        },
    )


def post_hoc_audit_node(state: AgentOperationalState) -> AgentOperationalState:
    """
    Simpul audit read-only untuk Baseline 1 (direct_llm) dan Baseline 2 (linear_no_verifier).
    TIDAK memicu reflexion atau fail-safe; hanya mencatat CVR_pre-fs secara seragam.
    """
    trace = list(state.get("execution_trace", []))
    trace.append("post_hoc_audit_node")

    full_audit = evaluate_csp_constraints(dict(state), include_confounder=True)
    return cast(
        AgentOperationalState,
        {
            **state,
            "csp_satisfied": full_audit["csp_satisfied"],
            "violated_constraints": full_audit["violated_constraints"],
            "symbolic_error_trace": full_audit["symbolic_error_trace"],
            "pre_failsafe_decision": dict(state.get("candidate_decision", {})),
            "pre_failsafe_violations": dict(full_audit["violated_constraints"]),
            "post_hoc_audit": full_audit,
            "fail_safe_triggered": False,
            "execution_trace": trace,
        },
    )
