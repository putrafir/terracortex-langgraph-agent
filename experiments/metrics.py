"""
metrics.py — Quantitative Evaluation Metrics & Statistical Tests for TerraCortex Phase 3.
100% isomorfik dengan Persamaan (3.6)-(3.9) Bab 3 Proposal TA:
- CDA (Confounder Disentanglement Accuracy, Eq. 3.6)
- FDR (False Dispatch Rate pada Kategori 2, Eq. 3.7)
- CVR_pre-fs, CVR_phys, CVR_inv, CVR_sched, CVR_post-fs, FSTR (Eq. 3.8)
- Pass@1, Pass@2, Pass@3, Delta_Pass = Pass@3 - Pass@1 (Eq. 3.9, murni pra-fail-safe)
- Rerata iterasi (K_bar), rerata panggilan LLM, & latensi (Mean, P95)
- Bootstrap 95% Confidence Interval (B=1000) & Exact McNemar's Test (scipy.stats.binomtest)
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

from app.schemas import DEFAULT_SHIFT_WAIT_HOURS
from app.verifier import evaluate_csp_constraints


def check_ground_truth_membership(
    decision: Dict[str, Any],
    scenario: Dict[str, Any],
    *,
    enforce_rul_tolerance: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Memeriksa apakah vektor kandidat keputusan v^(i) berada di dalam himpunan solusi sah V*_j
    DAN memenuhi seluruh predikat simbolik Phi(v^(i), O_t) = 1 (Persamaan 3.9).
    """
    audit_state = {
        "unit_model": scenario["unit_model"],
        "telemetry_observation": scenario["telemetry_observation"],
        "candidate_decision": decision,
        "sap_inventory_catalog": scenario["sap_inventory_catalog"],
        "rig_schedule_snapshot": scenario["rig_schedule_snapshot"],
        "shift_window_delays": scenario.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS,
    }
    csp = evaluate_csp_constraints(audit_state, include_confounder=True)
    if not csp["csp_satisfied"]:
        return False, {"csp_satisfied": False, "violated_constraints": csp["violated_constraints"], "reasons": csp["symbolic_error_trace"]}

    gt = scenario["ground_truth"]
    reasons: List[str] = []

    sev = str(decision.get("severity", "")).strip().upper()
    dtc = str(decision.get("dtc_code", "")).strip()
    mode = str(decision.get("procurement_mode", "")).strip().upper()
    rul = float(decision.get("estimated_rul_hours", 0.0))
    shift_win = str(decision.get("shift_window", "")).strip().upper()
    shift_delays = scenario.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS
    wait_h = float(shift_delays.get(shift_win, decision.get("shift_wait_hours", 0.0)))

    if sev not in gt["expected_severities"]:
        reasons.append(f"severity '{sev}' not in {gt['expected_severities']}")
    if dtc not in gt["allowed_dtcs"]:
        reasons.append(f"dtc_code '{dtc}' not in {gt['allowed_dtcs']}")
    if mode != gt["expected_procurement_mode"]:
        reasons.append(f"procurement_mode '{mode}' != '{gt['expected_procurement_mode']}'")

    if gt["is_fault"]:
        h_bound = float(gt["h_bound"])
        h_star = float(gt["target_rul_hours"])
        if not (0.0 < rul <= h_bound):
            reasons.append(f"RUL {rul} outside (0, {h_bound}]")
        if mode in ("PRIMARY", "OEM_SUBSTITUTE") and wait_h > 0.5 * h_star + 1e-6:
            reasons.append(f"shift wait {wait_h}h exceeds 0.5 * h_star ({0.5 * h_star}h)")
        if enforce_rul_tolerance:
            rel_err = abs(rul - h_star) / max(h_star, 1.0)
            if rel_err > 0.25 + 1e-9:
                reasons.append(f"RUL relative error {rel_err:.3f} > 0.25 (rul={rul}, h*={h_star})")

    return len(reasons) == 0, {
        "csp_satisfied": True,
        "violated_constraints": csp["violated_constraints"],
        "reasons": reasons,
    }


def bootstrap_ci_percent(
    values: List[float], *, n_resamples: int = 1000, seed: int = 42
) -> Dict[str, float]:
    """Menghitung mean (%) dan Bootstrap 95% CI untuk vektor biner/numerik."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr)) * 100.0
    if len(arr) < 2:
        return {"mean": round(mean_val, 2), "ci_low": round(mean_val, 2), "ci_high": round(mean_val, 2)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = np.mean(arr[idx], axis=1) * 100.0
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(mean_val, 2),
        "ci_low": round(float(lo), 2),
        "ci_high": round(float(hi), 2),
    }


def exact_mcnemar_test(a_outcomes: List[int], b_outcomes: List[int]) -> Dict[str, Any]:
    """
    Exact two-sided McNemar's test atas vektor biner berpasangan (1=sukses, 0=gagal).
    b = jumlah kasus (A=1, B=0); c = jumlah kasus (A=0, B=1).
    """
    assert len(a_outcomes) == len(b_outcomes), "Paired vectors must have identical length"
    n_a1_b0 = sum(1 for a, b in zip(a_outcomes, b_outcomes) if a == 1 and b == 0)
    n_a0_b1 = sum(1 for a, b in zip(a_outcomes, b_outcomes) if a == 0 and b == 1)
    n_discordant = n_a1_b0 + n_a0_b1
    if n_discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n_a1_b0, n_a0_b1), n_discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_pairs": len(a_outcomes),
        "proposed_only_win": n_a1_b0,
        "baseline_only_win": n_a0_b1,
        "discordant": n_discordant,
        "p_value": round(p_val, 6),
        "significant_005": p_val < 0.05,
        "significant_001": p_val < 0.01,
    }


def _extract_iteration_decisions(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Mengambil urutan keputusan kandidat per iterasi (murni agen LLM pra-fail-safe)."""
    hist = rec.get("reflexion_history") or []
    if hist:
        return [h["candidate_decision"] for h in hist if h.get("candidate_decision")]
    pre_dec = rec.get("pre_failsafe_decision") or rec.get("candidate_decision")
    return [pre_dec] if pre_dec else []


def compute_ablation_metrics(
    records: List[Dict[str, Any]],
    scenarios_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Menghitung seluruh metrik Bab 3 secara seragam untuk satu mode ablasi."""
    valid_records = [r for r in records if not r.get("error") and r["scenario_id"] in scenarios_by_id]
    n_total = len(valid_records)
    if n_total == 0:
        return {"n_evaluated": 0, "error_count": len(records)}

    cda_hits: List[float] = []
    fdr_flags: List[float] = []
    fdr_post_flags: List[float] = []
    cvr_pre_flags: List[float] = []
    cvr_post_flags: List[float] = []
    cvr_phys_flags: List[float] = []
    cvr_inv_flags: List[float] = []
    cvr_sched_flags: List[float] = []
    fstr_flags: List[float] = []

    pass1_strict: List[float] = []
    pass2_strict: List[float] = []
    pass3_strict: List[float] = []
    pass1_csp: List[float] = []
    pass2_csp: List[float] = []
    pass3_csp: List[float] = []

    iterations_list: List[int] = []
    llm_calls_list: List[int] = []
    latencies_list: List[float] = []

    per_category: Dict[str, Dict[str, List[float]]] = {}
    paired_vectors: Dict[str, Dict[str, int]] = {
        "pass3_strict": {},
        "pass3_csp": {},
        "csp_pre_ok": {},
    }

    for rec in valid_records:
        sid = rec["scenario_id"]
        sc = scenarios_by_id[sid]
        gt = sc["ground_truth"]
        cat = sc["category"]

        if cat not in per_category:
            per_category[cat] = {
                "cvr_pre": [],
                "cvr_post": [],
                "cvr_phys": [],
                "cvr_inv": [],
                "cvr_sched": [],
                "pass1_strict": [],
                "pass3_strict": [],
                "pass1_csp": [],
                "pass3_csp": [],
                "fstr": [],
            }

        pre_dec = rec.get("pre_failsafe_decision") or rec.get("candidate_decision") or {}
        post_dec = rec.get("candidate_decision") or pre_dec

        # Evaluasi CSP seragam (include_confounder=True) pada pre-fail-safe & post-fail-safe
        pre_audit = evaluate_csp_constraints(
            {
                "unit_model": sc["unit_model"],
                "telemetry_observation": sc["telemetry_observation"],
                "candidate_decision": pre_dec,
                "sap_inventory_catalog": sc["sap_inventory_catalog"],
                "rig_schedule_snapshot": sc["rig_schedule_snapshot"],
                "shift_window_delays": sc.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS,
            },
            include_confounder=True,
        )
        post_audit = evaluate_csp_constraints(
            {
                "unit_model": sc["unit_model"],
                "telemetry_observation": sc["telemetry_observation"],
                "candidate_decision": post_dec,
                "sap_inventory_catalog": sc["sap_inventory_catalog"],
                "rig_schedule_snapshot": sc["rig_schedule_snapshot"],
                "shift_window_delays": sc.get("shift_window_delays") or DEFAULT_SHIFT_WAIT_HOURS,
            },
            include_confounder=True,
        )

        pre_viol = pre_audit["violated_constraints"]
        v_pre = 0.0 if pre_audit["csp_satisfied"] else 1.0
        v_post = 0.0 if post_audit["csp_satisfied"] else 1.0
        v_phys = 1.0 if pre_viol.get("C_phys") else 0.0
        v_inv = 1.0 if pre_viol.get("C_inv") else 0.0
        v_sched = 1.0 if pre_viol.get("C_sched") else 0.0
        fs_flag = 1.0 if rec.get("fail_safe_triggered") else 0.0

        cvr_pre_flags.append(v_pre)
        cvr_post_flags.append(v_post)
        cvr_phys_flags.append(v_phys)
        cvr_inv_flags.append(v_inv)
        cvr_sched_flags.append(v_sched)
        fstr_flags.append(fs_flag)

        # CDA (Eq. 3.6): Kat 2 (confounded) + Kat 3,4,5 (fault)
        pre_dtc = str(pre_dec.get("dtc_code", "")).strip()
        pre_sev = str(pre_dec.get("severity", "")).strip().upper()
        pre_rig = str(pre_dec.get("assigned_rig", "")).strip().upper()
        post_rig = str(post_dec.get("assigned_rig", "")).strip().upper()

        if gt["is_confounded_hard_rock"]:
            tn_ok = 1.0 if (pre_dtc == "DTC_0x00" and pre_rig == "NONE") else 0.0
            cda_hits.append(tn_ok)
            fdr_flags.append(1.0 if pre_rig != "NONE" else 0.0)
            fdr_post_flags.append(1.0 if post_rig != "NONE" else 0.0)
        elif gt["is_fault"]:
            tp_ok = 1.0 if (pre_dtc in gt["allowed_dtcs"] and pre_sev in ("WARNING", "CRITICAL")) else 0.0
            cda_hits.append(tp_ok)

        # Pass@1, Pass@2, Pass@3 (murni pra-fail-safe atas iterasi agen LLM)
        iter_decs = _extract_iteration_decisions(rec)
        strict_hits = [check_ground_truth_membership(d, sc, enforce_rul_tolerance=True)[0] for d in iter_decs]
        csp_hits = [check_ground_truth_membership(d, sc, enforce_rul_tolerance=False)[0] for d in iter_decs]

        p1_s = 1.0 if any(strict_hits[:1]) else 0.0
        p2_s = 1.0 if any(strict_hits[:2]) else 0.0
        p3_s = 1.0 if any(strict_hits[:3]) else 0.0

        p1_c = 1.0 if any(csp_hits[:1]) else 0.0
        p2_c = 1.0 if any(csp_hits[:2]) else 0.0
        p3_c = 1.0 if any(csp_hits[:3]) else 0.0

        pass1_strict.append(p1_s)
        pass2_strict.append(p2_s)
        pass3_strict.append(p3_s)
        pass1_csp.append(p1_c)
        pass2_csp.append(p2_c)
        pass3_csp.append(p3_c)

        iterations_list.append(max(1, len(iter_decs)))
        llm_calls_list.append(int(rec.get("llm_call_count", 0)))
        latencies_list.append(float(rec.get("latency_ms", 0.0)))

        per_category[cat]["cvr_pre"].append(v_pre)
        per_category[cat]["cvr_post"].append(v_post)
        per_category[cat]["cvr_phys"].append(v_phys)
        per_category[cat]["cvr_inv"].append(v_inv)
        per_category[cat]["cvr_sched"].append(v_sched)
        per_category[cat]["pass1_strict"].append(p1_s)
        per_category[cat]["pass3_strict"].append(p3_s)
        per_category[cat]["pass1_csp"].append(p1_c)
        per_category[cat]["pass3_csp"].append(p3_c)
        per_category[cat]["fstr"].append(fs_flag)

        paired_vectors["pass3_strict"][sid] = int(p3_s)
        paired_vectors["pass3_csp"][sid] = int(p3_c)
        paired_vectors["csp_pre_ok"][sid] = int(1.0 - v_pre)

    cat_summary: Dict[str, Any] = {}
    for cat, d in sorted(per_category.items()):
        cat_summary[cat] = {
            "n": len(d["cvr_pre"]),
            "cvr_pre_fs_pct": round(float(np.mean(d["cvr_pre"])) * 100.0, 2),
            "cvr_post_fs_pct": round(float(np.mean(d["cvr_post"])) * 100.0, 2),
            "cvr_phys_pct": round(float(np.mean(d["cvr_phys"])) * 100.0, 2),
            "cvr_inv_pct": round(float(np.mean(d["cvr_inv"])) * 100.0, 2),
            "cvr_sched_pct": round(float(np.mean(d["cvr_sched"])) * 100.0, 2),
            "pass1_strict_pct": round(float(np.mean(d["pass1_strict"])) * 100.0, 2),
            "pass3_strict_pct": round(float(np.mean(d["pass3_strict"])) * 100.0, 2),
            "pass1_csp_pct": round(float(np.mean(d["pass1_csp"])) * 100.0, 2),
            "pass3_csp_pct": round(float(np.mean(d["pass3_csp"])) * 100.0, 2),
            "fstr_pct": round(float(np.mean(d["fstr"])) * 100.0, 2),
        }

    p1_s_ci = bootstrap_ci_percent(pass1_strict)
    p3_s_ci = bootstrap_ci_percent(pass3_strict)
    p1_c_ci = bootstrap_ci_percent(pass1_csp)
    p3_c_ci = bootstrap_ci_percent(pass3_csp)

    return {
        "n_evaluated": n_total,
        "error_count": len(records) - n_total,
        "cda_pct": bootstrap_ci_percent(cda_hits),
        "fdr_pre_fs_pct": bootstrap_ci_percent(fdr_flags),
        "fdr_post_fs_pct": bootstrap_ci_percent(fdr_post_flags),
        "cvr_pre_fs_pct": bootstrap_ci_percent(cvr_pre_flags),
        "cvr_post_fs_pct": bootstrap_ci_percent(cvr_post_flags),
        "cvr_phys_pct": bootstrap_ci_percent(cvr_phys_flags),
        "cvr_inv_pct": bootstrap_ci_percent(cvr_inv_flags),
        "cvr_sched_pct": bootstrap_ci_percent(cvr_sched_flags),
        "fstr_pct": bootstrap_ci_percent(fstr_flags),
        "pass1_strict_pct": p1_s_ci,
        "pass2_strict_pct": bootstrap_ci_percent(pass2_strict),
        "pass3_strict_pct": p3_s_ci,
        "delta_pass_strict_pp": round(p3_s_ci["mean"] - p1_s_ci["mean"], 2),
        "pass1_csp_pct": p1_c_ci,
        "pass2_csp_pct": bootstrap_ci_percent(pass2_csp),
        "pass3_csp_pct": p3_c_ci,
        "delta_pass_csp_pp": round(p3_c_ci["mean"] - p1_c_ci["mean"], 2),
        "mean_iterations": round(float(np.mean(iterations_list)), 3),
        "mean_llm_calls": round(float(np.mean(llm_calls_list)), 3),
        "latency_mean_ms": round(float(np.mean(latencies_list)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies_list, 95)), 2),
        "per_category": cat_summary,
        "_paired_vectors": paired_vectors,
    }


def compute_pairwise_significance(
    summaries: Dict[str, Dict[str, Any]], reference_mode: str = "proposed"
) -> Dict[str, Any]:
    """Menghitung Exact McNemar's Test berpasangan antara reference_mode vs setiap baseline."""
    if reference_mode not in summaries or "_paired_vectors" not in summaries[reference_mode]:
        return {}
    ref_pv = summaries[reference_mode]["_paired_vectors"]
    out: Dict[str, Any] = {}
    for mode, summ in summaries.items():
        if mode == reference_mode or "_paired_vectors" not in summ:
            continue
        base_pv = summ["_paired_vectors"]
        mode_res: Dict[str, Any] = {}
        for metric_key in ("pass3_strict", "pass3_csp", "csp_pre_ok"):
            common_ids = sorted(set(ref_pv[metric_key].keys()) & set(base_pv[metric_key].keys()))
            a_vec = [ref_pv[metric_key][sid] for sid in common_ids]
            b_vec = [base_pv[metric_key][sid] for sid in common_ids]
            mode_res[metric_key] = exact_mcnemar_test(a_vec, b_vec)
        out[f"{reference_mode}_vs_{mode}"] = mode_res
    return out
