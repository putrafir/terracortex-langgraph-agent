"""
test_agent_local.py — Live Gemini Neuro-Symbolic Smoke Test for TerraCortex LangGraph Agent.
Menjalankan 4 skenario uji nyata (tanpa mock & allow_offline_fallback=False):
1. Hard Rock Healthy (Confounder Disentanglement -> OPERATOR_DERATE, DTC_0x00, NONE)
2. Spool Cavitation Primary In-Stock (EX-04 -> PRIMARY SAP-PARK-902-KIT, RIG_ALPHA)
3. Primary Stockout -> OEM Substitute (EX-04 -> OEM_SUBSTITUTE SAP-REX-902-EQUIV)
4. Total Stockout -> Emergency PO + Workshop Hold (EX-31 -> EMERGENCY_PO, NULL, HELD_AT_WORKSHOP)
Plus 1 uji Copilot Chat (Bahasa Indonesia).
"""

import copy
import os
import sys

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.catalog import DEFAULT_RIG_SCHEDULE, DEFAULT_SAP_CATALOG
from app.graph import ask_copilot_agent, run_diagnostics_pipeline


def _base_obs(**overrides):
    obs = {
        "strata_probs": [0.05, 0.05, 0.10, 0.80],
        "predicted_strata_class": 3,
        "predicted_strata_name": "Batu (Rock/Boulder)",
        "expected_strata": 3.75,
        "ae_recon_mse": 0.010,
        "ae_threshold": 0.033503,
        "alpha_t": 0.30,
        "is_anomaly": False,
        "m_anom": 1.0,
        "s_inst": 26.0,
        "cmsi_display_100": 76.5,
        "hydraulic_pressure_bar": 285.0,
        "boom_pressure_bar": 292.0,
        "arm_pressure_bar": 276.0,
        "oil_temp_c": 68.0,
        "cavitation_energy_db": 32.0,
        "vibration_rms_ms2": 11.2,
        "inference_latency_ms": 0.75,
    }
    obs.update(overrides)
    return obs


def test_local_execution():
    print("=" * 78)
    print("  TERRACORTEX NEURO-SYMBOLIC CSP ENGINE — LIVE GEMINI SMOKE TEST (PHASE 2)")
    print("=" * 78)

    # Scenario 3 catalog: primary SAP-PARK-902-KIT stockout
    cat_sub = copy.deepcopy(DEFAULT_SAP_CATALOG)
    for item in cat_sub:
        if item["sap_code"] == "SAP-PARK-902-KIT":
            item["on_hand"] = 0

    scenarios = [
        (
            "1. Hard Rock Confounder (Healthy EX-04)",
            "EX-04",
            "XCMG XE4000",
            _base_obs(expected_strata=3.80, alpha_t=0.32, cavitation_energy_db=30.0, oil_temp_c=68.0),
            copy.deepcopy(DEFAULT_SAP_CATALOG),
            copy.deepcopy(DEFAULT_RIG_SCHEDULE),
        ),
        (
            "2. Spool Cavitation Primary In-Stock (EX-04)",
            "EX-04",
            "XCMG XE4000",
            _base_obs(alpha_t=2.65, is_anomaly=True, cavitation_energy_db=78.0, oil_temp_c=84.0, cmsi_display_100=94.2),
            copy.deepcopy(DEFAULT_SAP_CATALOG),
            copy.deepcopy(DEFAULT_RIG_SCHEDULE),
        ),
        (
            "3. Primary Stockout -> OEM Substitute (EX-04)",
            "EX-04",
            "XCMG XE4000",
            _base_obs(alpha_t=2.55, is_anomaly=True, cavitation_energy_db=76.5, oil_temp_c=82.0, cmsi_display_100=93.5),
            cat_sub,
            copy.deepcopy(DEFAULT_RIG_SCHEDULE),
        ),
        (
            "4. Total Stockout -> Emergency PO Hold (EX-31)",
            "EX-31",
            "XCMG XE700D",
            _base_obs(
                predicted_strata_class=0,
                predicted_strata_name="Lunak (Soft Soil)",
                expected_strata=1.10,
                alpha_t=2.85,
                is_anomaly=True,
                cavitation_energy_db=77.0,
                oil_temp_c=86.0,
                cmsi_display_100=92.8,
            ),
            copy.deepcopy(DEFAULT_SAP_CATALOG),
            copy.deepcopy(DEFAULT_RIG_SCHEDULE),
        ),
    ]

    last_ex04_state = None
    for title, uid, model, obs, cat, rigs in scenarios:
        print(f"\n[{title}]")
        print("-" * 70)
        state = run_diagnostics_pipeline(
            unit_id=uid,
            unit_model=model,
            telemetry_observation=obs,
            sap_inventory_catalog=cat,
            rig_schedule_snapshot=rigs,
            ablation_mode="proposed",
            allow_offline_fallback=False,
        )
        if uid == "EX-04":
            last_ex04_state = state

        dec = state["candidate_decision"]
        print(f"  Trace       : {' -> '.join(state['execution_trace'])}")
        print(f"  Model/Calls : {state['llm_model']} | calls={state['llm_call_count']} | {state['latency_ms']} ms")
        print(f"  Decision    : sev={dec['severity']} | dtc={dec['dtc_code']} | RUL={dec['estimated_rul_hours']}h")
        print(f"  Logistics   : mode={dec['procurement_mode']} | sku={dec['allocated_sku']} | rig={dec['assigned_rig']} | shift={dec['shift_window']}")
        print(f"  CSP Audit   : satisfied={state['csp_satisfied']} | iters={len(state['reflexion_history'])} | fail_safe={state['fail_safe_triggered']}")
        assert state["csp_satisfied"], f"CSP failed on scenario: {title}"

    print("\n" + "=" * 78)
    print("  TESTING LIVE COPILOT CHAT (BAHASA INDONESIA)")
    print("=" * 78)
    q = "Mengapa SKU pengganti OEM yang dialokasikan untuk EX-04 dan kapan rig harus berangkat?"
    ans = ask_copilot_agent("EX-04", q, state=last_ex04_state)
    print(f"Q: {q}\nA: {ans}\n")
    print("✓ ALL LIVE GEMINI NEURO-SYMBOLIC SMOKE TESTS PASSED!")


if __name__ == "__main__":
    test_local_execution()
