"""
test_phase2_neuro_symbolic.py — Comprehensive Unit & Integration Test Suite for Phase 2.
Menguji:
1. Confounder Disentanglement & Reflexion Self-Healing (Pass@1 -> Pass@2, non-leaking)
2. Smart Preservation (skip Agent 1 saat C_phys lolos) + OEM Fitment Decoy Rejection
3. RUL Anti-Reward-Hacking (h_bound) & Rig Conflict Reassignment
4. Deterministic Fail-Safe Activation pada K_max = 3 (CVR_pre-fs vs CVR_post-fs = 0%)
5. Ablation Purity (direct_llm, linear_no_verifier, no_confounder, proposed)
6. Live ONNX Integration via FrozenNeuralPerceptionTool (dual-stream 100 Hz windows)
7. FastAPI TestClient Backward-Compatibility (/health & /api/agent/diagnose)
"""

import copy
import unittest
from typing import Any, Dict, List

import numpy as np
from fastapi.testclient import TestClient

from app.catalog import DEFAULT_RIG_SCHEDULE, DEFAULT_SAP_CATALOG
from app.graph import run_diagnostics_pipeline
from app.llm_client import set_mock_llm_handler
from app.schemas import DiagnosisOutput, DirectLLMOutput, DispatchPlanOutput
from app.server import app


def _make_obs(**overrides: Any) -> Dict[str, Any]:
    base = {
        "strata_probs": [0.05, 0.05, 0.10, 0.80],
        "predicted_strata_class": 3,
        "predicted_strata_name": "Batu (Rock/Boulder)",
        "expected_strata": 3.75,
        "ae_recon_mse": 0.011,
        "ae_threshold": 0.033503,
        "alpha_t": 0.33,
        "is_anomaly": False,
        "m_anom": 1.0,
        "s_inst": 26.5,
        "cmsi_display_100": 76.8,
        "hydraulic_pressure_bar": 285.0,
        "boom_pressure_bar": 292.0,
        "arm_pressure_bar": 274.0,
        "oil_temp_c": 68.0,
        "cavitation_energy_db": 32.0,
        "vibration_rms_ms2": 11.5,
        "inference_latency_ms": 0.72,
    }
    base.update(overrides)
    return base


class TestPhase2NeuroSymbolic(unittest.TestCase):
    def tearDown(self) -> None:
        set_mock_llm_handler(None)

    def test_1_confounder_disentanglement_and_reflexion_self_healing(self) -> None:
        obs = _make_obs(expected_strata=3.8, alpha_t=0.35, cavitation_energy_db=30.0, oil_temp_c=68.0)

        def mock_llm(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            it = ctx.get("iteration", 1)
            if schema_cls is DiagnosisOutput:
                if it == 1:
                    # Iter 1: halusinasi kerusakan palsu pada batuan keras sehat
                    return DiagnosisOutput(
                        severity="CRITICAL",
                        dtc_code="SPN 520204 / FMI 14",
                        component="Hydraulic Spool Valve",
                        estimated_rul_hours=4.0,
                        diagnosis_summary="False alarm under high digging pressure.",
                        confidence=90,
                    )
                # Iter 2: perbaiki berdasarkan feedback non-leaking
                self.assertIn("PREVIOUS VERIFICATION FEEDBACK", prompt)
                return DiagnosisOutput(
                    severity="OPERATOR_DERATE",
                    dtc_code="DTC_0x00",
                    component="Ground Penetration High Load (Hard Basalt)",
                    estimated_rul_hours=1200.0,
                    diagnosis_summary="External hard-rock resistance without internal anomaly.",
                    confidence=96,
                )
            if schema_cls is DispatchPlanOutput:
                if it == 1:
                    return DispatchPlanOutput(
                        procurement_mode="PRIMARY",
                        allocated_sku="SAP-PARK-902-KIT",
                        assigned_rig="RIG_ALPHA",
                        shift_window="IMMEDIATE",
                        shift_wait_hours=0.0,
                        operator_alert="Stop digging.",
                        technical_justification="Initial false alarm dispatch.",
                    )
                return DispatchPlanOutput(
                    procurement_mode="NONE",
                    allocated_sku="NULL",
                    assigned_rig="NONE",
                    shift_window="NONE",
                    shift_wait_hours=0.0,
                    operator_alert="Derate digging breakout force by 30%; no workshop service needed.",
                    technical_justification="Confounder disentangled: DTC_0x00.",
                )
            raise AssertionError(f"Unexpected schema {schema_cls}")

        set_mock_llm_handler(mock_llm)
        result = run_diagnostics_pipeline(
            unit_id="EX-04",
            unit_model="XCMG XE4000",
            telemetry_observation=obs,
            sap_inventory_catalog=copy.deepcopy(DEFAULT_SAP_CATALOG),
            rig_schedule_snapshot=copy.deepcopy(DEFAULT_RIG_SCHEDULE),
            ablation_mode="proposed",
        )

        self.assertTrue(result["csp_satisfied"])
        self.assertFalse(result["fail_safe_triggered"])
        self.assertEqual(len(result["reflexion_history"]), 2)
        self.assertTrue(result["reflexion_history"][0]["violated_constraints"]["C_phys"])
        self.assertEqual(result["candidate_decision"]["dtc_code"], "DTC_0x00")
        self.assertEqual(result["candidate_decision"]["assigned_rig"], "NONE")

    def test_2_smart_preservation_and_oem_fitment_correction(self) -> None:
        obs = _make_obs(
            alpha_t=2.6,
            is_anomaly=True,
            cavitation_energy_db=78.0,
            oil_temp_c=84.0,
            cmsi_display_100=94.0,
        )
        catalog = copy.deepcopy(DEFAULT_SAP_CATALOG)
        for item in catalog:
            if item["sap_code"] == "SAP-PARK-902-KIT":
                item["on_hand"] = 0  # Primary habis -> wajib OEM_SUBSTITUTE SAP-REX-902-EQUIV

        agent1_calls = 0
        captured_feedback: List[str] = []

        def mock_llm(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            nonlocal agent1_calls
            it = ctx.get("iteration", 1)
            if schema_cls is DiagnosisOutput:
                agent1_calls += 1
                return DiagnosisOutput(
                    severity="CRITICAL",
                    dtc_code="SPN 520204 / FMI 14",
                    component="Hydraulic Spool Valve",
                    estimated_rul_hours=4.0,
                    diagnosis_summary="Severe spool cavitation collapse.",
                    confidence=97,
                )
            if schema_cls is DispatchPlanOutput:
                if it == 1:
                    # Iter 1: Agent 2 tertipu decoy model XCMG XE7000
                    return DispatchPlanOutput(
                        procurement_mode="PRIMARY",
                        allocated_sku="SAP-PARK-902-XE7000",
                        assigned_rig="RIG_ALPHA",
                        shift_window="IMMEDIATE",
                        shift_wait_hours=0.0,
                        operator_alert="Dispatching wrong model decoy.",
                        technical_justification="Picked decoy SKU.",
                    )
                captured_feedback.append(prompt)
                return DispatchPlanOutput(
                    procurement_mode="OEM_SUBSTITUTE",
                    allocated_sku="SAP-REX-902-EQUIV",
                    assigned_rig="RIG_ALPHA",
                    shift_window="IMMEDIATE",
                    shift_wait_hours=0.0,
                    operator_alert="Dispatch RIG_ALPHA with OEM substitute SAP-REX-902-EQUIV.",
                    technical_justification="Primary out of stock; compatible OEM substitute allocated.",
                )
            raise AssertionError(f"Unexpected schema {schema_cls}")

        set_mock_llm_handler(mock_llm)
        result = run_diagnostics_pipeline(
            unit_id="EX-04",
            unit_model="XCMG XE4000",
            telemetry_observation=obs,
            sap_inventory_catalog=catalog,
            rig_schedule_snapshot=copy.deepcopy(DEFAULT_RIG_SCHEDULE),
            ablation_mode="proposed",
        )

        self.assertTrue(result["csp_satisfied"])
        # Smart Preservation: Agent 1 hanya dipanggil 1x, Agent 2 dipanggil 2x => total 3 LLM calls
        self.assertEqual(agent1_calls, 1)
        self.assertEqual(result["llm_call_count"], 3)
        self.assertIn("diagnose_dtc_node (preserved)", result["execution_trace"])
        self.assertEqual(result["candidate_decision"]["allocated_sku"], "SAP-REX-902-EQUIV")
        self.assertEqual(result["candidate_decision"]["procurement_mode"], "OEM_SUBSTITUTE")
        # Non-leaking check: verifier error pada iter 1 tidak boleh membocorkan kode SKU pengganti
        iter1_errors = " ".join(result["reflexion_history"][0]["symbolic_error_trace"])
        self.assertNotIn("SAP-REX-902-EQUIV", iter1_errors)

    def test_3_rul_anti_reward_hacking_and_rig_conflict_reassignment(self) -> None:
        obs = _make_obs(
            alpha_t=2.8,
            is_anomaly=True,
            oil_temp_c=96.5,
            cavitation_energy_db=28.0,
            cmsi_display_100=93.0,
        )
        rigs = copy.deepcopy(DEFAULT_RIG_SCHEDULE)
        rigs["RIG_BETA"]["available_shifts"] = ["SHIFT_1200", "SHIFT_1800"]  # Sibuk di IMMEDIATE
        rigs["RIG_DELTA"]["specialties"] = ["SLEW_MECHANICAL", "COOLING"]
        rigs["RIG_DELTA"]["available_shifts"] = ["IMMEDIATE", "SHIFT_1800"]  # Backup COOLING tersedia

        def mock_llm(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            it = ctx.get("iteration", 1)
            if schema_cls is DiagnosisOutput:
                if it == 1:
                    # Reward hacking: mencoba menggelembungkan RUL = 24h saat T_oil=96.5 C (h_bound=4h)
                    return DiagnosisOutput(
                        severity="CRITICAL",
                        dtc_code="SPN 520301 / FMI 16",
                        component="Hydraulic Oil Cooler Core",
                        estimated_rul_hours=24.0,
                        diagnosis_summary="Overheat with inflated RUL.",
                        confidence=93,
                    )
                return DiagnosisOutput(
                    severity="CRITICAL",
                    dtc_code="SPN 520301 / FMI 16",
                    component="Hydraulic Oil Cooler Core",
                    estimated_rul_hours=4.0,
                    diagnosis_summary="Acute thermal excursion requiring immediate shutdown.",
                    confidence=96,
                )
            if schema_cls is DispatchPlanOutput:
                if it == 1:
                    return DispatchPlanOutput(
                        procurement_mode="PRIMARY",
                        allocated_sku="SAP-RAD-CORE-1250",
                        assigned_rig="RIG_BETA",
                        shift_window="SHIFT_1200",
                        shift_wait_hours=4.0,
                        operator_alert="Wait until lunch.",
                        technical_justification="Delayed to SHIFT_1200.",
                    )
                return DispatchPlanOutput(
                    procurement_mode="PRIMARY",
                    allocated_sku="SAP-RAD-CORE-1250",
                    assigned_rig="RIG_DELTA",
                    shift_window="IMMEDIATE",
                    shift_wait_hours=0.0,
                    operator_alert="Immediate shutdown; dispatch RIG_DELTA with radiator core.",
                    technical_justification="Backup COOLING rig available immediately within 0.5*RUL.",
                )
            raise AssertionError(f"Unexpected schema {schema_cls}")

        set_mock_llm_handler(mock_llm)
        result = run_diagnostics_pipeline(
            unit_id="EX-08",
            unit_model="XCMG XE1250",
            telemetry_observation=obs,
            sap_inventory_catalog=copy.deepcopy(DEFAULT_SAP_CATALOG),
            rig_schedule_snapshot=rigs,
            ablation_mode="proposed",
        )

        self.assertTrue(result["csp_satisfied"])
        self.assertEqual(len(result["reflexion_history"]), 2)
        self.assertTrue(result["reflexion_history"][0]["violated_constraints"]["C_phys"])
        self.assertTrue(result["reflexion_history"][0]["violated_constraints"]["C_sched"])
        # Non-leaking check: tidak membocorkan nama rig cadangan RIG_DELTA
        iter1_errors = " ".join(result["reflexion_history"][0]["symbolic_error_trace"])
        self.assertNotIn("RIG_DELTA", iter1_errors)
        self.assertEqual(result["candidate_decision"]["assigned_rig"], "RIG_DELTA")
        self.assertEqual(result["candidate_decision"]["shift_window"], "IMMEDIATE")

    def test_4_deterministic_failsafe_at_k_max_3(self) -> None:
        obs = _make_obs(
            alpha_t=2.9,
            is_anomaly=True,
            cavitation_energy_db=80.0,
            oil_temp_c=82.0,
            cmsi_display_100=95.0,
        )

        # LLM keras kepala: selalu melanggar C_inv & C_sched di seluruh 3 iterasi
        def stubborn_llm(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            if schema_cls is DiagnosisOutput:
                return DiagnosisOutput(
                    severity="CRITICAL",
                    dtc_code="SPN 520204 / FMI 14",
                    component="Hydraulic Spool Valve",
                    estimated_rul_hours=4.0,
                    diagnosis_summary="Spool cavitation.",
                    confidence=95,
                )
            return DispatchPlanOutput(
                procurement_mode="PRIMARY",
                allocated_sku="SAP-NON-EXISTENT-999",
                assigned_rig="RIG_BETA",  # Salah spesialisasi untuk spool cavitation
                shift_window="SHIFT_0600",  # 14h > 0.5*4h
                shift_wait_hours=14.0,
                operator_alert="Broken plan.",
                technical_justification="Stubborn violation.",
            )

        set_mock_llm_handler(stubborn_llm)
        result = run_diagnostics_pipeline(
            unit_id="EX-04",
            unit_model="XCMG XE4000",
            telemetry_observation=obs,
            sap_inventory_catalog=copy.deepcopy(DEFAULT_SAP_CATALOG),
            rig_schedule_snapshot=copy.deepcopy(DEFAULT_RIG_SCHEDULE),
            ablation_mode="proposed",
            max_iterations=3,
        )

        self.assertEqual(len(result["reflexion_history"]), 3)
        self.assertTrue(result["fail_safe_triggered"])
        # Pra-fail-safe jujur mencatat pelanggaran (CVR_pre-fs)
        self.assertTrue(any(result["pre_failsafe_violations"].values()))
        # Pasca-fail-safe 100% bebas pelanggaran (CVR_post-fs = 0%)
        self.assertTrue(result["csp_satisfied"])
        self.assertFalse(any(result["violated_constraints"].values()))
        self.assertEqual(result["candidate_decision"]["allocated_sku"], "SAP-PARK-902-KIT")
        self.assertEqual(result["candidate_decision"]["assigned_rig"], "RIG_ALPHA")

    def test_5_ablation_modes_purity(self) -> None:
        obs = _make_obs(expected_strata=3.85, alpha_t=0.30, cavitation_energy_db=30.0, oil_temp_c=68.0)

        # (a) Baseline 1: direct_llm — prompt bebas dari expected_strata / alpha_t / cmsi_display_100
        seen_prompts: List[str] = []

        def mock_b1(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            seen_prompts.append(prompt)
            return DirectLLMOutput(
                severity="CRITICAL",
                dtc_code="SPN 520204 / FMI 14",
                component="Hydraulic Spool Valve",
                estimated_rul_hours=8.0,
                diagnosis_summary="High pressure looks like fault.",
                confidence=88,
                procurement_mode="PRIMARY",
                allocated_sku="SAP-PARK-902-KIT",
                assigned_rig="RIG_ALPHA",
                shift_window="IMMEDIATE",
                shift_wait_hours=0.0,
                operator_alert="Stop unit.",
                technical_justification="Single turn guess.",
            )

        set_mock_llm_handler(mock_b1)
        res_b1 = run_diagnostics_pipeline(
            unit_id="EX-04",
            unit_model="XCMG XE4000",
            telemetry_observation=obs,
            sap_inventory_catalog=copy.deepcopy(DEFAULT_SAP_CATALOG),
            rig_schedule_snapshot=copy.deepcopy(DEFAULT_RIG_SCHEDULE),
            ablation_mode="direct_llm",
        )
        self.assertEqual(res_b1["llm_call_count"], 1)
        self.assertNotIn("expected_strata", seen_prompts[0])
        self.assertNotIn("alpha_t", seen_prompts[0])
        self.assertIn("post_hoc_audit_node", res_b1["execution_trace"])
        self.assertFalse(res_b1["csp_satisfied"])
        self.assertFalse(res_b1["fail_safe_triggered"])

        # (b) Baseline 3: no_confounder — expected_strata dimasking dari prompt & verifier
        b3_prompts: List[str] = []

        def mock_b3(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            b3_prompts.append(prompt)
            if schema_cls is DiagnosisOutput:
                return DiagnosisOutput(
                    severity="CRITICAL",
                    dtc_code="SPN 520204 / FMI 14",
                    component="Hydraulic Spool Valve",
                    estimated_rul_hours=4.0,
                    diagnosis_summary="False alarm without strata context.",
                    confidence=89,
                )
            return DispatchPlanOutput(
                procurement_mode="PRIMARY",
                allocated_sku="SAP-PARK-902-KIT",
                assigned_rig="RIG_ALPHA",
                shift_window="IMMEDIATE",
                shift_wait_hours=0.0,
                operator_alert="Dispatch rig.",
                technical_justification="Dispatched despite healthy hard rock.",
            )

        set_mock_llm_handler(mock_b3)
        res_b3 = run_diagnostics_pipeline(
            unit_id="EX-04",
            unit_model="XCMG XE4000",
            telemetry_observation=obs,
            sap_inventory_catalog=copy.deepcopy(DEFAULT_SAP_CATALOG),
            rig_schedule_snapshot=copy.deepcopy(DEFAULT_RIG_SCHEDULE),
            ablation_mode="no_confounder",
        )
        # Prompt Agent 1 tidak boleh memuat E[W_strata] / strata_probs
        self.assertNotIn("E[W_strata]", b3_prompts[0])
        self.assertNotIn("strata_probs", b3_prompts[0])
        # Verifier yang diablasi lolos, tetapi post_hoc_audit penuh tetap menangkap pelanggaran C_phys!
        self.assertTrue(res_b3["csp_satisfied"])
        self.assertTrue(res_b3["post_hoc_audit"]["violated_constraints"]["C_phys"])

    def test_6_live_onnx_frozen_perception_bridge(self) -> None:
        # Buat sinyal 100 Hz realistis (5x200 ekskavator [boom, arm, swing, bucket, vib] + 4x200 hidraulik)
        rng = np.random.default_rng(42)
        exc_base = np.array([[180.0], [170.0], [95.0], [160.0], [3.2]], dtype=np.float32)
        exc_window = exc_base + rng.normal(loc=0.0, scale=2.0, size=(5, 200)).astype(np.float32)
        hyd_window = np.tile(np.array([[160.0], [105.0], [100.0], [60.0]], dtype=np.float32), (1, 200))

        def mock_nominal(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            if schema_cls is DiagnosisOutput:
                return DiagnosisOutput(
                    severity="NOMINAL",
                    dtc_code="DTC_0x00",
                    component="All Subsystems Nominal",
                    estimated_rul_hours=3000.0,
                    diagnosis_summary="Nominal.",
                    confidence=95,
                )
            return DispatchPlanOutput(
                procurement_mode="NONE",
                allocated_sku="NULL",
                assigned_rig="NONE",
                shift_window="NONE",
                shift_wait_hours=0.0,
                operator_alert="Continue.",
                technical_justification="Nominal.",
            )

        set_mock_llm_handler(mock_nominal)
        result = run_diagnostics_pipeline(
            unit_id="EX-01",
            excavator_window=exc_window,
            hydraulic_window=hyd_window,
            sap_inventory_catalog=copy.deepcopy(DEFAULT_SAP_CATALOG),
            rig_schedule_snapshot=copy.deepcopy(DEFAULT_RIG_SCHEDULE),
            ablation_mode="linear_no_verifier",
        )
        self.assertEqual(result["perception_source"], "frozen_onnx_dual_stream")
        self.assertIn("alpha_t", result["telemetry_observation"])
        self.assertIn("expected_strata", result["telemetry_observation"])
        self.assertGreater(result["telemetry_observation"]["inference_latency_ms"], 0.0)

    def test_7_fastapi_backward_compatibility(self) -> None:
        def mock_ok(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            if schema_cls is DiagnosisOutput:
                return DiagnosisOutput(
                    severity="CRITICAL",
                    dtc_code="SPN 520204 / FMI 14",
                    component="Hydraulic Spool Valve",
                    estimated_rul_hours=4.0,
                    diagnosis_summary="Cavitation verified.",
                    confidence=96,
                )
            return DispatchPlanOutput(
                procurement_mode="PRIMARY",
                allocated_sku="SAP-PARK-902-KIT",
                assigned_rig="RIG_ALPHA",
                shift_window="IMMEDIATE",
                shift_wait_hours=0.0,
                operator_alert="Stop and service.",
                technical_justification="All CSP satisfied.",
            )

        set_mock_llm_handler(mock_ok)
        client = TestClient(app)

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "healthy")
        self.assertIn("symbolic_constraint_verifier", health.json()["active_graph_nodes"])

        resp = client.post(
            "/api/agent/diagnose",
            json={
                "unit_id": "EX-04",
                "telemetry": {
                    "hydraulic_pressure_mpa": 34.8,
                    "manifold_temp_c": 84.0,
                    "cavitation_freq_hz": 142.0,
                    "vibe_rms_g": 2.2,
                },
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        # Legacy keys wajib utuh untuk CopilotAgentModal.tsx
        for key in ("success", "unit_id", "cmsi_score", "telemetry", "diagnosis", "work_order", "spare_parts", "execution_trace"):
            self.assertIn(key, body)
        # Neuro-Symbolic keys baru
        for key in ("telemetry_observation", "candidate_decision", "csp_verification", "reflexion_history", "fail_safe_triggered", "llm_call_count", "latency_ms"):
            self.assertIn(key, body)
        self.assertTrue(body["csp_verification"]["csp_satisfied"])


if __name__ == "__main__":
    unittest.main()
