"""
test_phase3_benchmark.py — Automated Verification Suite for Phase 3 Benchmark & Ablation Pipeline.
Menguji:
1. Kelengkapan benchmark_500.json (N=500, distribusi 100x5, Kat 5 50/50 stockout vs conflict)
2. Zero Data Leakage terhadap train_healthy & val_healthy pada split_manifest.json Fase 1
3. 500/500 Reference Solutions lolos evaluate_csp_constraints & check_ground_truth_membership (strict RUL)
4. End-to-End Dry Run run_ablation_study.py + auto-resume + analyze_results.py (JSON, LaTeX, 3 PNG charts)
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from app.llm_client import set_mock_llm_handler
from app.schemas import DiagnosisOutput, DirectLLMOutput, DispatchPlanOutput
from app.verifier import evaluate_csp_constraints
from experiments.analyze_results import analyze_results
from experiments.metrics import check_ground_truth_membership
from experiments.run_ablation_study import load_stratified_scenarios, run_ablation_study

AGENT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = AGENT_ROOT / "experiments" / "benchmark_500.json"
AI_ENGINE_DIR = Path(
    os.environ.get("TERRACORTEX_AI_ENGINE_DIR", str(AGENT_ROOT.parent.parent / "terracortex-ai-engine"))
)
MANIFEST_PATH = AI_ENGINE_DIR / "weights" / "split_manifest.json"


class TestPhase3BenchmarkAndAblation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
            cls.bundle = json.load(f)
        cls.scenarios = cls.bundle["scenarios"]
        cls.scenarios_by_id = {sc["scenario_id"]: sc for sc in cls.scenarios}
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            cls.manifest = json.load(f)

    def tearDown(self) -> None:
        set_mock_llm_handler(None)

    def test_1_benchmark_size_and_category_distribution(self) -> None:
        self.assertEqual(len(self.scenarios), 500)
        counts: Dict[str, int] = {}
        for sc in self.scenarios:
            counts[sc["category"]] = counts.get(sc["category"], 0) + 1
        self.assertEqual(
            counts,
            {
                "nominal_healthy": 100,
                "confounded_hard_rock": 100,
                "true_fault_primary_instock": 100,
                "true_fault_oem_substitute": 100,
                "true_fault_stockout_or_rig_conflict": 100,
            },
        )
        cat5 = [sc for sc in self.scenarios if sc["category"] == "true_fault_stockout_or_rig_conflict"]
        n_stockout = sum(1 for sc in cat5 if sc["ground_truth"]["expected_procurement_mode"] == "EMERGENCY_PO")
        n_conflict = sum(1 for sc in cat5 if sc["ground_truth"].get("force_rig_conflict"))
        self.assertEqual(n_stockout, 50)
        self.assertEqual(n_conflict, 50)

    def test_2_zero_data_leakage_against_uci_train_val(self) -> None:
        cyc = self.manifest["uci_hydraulic_splits"]["cycle_indices"]
        forbidden = set(cyc["train_healthy"]) | set(cyc["val_healthy"])
        for sc in self.scenarios:
            used_cycle = int(sc["source_provenance"]["uci_cycle_idx"])
            self.assertNotIn(
                used_cycle,
                forbidden,
                f"Data leakage detected in {sc['scenario_id']}: cycle {used_cycle} in train/val!",
            )

    def test_3_all_500_scenarios_satisfiable_and_in_ground_truth_set(self) -> None:
        for sc in self.scenarios:
            ref = sc["ground_truth"]["reference_decision"]
            ok, info = check_ground_truth_membership(ref, sc, enforce_rul_tolerance=True)
            self.assertTrue(
                ok,
                f"Reference solution failed GT membership on {sc['scenario_id']}: {info}",
            )
            audit = evaluate_csp_constraints(
                {
                    "unit_model": sc["unit_model"],
                    "telemetry_observation": sc["telemetry_observation"],
                    "candidate_decision": ref,
                    "sap_inventory_catalog": sc["sap_inventory_catalog"],
                    "rig_schedule_snapshot": sc["rig_schedule_snapshot"],
                    "shift_window_delays": sc["shift_window_delays"],
                },
                include_confounder=True,
            )
            self.assertTrue(audit["csp_satisfied"], f"CSP failed on {sc['scenario_id']}")

    def test_4_stratified_subset_and_end_to_end_ablation_dry_run(self) -> None:
        subset = load_stratified_scenarios(BENCHMARK_PATH, limit=10)
        self.assertEqual(len(subset), 10)
        cat_counts: Dict[str, int] = {}
        for sc in subset:
            cat_counts[sc["category"]] = cat_counts.get(sc["category"], 0) + 1
        self.assertEqual(len(cat_counts), 5)
        self.assertTrue(all(v == 2 for v in cat_counts.values()))

        # Mock deterministik yang menyimulasikan pola realistis lintas 4 mode
        def mock_ablation_llm(prompt: str, schema_cls: Any, ctx: Dict[str, Any]) -> Any:
            it = ctx.get("iteration", 1)
            # Deteksi apakah ini direct_llm (sering false dispatch pada tekanan tinggi)
            if schema_cls is DirectLLMOutput:
                return DirectLLMOutput(
                    severity="CRITICAL",
                    dtc_code="SPN 520204 / FMI 14",
                    component="Hydraulic Spool Valve",
                    estimated_rul_hours=4.0,
                    diagnosis_summary="Direct guess.",
                    confidence=85,
                    procurement_mode="PRIMARY",
                    allocated_sku="SAP-PARK-902-KIT",
                    assigned_rig="RIG_ALPHA",
                    shift_window="IMMEDIATE",
                    shift_wait_hours=0.0,
                    operator_alert="Stop.",
                    technical_justification="Direct guess.",
                )
            if schema_cls is DiagnosisOutput:
                if "Ground Strata Disentanglement Ablated" in prompt and "alpha_t = MSE / tau): 0." in prompt:
                    # B3 salah menebak NOMINAL saat batuan keras
                    return DiagnosisOutput(
                        severity="NOMINAL",
                        dtc_code="DTC_0x00",
                        component="All Subsystems Nominal",
                        estimated_rul_hours=3600.0,
                        diagnosis_summary="No strata awareness.",
                        confidence=90,
                    )
                if it == 1 and "E[W_strata] = 3." in prompt and "Anomaly Flag: False" in prompt:
                    # Iter 1 false alarm lalu sembuh pada Iter 2
                    return DiagnosisOutput(
                        severity="CRITICAL",
                        dtc_code="SPN 520204 / FMI 14",
                        component="Hydraulic Spool Valve",
                        estimated_rul_hours=4.0,
                        diagnosis_summary="Initial false alarm.",
                        confidence=88,
                    )
                if "Anomaly Flag: False" in prompt:
                    is_hard = ("E[W_strata] = 2." in prompt) or ("E[W_strata] = 3." in prompt) or ("E[W_strata] = 4." in prompt)
                    return DiagnosisOutput(
                        severity="OPERATOR_DERATE" if is_hard else "NOMINAL",
                        dtc_code="DTC_0x00",
                        component="Hard Rock Load" if is_hard else "Nominal",
                        estimated_rul_hours=1200.0 if is_hard else 3600.0,
                        diagnosis_summary="Healthy.",
                        confidence=95,
                    )
                return DiagnosisOutput(
                    severity="CRITICAL",
                    dtc_code="SPN 520204 / FMI 14",
                    component="Hydraulic Spool Valve",
                    estimated_rul_hours=3.2,
                    diagnosis_summary="Fault.",
                    confidence=95,
                )
            return DispatchPlanOutput(
                procurement_mode="NONE" if "DTC Code: DTC_0x00" in prompt else "PRIMARY",
                allocated_sku="NULL" if "DTC Code: DTC_0x00" in prompt else "SAP-PARK-902-KIT",
                assigned_rig="NONE" if "DTC Code: DTC_0x00" in prompt else "RIG_ALPHA",
                shift_window="NONE" if "DTC Code: DTC_0x00" in prompt else "IMMEDIATE",
                shift_wait_hours=0.0,
                operator_alert="Directive.",
                technical_justification="Dispatch.",
            )

        set_mock_llm_handler(mock_ablation_llm)
        with tempfile.TemporaryDirectory() as tmpdir:
            res_dir = Path(tmpdir)
            run_ablation_study(
                benchmark_path=BENCHMARK_PATH,
                results_dir=res_dir,
                limit=10,
                workers=1,
                resume=False,
                request_spacing_s=0.0,
            )
            # Uji auto-resume tidak menulis baris duplikat
            lines_before = len((res_dir / "proposed.jsonl").read_text(encoding="utf-8").splitlines())
            run_ablation_study(
                benchmark_path=BENCHMARK_PATH,
                results_dir=res_dir,
                limit=10,
                workers=1,
                resume=True,
                request_spacing_s=0.0,
            )
            lines_after = len((res_dir / "proposed.jsonl").read_text(encoding="utf-8").splitlines())
            self.assertEqual(lines_before, 10)
            self.assertEqual(lines_after, 10)

            report = analyze_results(BENCHMARK_PATH, res_dir, generate_plots=True)
            self.assertEqual(report["ablation_summaries"]["proposed"]["n_evaluated"], 10)
            # Proposed wajib CVR_post_fs = 0.0%
            self.assertEqual(report["ablation_summaries"]["proposed"]["cvr_post_fs_pct"]["mean"], 0.0)
            self.assertTrue((res_dir / "ablation_summary.json").exists())
            self.assertTrue((res_dir / "ablation_tables.tex").exists())
            for fig_name in (
                "fig1_ablation_comparison.png",
                "fig2_reflexion_convergence.png",
                "fig3_violation_breakdown.png",
            ):
                fig_path = res_dir / "figures" / fig_name
                self.assertTrue(fig_path.exists() and fig_path.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
