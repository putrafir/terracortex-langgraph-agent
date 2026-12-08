"""
run_ablation_study.py — 4-Method Controlled Ablation Study Runner for TerraCortex Phase 3.
Menjalankan keempat mode secara identik atas experiments/benchmark_500.json:
1. direct_llm         (Baseline 1)
2. linear_no_verifier (Baseline 2)
3. no_confounder      (Baseline 3)
4. proposed           (Proposed Neuro-Symbolic Multi-Agent CSP, K_max=3)

Fitur Operasional:
- Checkpoint & Auto-Resume per skenario melalui JSONL (experiments/results/{mode}.jsonl)
- Konkurensi terkendali (ThreadPoolExecutor + delay ringan) untuk efisiensi API
- Mode stratified pilot (--limit 50 -> 10 per kategori x 5 = 50 skenario x 4 mode = 200 run)
- Strict allow_offline_fallback=False agar 100% angka berasal dari penalaran LLM nyata
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from dotenv import load_dotenv

load_dotenv()

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from app.graph import run_diagnostics_pipeline
from app.llm_client import DailyQuotaExhaustedError, get_configured_model, set_rpm_limit

ALL_ABLATION_MODES: List[str] = [
    "direct_llm",
    "linear_no_verifier",
    "no_confounder",
    "proposed",
]

DEFAULT_BENCHMARK_PATH = AGENT_ROOT / "experiments" / "benchmark_500.json"
DEFAULT_RESULTS_DIR = AGENT_ROOT / "experiments" / "results"


def load_stratified_scenarios(
    benchmark_path: Path, limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Memuat skenario dari benchmark_500.json. Jika limit disetel (mis. 50), mengambil
    sampel terstratifikasi seimbang dari 5 kategori (10 per kategori).
    """
    with open(benchmark_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    all_scenarios: List[Dict[str, Any]] = bundle["scenarios"]
    if limit is None or limit >= len(all_scenarios):
        return all_scenarios

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for sc in all_scenarios:
        by_cat.setdefault(sc["category"], []).append(sc)

    cats = list(by_cat.keys())
    per_cat = max(1, limit // len(cats))
    per_cat_lists: List[List[Dict[str, Any]]] = []
    for cat in cats:
        items = by_cat[cat]
        if cat == "true_fault_stockout_or_rig_conflict" and len(items) >= 100:
            # Jaga proporsi 50/50 antara total_stockout (0..49) & rig_conflict (50..99)
            half = per_cat // 2
            rem = per_cat - half
            bucket = list(items[:half]) + list(items[50 : 50 + rem])
        else:
            bucket = list(items[:per_cat])
        per_cat_lists.append(bucket)

    # Interleave round-robin agar semua 5 kategori selalu terwakili merata sejak awal
    selected: List[Dict[str, Any]] = []
    max_len = max((len(b) for b in per_cat_lists), default=0)
    for idx in range(max_len):
        for bucket in per_cat_lists:
            if idx < len(bucket):
                selected.append(bucket[idx])

    # Tambahkan sisa jika limit tidak habis dibagi 5
    if len(selected) < limit:
        seen = {s["scenario_id"] for s in selected}
        for sc in all_scenarios:
            if sc["scenario_id"] not in seen:
                selected.append(sc)
                seen.add(sc["scenario_id"])
                if len(selected) >= limit:
                    break
    return selected[:limit]


def load_completed_ids(jsonl_path: Path) -> Set[str]:
    """Membaca scenario_id yang sudah sukses tersimpan di JSONL untuk auto-resume."""
    completed: Set[str] = set()
    if not jsonl_path.exists():
        return completed
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("scenario_id") and not rec.get("error"):
                    completed.add(str(rec["scenario_id"]))
            except json.JSONDecodeError:
                continue
    return completed


def _execute_single_scenario(
    scenario: Dict[str, Any],
    ablation_mode: str,
    max_iterations: int,
    llm_model: str,
    request_spacing_s: float,
) -> Dict[str, Any]:
    if request_spacing_s > 0.0:
        time.sleep(request_spacing_s)

    sid = scenario["scenario_id"]
    t0 = time.perf_counter()
    try:
        state = run_diagnostics_pipeline(
            unit_id=scenario["unit_id"],
            unit_model=scenario["unit_model"],
            telemetry_observation=scenario["telemetry_observation"],
            sap_inventory_catalog=scenario["sap_inventory_catalog"],
            rig_schedule_snapshot=scenario["rig_schedule_snapshot"],
            shift_window_delays=scenario.get("shift_window_delays"),
            ablation_mode=ablation_mode,
            max_iterations=max_iterations,
            allow_offline_fallback=False,
            llm_model=llm_model,
        )
        return {
            "scenario_id": sid,
            "category": scenario["category"],
            "subcategory": scenario.get("subcategory", ""),
            "ablation_mode": ablation_mode,
            "llm_model": state.get("llm_model", llm_model),
            "llm_call_count": int(state.get("llm_call_count", 0)),
            "latency_ms": float(state.get("latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))),
            "csp_satisfied": bool(state.get("csp_satisfied", False)),
            "violated_constraints": dict(state.get("violated_constraints") or {}),
            "pre_failsafe_violations": dict(state.get("pre_failsafe_violations") or {}),
            "fail_safe_triggered": bool(state.get("fail_safe_triggered", False)),
            "candidate_decision": dict(state.get("candidate_decision") or {}),
            "pre_failsafe_decision": dict(state.get("pre_failsafe_decision") or {}),
            "reflexion_history": list(state.get("reflexion_history") or []),
            "execution_trace": list(state.get("execution_trace") or []),
            "error": None,
        }
    except DailyQuotaExhaustedError:
        raise
    except Exception as exc:
        return {
            "scenario_id": sid,
            "category": scenario["category"],
            "subcategory": scenario.get("subcategory", ""),
            "ablation_mode": ablation_mode,
            "llm_model": llm_model,
            "llm_call_count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_ablation_study(
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    modes: Optional[List[str]] = None,
    limit: Optional[int] = None,
    workers: int = 4,
    max_iterations: int = 3,
    llm_model: Optional[str] = None,
    resume: bool = True,
    request_spacing_s: float = 0.05,
    rpm_limit: float = 0.0,
    paired: bool = True,
) -> Dict[str, Path]:
    selected_modes = modes or list(ALL_ABLATION_MODES)
    model_name = get_configured_model(llm_model)
    set_rpm_limit(rpm_limit)
    effective_workers = 1 if (rpm_limit > 0.0 and rpm_limit <= 20.0) else workers
    scenarios = load_stratified_scenarios(benchmark_path, limit=limit)
    results_dir.mkdir(parents=True, exist_ok=True)

    output_files: Dict[str, Path] = {m: results_dir / f"{m}.jsonl" for m in selected_modes}
    for mode, jsonl_path in output_files.items():
        if not resume and jsonl_path.exists():
            jsonl_path.unlink()

    done_by_mode: Dict[str, Set[str]] = {
        m: (load_completed_ids(output_files[m]) if resume else set())
        for m in selected_modes
    }

    print("=" * 78)
    print(f"  TERRACORTEX ABLATION RUNNER | N={len(scenarios)} | modes={selected_modes}")
    print(
        f"  Model={model_name} | workers={effective_workers} | rpm_limit={rpm_limit} "
        f"| K_max={max_iterations} | paired={paired and effective_workers == 1} | resume={resume}"
    )
    for m in selected_modes:
        rem_m = sum(1 for sc in scenarios if sc["scenario_id"] not in done_by_mode[m])
        print(f"  [{m:<18}] already_done={len(done_by_mode[m]):>3} | pending={rem_m:>3}")
    print("=" * 78)

    # Paired sequential execution (ideal untuk cicilan Free Tier: 4 mode selalu seimbang bila RPD habis)
    if paired and effective_workers <= 1:
        t_start = time.perf_counter()
        ok_total = 0
        err_total = 0
        quota_stopped = False
        handles = {m: open(output_files[m], "a", encoding="utf-8") for m in selected_modes}
        try:
            for sc_idx, sc in enumerate(scenarios, start=1):
                sid = sc["scenario_id"]
                did_any = False
                for mode in selected_modes:
                    if sid in done_by_mode[mode]:
                        continue
                    try:
                        rec = _execute_single_scenario(sc, mode, max_iterations, model_name, request_spacing_s)
                    except DailyQuotaExhaustedError as qerr:
                        print(f"\n[STOPPED CLEANLY] Gemini daily quota (RPD) reached at {sid}/{mode}: {qerr}")
                        print("  Progress tersimpan aman. Jalankan ulang perintah yang sama besok untuk auto-resume.")
                        quota_stopped = True
                        break
                    handles[mode].write(json.dumps(rec) + "\n")
                    handles[mode].flush()
                    did_any = True
                    if rec.get("error"):
                        err_total += 1
                    else:
                        ok_total += 1
                        done_by_mode[mode].add(sid)
                if quota_stopped:
                    break
                if did_any and (sc_idx % 5 == 0 or sc_idx == len(scenarios)):
                    elapsed = time.perf_counter() - t_start
                    counts_str = ", ".join(f"{m}:{len(done_by_mode[m])}" for m in selected_modes)
                    print(f"  [Paired {sc_idx}/{len(scenarios)}] ok={ok_total}, err={err_total}, {elapsed:.1f}s | {counts_str}")
        finally:
            for h in handles.values():
                h.close()
        print("\n[Ablation Runner] Finished" + (" (stopped cleanly on daily quota)." if quota_stopped else " all requested scenarios."))
        return output_files

    for mode in selected_modes:
        jsonl_path = output_files[mode]
        done_ids = done_by_mode[mode]
        pending = [sc for sc in scenarios if sc["scenario_id"] not in done_ids]

        print(f"\n[Mode: {mode}] total={len(scenarios)} | already_done={len(done_ids)} | pending={len(pending)}")
        if not pending:
            continue

        lock = threading.Lock()
        ok_count = 0
        err_count = 0
        t_mode_start = time.perf_counter()

        with open(jsonl_path, "a", encoding="utf-8") as fout:
            if effective_workers <= 1:
                for idx, sc in enumerate(pending, start=1):
                    try:
                        rec = _execute_single_scenario(sc, mode, max_iterations, model_name, request_spacing_s)
                    except DailyQuotaExhaustedError as qerr:
                        print(f"\n[STOPPED CLEANLY] Gemini daily quota (RPD) reached at {sc['scenario_id']}/{mode}: {qerr}")
                        return output_files
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if rec.get("error"):
                        err_count += 1
                    else:
                        ok_count += 1
                    if idx % 10 == 0 or idx == len(pending):
                        elapsed = time.perf_counter() - t_mode_start
                        print(f"  [{mode}] {idx}/{len(pending)} done (ok={ok_count}, err={err_count}, {elapsed:.1f}s)")
            else:
                with ThreadPoolExecutor(max_workers=effective_workers) as ex:
                    futures = [
                        ex.submit(_execute_single_scenario, sc, mode, max_iterations, model_name, request_spacing_s)
                        for sc in pending
                    ]
                    completed_now = 0
                    for fut in as_completed(futures):
                        rec = fut.result()
                        with lock:
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            completed_now += 1
                            if rec.get("error"):
                                err_count += 1
                            else:
                                ok_count += 1
                            if completed_now % 10 == 0 or completed_now == len(pending):
                                elapsed = time.perf_counter() - t_mode_start
                                print(
                                    f"  [{mode}] {completed_now}/{len(pending)} done "
                                    f"(ok={ok_count}, err={err_count}, {elapsed:.1f}s)"
                                )

    print("\n[Ablation Runner] Finished all requested modes.")
    return output_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TerraCortex 4-Method Ablation Study")
    parser.add_argument("--benchmark", type=str, default=str(DEFAULT_BENCHMARK_PATH))
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--modes", nargs="+", default=ALL_ABLATION_MODES, choices=ALL_ABLATION_MODES)
    parser.add_argument("--limit", type=int, default=None, help="Stratified subset size (e.g. 50 for pilot)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing JSONL instead of resuming")
    parser.add_argument("--spacing", type=float, default=0.05)
    parser.add_argument("--rpm", type=float, default=14.0, help="Client-side RPM cap (14 for Free Tier, 0 for Paid/unlimited)")
    args = parser.parse_args()

    run_ablation_study(
        benchmark_path=Path(args.benchmark),
        results_dir=Path(args.results_dir),
        modes=args.modes,
        limit=args.limit,
        workers=args.workers,
        max_iterations=args.max_iterations,
        llm_model=args.model,
        resume=not args.no_resume,
        request_spacing_s=args.spacing,
        rpm_limit=args.rpm,
    )
