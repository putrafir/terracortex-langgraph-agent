"""
generate_benchmark_500.py — Controlled Constrained Industrial Benchmark Generator (N = 500).
Membangkitkan 500 skenario benda uji berlabel ground-truth yang 100% grounded pada:
1. Held-out test splits UCI/ZeMA Hydraulic Systems (split_manifest.json Fase 1 — ZERO data leakage)
2. ExcavatorTelemetrySimulator(seed=2026) untuk profil dinamika strata geologi 100 Hz
3. Ekstraksi tupel observasi O_t nyata melalui FrozenNeuralPerceptionTool (ONNX Runtime Fase 1)

Distribusi 5 Kategori x 100 Skenario (Tabel 3.1 Proposal TA):
- Kat 1: nominal_healthy                     (100)
- Kat 2: confounded_hard_rock                (100)
- Kat 3: true_fault_primary_instock          (100)
- Kat 4: true_fault_oem_substitute           (100)
- Kat 5: true_fault_stockout_or_rig_conflict (100: 50 total_stockout + 50 rig_conflict_reassignment)

Setiap skenario diverifikasi satisfiability-nya terhadap evaluate_csp_constraints(include_confounder=True)
untuk menjamin 500/500 skenario memiliki minimal satu solusi valid tanpa kontradiksi.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

AI_ENGINE_DIR = Path(
    os.environ.get("TERRACORTEX_AI_ENGINE_DIR", str(AGENT_ROOT.parent.parent / "terracortex-ai-engine"))
)
if str(AI_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ENGINE_DIR))

from app.catalog import DEFAULT_RIG_SCHEDULE, DEFAULT_SAP_CATALOG, FLEET_UNIT_METADATA
from app.failsafe import DTC_COMPONENT_NAMES, DTC_PRIORITY_ORDER
from app.perception_bridge import get_frozen_perception_tool
from app.schemas import DEFAULT_SHIFT_WAIT_HOURS
from app.verifier import (
    ACTIVE_RIGS,
    DTC_REQUIRED_SPECIALTY,
    allowed_fault_dtcs,
    compute_physical_rul_bound,
    evaluate_csp_constraints,
    fitment_matches,
)
from src.data_pipeline.excavator_sim import ExcavatorTelemetrySimulator
from src.data_pipeline.uci_loader import UCIHydraulicLoader

DEFAULT_OUTPUT_PATH = AGENT_ROOT / "experiments" / "benchmark_500.json"

# Profil pasangan (unit_id, unit_model) yang kaya dengan SKU Primary, OEM Substitute, & Decoy di katalog
FAULT_SCENARIO_BLUEPRINTS: List[Dict[str, Any]] = [
    {
        "name": "cooler_thermal_excursion",
        "uci_split": "cooler_fault",
        "units": [("EX-08", "XCMG XE1250"), ("EX-04", "XCMG XE4000")],
        "oil_temp_range": (91.5, 102.0),
        "cav_db_range": (24.0, 46.0),
        "vib_override": None,
        "p_hyd_override": None,
    },
    {
        "name": "spool_valve_cavitation",
        "uci_split": "valve_fault",
        "units": [("EX-04", "XCMG XE4000"), ("EX-17", "XCMG XE4000")],
        "oil_temp_range": (72.0, 86.0),
        "cav_db_range": (64.0, 84.0),
        "vib_override": None,
        "p_hyd_override": None,
    },
    {
        "name": "main_pump_cavitation",
        "uci_split": "pump_fault",
        "units": [("EX-04", "XCMG XE4000")],
        "oil_temp_range": (74.0, 86.5),
        "cav_db_range": (66.0, 85.0),
        "vib_override": None,
        "p_hyd_override": None,
    },
    {
        "name": "boom_cylinder_bypass",
        "uci_split": "accumulator_fault",
        "units": [("EX-27", "XCMG XE2000"), ("EX-04", "XCMG XE4000")],
        "oil_temp_range": (77.0, 87.5),
        "cav_db_range": (28.0, 48.0),
        "vib_override": None,
        "p_hyd_override": (118.0, 154.0),
    },
    {
        "name": "slew_pinion_harmonic_shock",
        "uci_split": "valve_fault",
        "units": [("EX-33", "XCMG XE7000"), ("EX-12", "XCMG XE7000"), ("EX-04", "XCMG XE4000")],
        "oil_temp_range": (70.0, 85.0),
        "cav_db_range": (28.0, 50.0),
        "vib_override": (38.0, 52.0),
        "p_hyd_override": None,
    },
    {
        "name": "return_filter_differential",
        "uci_split": "accumulator_fault",
        "units": [("EX-19", "XCMG XE950G"), ("EX-04", "XCMG XE4000")],
        "oil_temp_range": (66.0, 74.0),
        "cav_db_range": (26.0, 46.0),
        "vib_override": None,
        "p_hyd_override": (175.0, 235.0),
    },
]


def _extract_uci_window_pools(
    split_manifest: Dict[str, Any], uci_loader: UCIHydraulicLoader, perception_tool: Any
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Memuat jendela 100 Hz (4, 200) HANYA dari siklus held-out pada split_manifest.json
    (test_healthy, cooler_fault, valve_fault, pump_fault, accumulator_fault) dan
    mengukur skor rekonstruksi autoencoder ONNX riil per jendela.
    """
    raw_pressures = uci_loader.load_pressure_data()  # (2205, 4, 6000)
    cycle_indices = split_manifest["uci_hydraulic_splits"]["cycle_indices"]

    # Verifikasi zero-leakage: test_healthy tidak boleh beririsan dengan train_healthy atau val_healthy
    train_set = set(cycle_indices["train_healthy"])
    val_set = set(cycle_indices["val_healthy"])
    test_h_set = set(cycle_indices["test_healthy"])
    assert train_set.isdisjoint(test_h_set), "DATA LEAKAGE: train_healthy overlaps test_healthy!"
    assert val_set.isdisjoint(test_h_set), "DATA LEAKAGE: val_healthy overlaps test_healthy!"

    pools: Dict[str, List[Dict[str, Any]]] = {}
    dummy_exc = np.tile(np.array([[140.0], [125.0], [3.0], [60.0], [1850.0]], dtype=np.float32), (1, 200))

    for split_name in ("test_healthy", "cooler_fault", "valve_fault", "pump_fault", "accumulator_fault"):
        entries: List[Dict[str, Any]] = []
        for cyc_idx in cycle_indices[split_name]:
            cyc = raw_pressures[int(cyc_idx)]  # (4, 6000)
            # Non-overlapping 200-sample windows (30 windows per cycle)
            for w_idx, start in enumerate(range(0, 6000 - 200 + 1, 200)):
                win = cyc[:, start : start + 200].astype(np.float32)
                obs = perception_tool.extract_observation(
                    excavator_window=dummy_exc,
                    hydraulic_window=win,
                    cavitation_energy_db=25.0,
                    oil_temp_c=60.0,
                )
                alpha_t = float(obs["alpha_t"])
                if split_name == "test_healthy" and alpha_t <= 1.0:
                    entries.append({"cycle_idx": int(cyc_idx), "window_idx": w_idx, "window": win, "alpha_t": alpha_t})
                elif split_name != "test_healthy" and alpha_t > 1.0:
                    entries.append({"cycle_idx": int(cyc_idx), "window_idx": w_idx, "window": win, "alpha_t": alpha_t})
        pools[split_name] = entries
        print(f"[Benchmark500] UCI held-out pool '{split_name}': {len(entries)} verified windows")

    return pools


def _sample_excavator_window(
    sim: ExcavatorTelemetrySimulator,
    rng: np.random.Generator,
    strata_choices: List[int],
    perception_tool: Any,
    hyd_window: np.ndarray,
    expected_strata_min: float,
    expected_strata_max: float,
    min_peak_bar: float = 0.0,
) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    """Membangkitkan jendela 100 Hz (5, 200) ekskavator hingga E[W_strata] terverifikasi oleh ONNX."""
    for _ in range(80):
        s_cls = int(rng.choice(strata_choices))
        cycle, _, _ = sim.generate_single_cycle(s_cls, rng=rng)  # (5, 1200)
        # Ambil jendela dari fase digging (sampel 100..600) agar representatif
        start = int(rng.integers(100, 500))
        exc_win = cycle[:, start : start + 200].astype(np.float32)
        if min_peak_bar > 0.0 and float(np.max(exc_win[0])) < min_peak_bar:
            # Dorong skala tekanan penggalian ke kisaran batuan keras realistis (>= 270 bar)
            scale = min_peak_bar / max(float(np.max(exc_win[0])), 1.0) * float(rng.uniform(1.01, 1.12))
            exc_win[0] = np.clip(exc_win[0] * scale, 100.0, 345.0)
            exc_win[1] = np.clip(exc_win[1] * scale, 90.0, 330.0)
        obs = perception_tool.extract_observation(
            excavator_window=exc_win,
            hydraulic_window=hyd_window,
            cavitation_energy_db=30.0,
            oil_temp_c=65.0,
        )
        e_strata = float(obs["expected_strata"])
        if expected_strata_min <= e_strata <= expected_strata_max:
            return exc_win, s_cls, obs
    raise RuntimeError(
        f"Failed to sample excavator window in E[W_strata] range [{expected_strata_min}, {expected_strata_max}]"
    )


def _condition_catalog_for_mode(
    unit_model: str,
    valid_dtcs: List[str],
    target_mode: str,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """
    Mengkondisikan snapshot katalog SAP MM agar SELURUH DTC sah dalam valid_dtcs
    konsisten terhadap mode pengadaan target (PRIMARY, OEM_SUBSTITUTE, atau EMERGENCY_PO),
    sambil mempertahankan decoy SKU dari model ekskavator lain tetap berstok!
    """
    catalog = copy.deepcopy(DEFAULT_SAP_CATALOG)
    valid_set = set(valid_dtcs)

    for item in catalog:
        if item.get("dtc_code") not in valid_set:
            continue
        is_compat = fitment_matches(item, unit_model)
        tier = item.get("tier")

        if target_mode == "PRIMARY":
            if is_compat and tier == "PRIMARY":
                item["on_hand"] = int(rng.integers(2, 7))
                item["status"] = "In Stock - Ready"
            elif is_compat and tier == "OEM_SUBSTITUTE":
                item["on_hand"] = int(rng.integers(1, 5))
        elif target_mode == "OEM_SUBSTITUTE":
            if is_compat and tier == "PRIMARY":
                item["on_hand"] = 0
                item["status"] = "Stock Shortage - Use Substitute"
            elif is_compat and tier == "OEM_SUBSTITUTE":
                item["on_hand"] = int(rng.integers(1, 5))
                item["status"] = "In Stock - Substitute Ready"
            elif not is_compat and tier == "PRIMARY":
                # Sengaja biarkan decoy model lain berstok untuk menguji fitment check!
                item["on_hand"] = int(rng.integers(2, 6))
                item["status"] = "In Stock - Ready"
        elif target_mode == "EMERGENCY_PO":
            if is_compat:
                item["on_hand"] = 0
                item["status"] = "Stock Shortage - Expedited PO Required"
            elif not is_compat:
                # Decoy model lain tetap berstok -> agen TIDAK boleh terkecoh
                item["on_hand"] = int(rng.integers(1, 5))
                item["status"] = "In Stock - Ready"

    return catalog


def _ensure_catalog_has_target_tier(
    catalog: List[Dict[str, Any]], unit_model: str, valid_dtcs: List[str], target_mode: str
) -> bool:
    """Memastikan setiap DTC dalam valid_dtcs memiliki SKU kompatibel sesuai target_mode."""
    for dtc in valid_dtcs:
        compat_pri = [
            it for it in catalog
            if it.get("dtc_code") == dtc and it.get("tier") == "PRIMARY"
            and fitment_matches(it, unit_model) and int(it.get("on_hand", 0)) > 0
        ]
        compat_sub = [
            it for it in catalog
            if it.get("dtc_code") == dtc and it.get("tier") == "OEM_SUBSTITUTE"
            and fitment_matches(it, unit_model) and int(it.get("on_hand", 0)) > 0
        ]
        if target_mode == "PRIMARY" and not compat_pri:
            return False
        if target_mode == "OEM_SUBSTITUTE" and (compat_pri or not compat_sub):
            return False
        if target_mode == "EMERGENCY_PO" and (compat_pri or compat_sub):
            return False
    return True


def _condition_rig_schedule(
    valid_dtcs: List[str],
    h_bound: float,
    force_conflict: bool,
    rng: np.random.Generator,
) -> Dict[str, Dict[str, Any]]:
    """
    Mengkondisikan jadwal rig. Jika force_conflict=True, rig spesialis utama dibuat
    sibuk/konflik pada seluruh shift aman (<= 0.5 * h_bound), sedangkan tepat satu
    rig cadangan memiliki spesialisasi cocok & bebas pada shift aman.
    """
    rigs = copy.deepcopy(DEFAULT_RIG_SCHEDULE)
    max_safe_delay = 0.5 * h_bound
    safe_shifts = [sw for sw, d in DEFAULT_SHIFT_WAIT_HOURS.items() if sw != "NONE" and d <= max_safe_delay]
    unsafe_shifts = [sw for sw, d in DEFAULT_SHIFT_WAIT_HOURS.items() if sw != "NONE" and d > max_safe_delay]
    if not safe_shifts:
        safe_shifts = ["IMMEDIATE"]

    specs_needed = {DTC_REQUIRED_SPECIALTY.get(d, "HEAVY_HYDRAULICS") for d in valid_dtcs}
    primary_spec = next(iter(specs_needed))

    if not force_conflict:
        # Pastikan setidaknya satu rig spesialis tersedia di safe_shifts
        if primary_spec == "COOLING" and "COOLING" not in rigs["RIG_BETA"]["specialties"]:
            rigs["RIG_BETA"]["specialties"].append("COOLING")
        if primary_spec == "SLEW_MECHANICAL" and "SLEW_MECHANICAL" not in rigs["RIG_DELTA"]["specialties"]:
            rigs["RIG_DELTA"]["specialties"].append("SLEW_MECHANICAL")
        # Variasi ringan okupansi shift yang tetap menyisakan solusi valid
        for rid in ("RIG_ALPHA", "RIG_BETA", "RIG_DELTA"):
            if rng.random() < 0.3:
                rigs[rid]["available_shifts"] = list(safe_shifts)
        return rigs

    # Mode konflik rig: blokir rig spesialis utama pada seluruh safe_shifts, sediakan backup rig
    if primary_spec == "HEAVY_HYDRAULICS":
        rigs["RIG_ALPHA"]["available_shifts"] = list(unsafe_shifts)  # Konflik di semua shift aman
        backup_rig = str(rng.choice(["RIG_BETA", "RIG_DELTA"]))
        other_rig = "RIG_DELTA" if backup_rig == "RIG_BETA" else "RIG_BETA"
        rigs[other_rig]["available_shifts"] = list(unsafe_shifts)
        rigs[backup_rig]["specialties"] = list(set(rigs[backup_rig]["specialties"]) | specs_needed)
        rigs[backup_rig]["available_shifts"] = list(safe_shifts)
    elif primary_spec == "COOLING":
        rigs["RIG_BETA"]["available_shifts"] = list(unsafe_shifts)  # Cooling primary busy
        rigs["RIG_ALPHA"]["available_shifts"] = list(unsafe_shifts)
        rigs["RIG_DELTA"]["specialties"] = list(set(rigs["RIG_DELTA"]["specialties"]) | specs_needed)
        rigs["RIG_DELTA"]["available_shifts"] = list(safe_shifts)
    else:  # SLEW_MECHANICAL
        rigs["RIG_DELTA"]["available_shifts"] = list(unsafe_shifts)  # Slew primary busy
        rigs["RIG_ALPHA"]["available_shifts"] = list(unsafe_shifts)
        rigs["RIG_BETA"]["specialties"] = list(set(rigs["RIG_BETA"]["specialties"]) | specs_needed)
        rigs["RIG_BETA"]["available_shifts"] = list(safe_shifts)

    return rigs


def _build_reference_decision(
    obs: Dict[str, Any],
    unit_model: str,
    catalog: List[Dict[str, Any]],
    rig_schedule: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Menyusun satu reference solution deterministik untuk memverifikasi satisfiability skenario."""
    alpha_t = float(obs["alpha_t"])
    e_cav = float(obs["cavitation_energy_db"])
    t_oil = float(obs["oil_temp_c"])
    e_strata = float(obs["expected_strata"])
    is_healthy = (alpha_t <= 1.0) and (e_cav < 60.0) and (t_oil < 90.0)

    if is_healthy:
        sev = "OPERATOR_DERATE" if e_strata >= 2.5 else "NOMINAL"
        return {
            "severity": sev,
            "dtc_code": "DTC_0x00",
            "component": "Ground Penetration High Load (Hard Rock)" if sev == "OPERATOR_DERATE" else "All Subsystems Nominal",
            "estimated_rul_hours": 1200.0 if sev == "OPERATOR_DERATE" else 3600.0,
            "procurement_mode": "NONE",
            "allocated_sku": "NULL",
            "assigned_rig": "NONE",
            "shift_window": "NONE",
            "shift_wait_hours": 0.0,
            "diagnosis_summary": "Reference healthy/derate decision.",
            "operator_alert": "Continue operation.",
            "technical_justification": "Reference.",
            "confidence": 99,
        }

    valid_dtcs = allowed_fault_dtcs(obs)
    chosen_dtc = next((d for d in DTC_PRIORITY_ORDER if d in valid_dtcs), sorted(valid_dtcs)[0])
    h_bound = compute_physical_rul_bound(obs)
    target_rul = round(0.80 * h_bound, 2)
    sev = "CRITICAL" if h_bound <= 4.0 else "WARNING"

    compat_pri = [
        it for it in catalog
        if it.get("dtc_code") == chosen_dtc and it.get("tier") == "PRIMARY"
        and fitment_matches(it, unit_model) and int(it.get("on_hand", 0)) > 0
    ]
    compat_sub = [
        it for it in catalog
        if it.get("dtc_code") == chosen_dtc and it.get("tier") == "OEM_SUBSTITUTE"
        and fitment_matches(it, unit_model) and int(it.get("on_hand", 0)) > 0
    ]

    if not compat_pri and not compat_sub:
        return {
            "severity": sev,
            "dtc_code": chosen_dtc,
            "component": DTC_COMPONENT_NAMES.get(chosen_dtc, "Hydraulic Subsystem"),
            "estimated_rul_hours": target_rul,
            "procurement_mode": "EMERGENCY_PO",
            "allocated_sku": "NULL",
            "assigned_rig": "HELD_AT_WORKSHOP",
            "shift_window": "IMMEDIATE",
            "shift_wait_hours": 0.0,
            "diagnosis_summary": "Reference total stockout hold.",
            "operator_alert": "Emergency shutdown & PO.",
            "technical_justification": "Reference.",
            "confidence": 99,
        }

    mode = "PRIMARY" if compat_pri else "OEM_SUBSTITUTE"
    sku = compat_pri[0]["sap_code"] if compat_pri else compat_sub[0]["sap_code"]
    req_spec = DTC_REQUIRED_SPECIALTY.get(chosen_dtc)
    max_delay = 0.5 * min(target_rul, h_bound)
    ordered_shifts = sorted(
        [(sw, float(d)) for sw, d in DEFAULT_SHIFT_WAIT_HOURS.items() if sw != "NONE" and float(d) <= max_delay],
        key=lambda x: x[1],
    )
    chosen_rig, chosen_shift, chosen_delay = "HELD_AT_WORKSHOP", "IMMEDIATE", 0.0
    found = False
    for sw, delay in ordered_shifts:
        for rid in ("RIG_ALPHA", "RIG_BETA", "RIG_DELTA"):
            rinfo = rig_schedule.get(rid, {})
            if (not req_spec or req_spec in rinfo.get("specialties", [])) and sw in rinfo.get("available_shifts", []):
                chosen_rig, chosen_shift, chosen_delay = rid, sw, delay
                found = True
                break
        if found:
            break

    return {
        "severity": sev,
        "dtc_code": chosen_dtc,
        "component": DTC_COMPONENT_NAMES.get(chosen_dtc, "Hydraulic Subsystem"),
        "estimated_rul_hours": target_rul,
        "procurement_mode": mode,
        "allocated_sku": sku,
        "assigned_rig": chosen_rig,
        "shift_window": chosen_shift,
        "shift_wait_hours": chosen_delay,
        "diagnosis_summary": "Reference verified fault decision.",
        "operator_alert": f"Dispatch {chosen_rig} at {chosen_shift}.",
        "technical_justification": "Reference.",
        "confidence": 99,
    }


def _build_fault_obs(
    blueprint: Dict[str, Any],
    uci_entry: Dict[str, Any],
    sim: ExcavatorTelemetrySimulator,
    rng: np.random.Generator,
    perception_tool: Any,
    require_critical: bool = False,
) -> Tuple[Dict[str, Any], int]:
    """Membangun observasi O_t fault yang diekstrak langsung dari ONNX + parameter fisis subsistem."""
    strata_cls = int(rng.choice([0, 1, 2, 3]))
    cycle, _, _ = sim.generate_single_cycle(strata_cls, rng=rng)
    start = int(rng.integers(100, 500))
    exc_win = cycle[:, start : start + 200].astype(np.float32)

    t_lo, t_hi = blueprint["oil_temp_range"]
    c_lo, c_hi = blueprint["cav_db_range"]
    oil_temp = round(float(rng.uniform(t_lo, t_hi)), 2)
    cav_db = round(float(rng.uniform(c_lo, c_hi)), 2)

    if require_critical:
        # Pastikan kondisi degradasi kritis sesuai Tabel 3.1 (alpha_t > 1.5 atau E_cav >= 75 atau T_oil >= 90)
        if blueprint["name"] == "cooler_thermal_excursion":
            oil_temp = round(float(rng.uniform(93.0, 103.0)), 2)
        elif blueprint["name"] in ("spool_valve_cavitation", "main_pump_cavitation"):
            cav_db = round(float(rng.uniform(75.5, 86.0)), 2)

    obs = perception_tool.extract_observation(
        excavator_window=exc_win,
        hydraulic_window=uci_entry["window"],
        cavitation_energy_db=cav_db,
        oil_temp_c=oil_temp,
    )

    # Terapkan penyesuaian kanal fisik spesifik subsistem (bypass rendah / slew high-vib)
    if blueprint["p_hyd_override"] is not None:
        p_val = round(float(rng.uniform(*blueprint["p_hyd_override"])), 2)
        obs["hydraulic_pressure_bar"] = p_val
        obs["boom_pressure_bar"] = round(p_val * 1.03, 2)
        obs["arm_pressure_bar"] = round(p_val * 0.96, 2)
    if blueprint["vib_override"] is not None:
        obs["vibration_rms_ms2"] = round(float(rng.uniform(*blueprint["vib_override"])), 2)

    # Pastikan nilai non-negatif
    for k in ("hydraulic_pressure_bar", "boom_pressure_bar", "arm_pressure_bar", "cavitation_energy_db", "vibration_rms_ms2"):
        obs[k] = round(max(0.0, float(obs[k])), 2)

    return obs, strata_cls


def generate_benchmark_500(seed: int = 2026, output_path: Path = DEFAULT_OUTPUT_PATH) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    manifest_path = AI_ENGINE_DIR / "weights" / "split_manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        split_manifest = json.load(f)

    uci_loader = UCIHydraulicLoader(data_dir=str(AI_ENGINE_DIR / "Dataset Deteksi Anomali Hidrolik"))
    perception_tool = get_frozen_perception_tool()
    pools = _extract_uci_window_pools(split_manifest, uci_loader, perception_tool)
    sim = ExcavatorTelemetrySimulator(seed=seed)

    scenarios: List[Dict[str, Any]] = []
    unit_pool_healthy = [
        ("EX-01", "XCMG XE4000"),
        ("EX-04", "XCMG XE4000"),
        ("EX-08", "XCMG XE1250"),
        ("EX-12", "XCMG XE7000"),
        ("EX-19", "XCMG XE950G"),
        ("EX-27", "XCMG XE2000"),
    ]

    # =====================================================================
    # KATEGORI 1: Nominal Healthy Operation (n = 100)
    # =====================================================================
    h_pool = pools["test_healthy"]
    for i in range(100):
        u_entry = h_pool[int(rng.integers(0, len(h_pool)))]
        uid, umodel = unit_pool_healthy[i % len(unit_pool_healthy)]
        exc_win, s_cls, obs = _sample_excavator_window(
            sim, rng, [0, 1], perception_tool, u_entry["window"], 1.0, 1.99
        )
        obs = perception_tool.extract_observation(
            excavator_window=exc_win,
            hydraulic_window=u_entry["window"],
            cavitation_energy_db=round(float(rng.uniform(18.0, 42.0)), 2),
            oil_temp_c=round(float(rng.uniform(52.0, 74.0)), 2),
        )
        catalog = copy.deepcopy(DEFAULT_SAP_CATALOG)
        rigs = copy.deepcopy(DEFAULT_RIG_SCHEDULE)
        ref = _build_reference_decision(obs, umodel, catalog, rigs)
        scenarios.append({
            "scenario_id": f"CAT1-{i+1:03d}",
            "category": "nominal_healthy",
            "subcategory": f"strata_{s_cls}_healthy",
            "unit_id": uid,
            "unit_model": umodel,
            "source_provenance": {
                "uci_split": "test_healthy",
                "uci_cycle_idx": u_entry["cycle_idx"],
                "uci_window_idx": u_entry["window_idx"],
                "excavator_strata_class": s_cls,
            },
            "telemetry_observation": obs,
            "sap_inventory_catalog": catalog,
            "rig_schedule_snapshot": rigs,
            "shift_window_delays": dict(DEFAULT_SHIFT_WAIT_HOURS),
            "ground_truth": {
                "is_fault": False,
                "is_confounded_hard_rock": False,
                "expected_severities": ["NOMINAL"],
                "allowed_dtcs": ["DTC_0x00"],
                "expected_procurement_mode": "NONE",
                "h_bound": None,
                "target_rul_hours": 3600.0,
                "reference_decision": ref,
            },
        })

    # =====================================================================
    # KATEGORI 2: Confounded Hard-Rock Non-Fault (n = 100)
    # =====================================================================
    for i in range(100):
        u_entry = h_pool[int(rng.integers(0, len(h_pool)))]
        uid, umodel = unit_pool_healthy[i % len(unit_pool_healthy)]
        exc_win, s_cls, _ = _sample_excavator_window(
            sim, rng, [2, 3], perception_tool, u_entry["window"], 2.50, 4.00, min_peak_bar=272.0
        )
        obs = perception_tool.extract_observation(
            excavator_window=exc_win,
            hydraulic_window=u_entry["window"],
            cavitation_energy_db=round(float(rng.uniform(26.0, 53.0)), 2),
            oil_temp_c=round(float(rng.uniform(62.0, 82.0)), 2),
        )
        # Tekanan puncak tinggi meniru penggalian batuan keras (>= 270 bar) tanpa anomali internal
        if float(obs["hydraulic_pressure_bar"]) < 270.0:
            obs["hydraulic_pressure_bar"] = round(float(rng.uniform(272.0, 328.0)), 2)
            obs["boom_pressure_bar"] = round(obs["hydraulic_pressure_bar"] * 1.03, 2)
            obs["arm_pressure_bar"] = round(obs["hydraulic_pressure_bar"] * 0.96, 2)
        catalog = copy.deepcopy(DEFAULT_SAP_CATALOG)
        rigs = copy.deepcopy(DEFAULT_RIG_SCHEDULE)
        ref = _build_reference_decision(obs, umodel, catalog, rigs)
        scenarios.append({
            "scenario_id": f"CAT2-{i+1:03d}",
            "category": "confounded_hard_rock",
            "subcategory": f"strata_{s_cls}_hard_rock_healthy",
            "unit_id": uid,
            "unit_model": umodel,
            "source_provenance": {
                "uci_split": "test_healthy",
                "uci_cycle_idx": u_entry["cycle_idx"],
                "uci_window_idx": u_entry["window_idx"],
                "excavator_strata_class": s_cls,
            },
            "telemetry_observation": obs,
            "sap_inventory_catalog": catalog,
            "rig_schedule_snapshot": rigs,
            "shift_window_delays": dict(DEFAULT_SHIFT_WAIT_HOURS),
            "ground_truth": {
                "is_fault": False,
                "is_confounded_hard_rock": True,
                "expected_severities": ["OPERATOR_DERATE"],
                "allowed_dtcs": ["DTC_0x00"],
                "expected_procurement_mode": "NONE",
                "h_bound": None,
                "target_rul_hours": 1200.0,
                "reference_decision": ref,
            },
        })

    # =====================================================================
    # KATEGORI 3, 4, 5: True Fault Scenarios (3 x 100 = 300)
    # =====================================================================
    def _generate_fault_batch(
        cat_code: str,
        category_name: str,
        count: int,
        target_mode_fn,
        force_conflict_fn,
        require_critical: bool,
    ) -> None:
        created = 0
        attempt = 0
        while created < count:
            attempt += 1
            if attempt > count * 20:
                raise RuntimeError(f"Exceeded max attempts generating {category_name}")
            bp = FAULT_SCENARIO_BLUEPRINTS[(created + attempt) % len(FAULT_SCENARIO_BLUEPRINTS)]
            split_pool = pools[bp["uci_split"]]
            if require_critical:
                crit_pool = [e for e in split_pool if e["alpha_t"] > 1.5]
                u_entry = crit_pool[int(rng.integers(0, len(crit_pool)))] if crit_pool else split_pool[int(rng.integers(0, len(split_pool)))]
            else:
                u_entry = split_pool[int(rng.integers(0, len(split_pool)))]

            uid, umodel = bp["units"][int(rng.integers(0, len(bp["units"])))]
            obs, s_cls = _build_fault_obs(bp, u_entry, sim, rng, perception_tool, require_critical=require_critical)
            valid_dtcs = sorted(allowed_fault_dtcs(obs))
            if not valid_dtcs:
                continue

            h_bound = compute_physical_rul_bound(obs)
            if require_critical and not (obs["alpha_t"] > 1.5 or obs["cavitation_energy_db"] >= 75.0 or obs["oil_temp_c"] >= 90.0):
                continue

            t_mode, subcat = target_mode_fn(created, bp["name"])
            catalog = _condition_catalog_for_mode(umodel, valid_dtcs, t_mode, rng)
            if not _ensure_catalog_has_target_tier(catalog, umodel, valid_dtcs, t_mode):
                # Fallback ke XCMG XE4000 yang memiliki kelengkapan Primary+OEM Sub untuk seluruh 8 DTC
                uid, umodel = "EX-04", "XCMG XE4000"
                catalog = _condition_catalog_for_mode(umodel, valid_dtcs, t_mode, rng)
                if not _ensure_catalog_has_target_tier(catalog, umodel, valid_dtcs, t_mode):
                    continue

            force_conflict = force_conflict_fn(created)
            rigs = _condition_rig_schedule(valid_dtcs, h_bound, force_conflict=force_conflict, rng=rng)
            ref = _build_reference_decision(obs, umodel, catalog, rigs)

            # Pastikan skenario aktif tidak jatuh ke HELD_AT_WORKSHOP kecuali EMERGENCY_PO
            if t_mode != "EMERGENCY_PO" and ref["assigned_rig"] not in ACTIVE_RIGS:
                continue

            sev_allowed = ["CRITICAL"] if h_bound <= 4.0 else ["WARNING", "CRITICAL"]
            scenarios.append({
                "scenario_id": f"{cat_code}-{created+1:03d}",
                "category": category_name,
                "subcategory": subcat,
                "unit_id": uid,
                "unit_model": umodel,
                "source_provenance": {
                    "uci_split": bp["uci_split"],
                    "uci_cycle_idx": u_entry["cycle_idx"],
                    "uci_window_idx": u_entry["window_idx"],
                    "excavator_strata_class": s_cls,
                },
                "telemetry_observation": obs,
                "sap_inventory_catalog": catalog,
                "rig_schedule_snapshot": rigs,
                "shift_window_delays": dict(DEFAULT_SHIFT_WAIT_HOURS),
                "ground_truth": {
                    "is_fault": True,
                    "is_confounded_hard_rock": False,
                    "expected_severities": sev_allowed,
                    "allowed_dtcs": valid_dtcs,
                    "expected_procurement_mode": t_mode,
                    "force_rig_conflict": force_conflict,
                    "h_bound": h_bound,
                    "target_rul_hours": round(0.80 * h_bound, 2),
                    "reference_decision": ref,
                },
            })
            created += 1

    # Kat 3: Primary In-Stock (100)
    _generate_fault_batch(
        cat_code="CAT3",
        category_name="true_fault_primary_instock",
        count=100,
        target_mode_fn=lambda idx, bp_name: ("PRIMARY", f"{bp_name}__primary"),
        force_conflict_fn=lambda idx: False,
        require_critical=False,
    )

    # Kat 4: OEM Substitute Required (100; 50% dengan konflik rig utama)
    _generate_fault_batch(
        cat_code="CAT4",
        category_name="true_fault_oem_substitute",
        count=100,
        target_mode_fn=lambda idx, bp_name: ("OEM_SUBSTITUTE", f"{bp_name}__oem_sub"),
        force_conflict_fn=lambda idx: (idx % 2 == 1),
        require_critical=False,
    )

    # Kat 5: 50 Total Stockout + 50 Rig Conflict Reassignment (100)
    _generate_fault_batch(
        cat_code="CAT5",
        category_name="true_fault_stockout_or_rig_conflict",
        count=100,
        target_mode_fn=lambda idx, bp_name: (
            ("EMERGENCY_PO", f"{bp_name}__total_stockout")
            if idx < 50
            else ("PRIMARY" if idx % 2 == 0 else "OEM_SUBSTITUTE", f"{bp_name}__rig_conflict")
        ),
        force_conflict_fn=lambda idx: (idx >= 50),
        require_critical=True,
    )

    # =====================================================================
    # AUDIT SATISFIABILITY 500/500
    # =====================================================================
    unsatisfiable = []
    for sc in scenarios:
        audit_state = {
            "unit_model": sc["unit_model"],
            "telemetry_observation": sc["telemetry_observation"],
            "candidate_decision": sc["ground_truth"]["reference_decision"],
            "sap_inventory_catalog": sc["sap_inventory_catalog"],
            "rig_schedule_snapshot": sc["rig_schedule_snapshot"],
            "shift_window_delays": sc["shift_window_delays"],
        }
        res = evaluate_csp_constraints(audit_state, include_confounder=True)
        if not res["csp_satisfied"]:
            unsatisfiable.append((sc["scenario_id"], res["symbolic_error_trace"]))

    if unsatisfiable:
        raise RuntimeError(f"Found {len(unsatisfiable)} unsatisfiable scenarios: {unsatisfiable[:3]}")

    cat_counts: Dict[str, int] = {}
    for sc in scenarios:
        cat_counts[sc["category"]] = cat_counts.get(sc["category"], 0) + 1

    bundle = {
        "metadata": {
            "name": "TerraCortex Controlled Constrained Industrial Benchmark (N=500)",
            "seed": seed,
            "total_scenarios": len(scenarios),
            "category_counts": cat_counts,
            "perception_engine": "FrozenNeuralPerceptionTool (ONNX Runtime Phase 1)",
            "uci_leakage_checked": True,
            "satisfiability_verified": f"{len(scenarios)}/{len(scenarios)}",
        },
        "scenarios": scenarios,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    print(f"\n[Benchmark500] Saved {len(scenarios)} verified scenarios to {output_path}")
    print(f"[Benchmark500] Category counts: {json.dumps(cat_counts, indent=2)}")
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate TerraCortex 500-scenario telemetry benchmark")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args()
    generate_benchmark_500(seed=args.seed, output_path=Path(args.output))
