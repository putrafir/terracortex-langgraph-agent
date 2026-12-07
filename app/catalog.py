"""
catalog.py — Dual-Mode SAP MM Parts Catalog, Excavator Fitment Metadata & Mobile Workshop Rigs.
- Mode 1 (Benchmark / Unit Test): jika snapshot sudah disuntikkan di state, gunakan langsung
  secara deterministik tanpa panggilan jaringan.
- Mode 2 (Live FastAPI): baca segar per-request dari Supabase PostgreSQL melalui kredensial
  env-only (SUPABASE_URL & SUPABASE_ANON_KEY) dengan verifikasi TLS standar (tanpa cache basi
  dan tanpa kunci hardcoded), jatuh rapi ke katalog terstruktur lokal bila env belum diatur.
"""

import copy
import json
import logging
import os
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Metadata armada dasar (bukan logika diagnosis — hanya profil unit)
FLEET_UNIT_METADATA: Dict[str, Dict[str, Any]] = {
    "EX-01": {"model": "XCMG XE4000", "full_model": "XCMG XE4000 Mining Shovel", "site": "Pit 1 North Bench (+15m RL)", "rock": "Soft Overburden", "rock_mpa": 45},
    "EX-04": {"model": "XCMG XE4000", "full_model": "XCMG XE4000 Mining Shovel", "site": "Pit 4 Bench 12B Floor (-140m RL)", "rock": "Hard Basalt Strata", "rock_mpa": 184},
    "EX-08": {"model": "XCMG XE1250", "full_model": "XCMG XE1250 Mining Excavator", "site": "Pit 4 Upper Waste Dump (-60m RL)", "rock": "Weathered Sandstone", "rock_mpa": 92},
    "EX-12": {"model": "XCMG XE7000", "full_model": "XCMG XE7000 Mining Excavator", "site": "Pit 2 West Bench (-110m RL)", "rock": "Banded Iron Formation", "rock_mpa": 145},
    "EX-17": {"model": "XCMG XE4000", "full_model": "XCMG XE4000 Mining Shovel", "site": "Pit 2 Deep Sump (-168m RL)", "rock": "Quartz Basalt", "rock_mpa": 178},
    "EX-19": {"model": "XCMG XE950G", "full_model": "XCMG XE950G Heavy Excavator", "site": "Pit 3 Overburden Terrace (-210m RL)", "rock": "Soft Overburden & Iron Ore", "rock_mpa": 128},
    "EX-27": {"model": "XCMG XE2000", "full_model": "XCMG XE2000 Mining Excavator", "site": "Pit 1 North Cut (+80m RL)", "rock": "Quartzite Vein", "rock_mpa": 138},
    "EX-31": {"model": "XCMG XE700D", "full_model": "XCMG XE700D Heavy Excavator", "site": "Pit 1 South Cut (+80m RL)", "rock": "Clay & Silt Bed", "rock_mpa": 36},
    "EX-33": {"model": "XCMG XE7000", "full_model": "XCMG XE7000 Mining Excavator", "site": "Pit 3 East Highwall (-210m RL)", "rock": "Quartz Vein & Granite", "rock_mpa": 195},
}

# Katalog SAP MM terstruktur (22 SKU mencakup primary, OEM substitute, & multi-model decoys)
DEFAULT_SAP_CATALOG: List[Dict[str, Any]] = [
    # --- SPN 520204 / FMI 14: Hydraulic Spool Valve Cavitation ---
    {
        "sap_code": "SAP-PARK-902-KIT",
        "name": "Parker Spool Valve Seal Kit #PS-902",
        "dtc_code": "SPN 520204 / FMI 14",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE4000"],
        "location": "Warehouse Bay 03 (Bin B-04)",
        "on_hand": 4,
        "min_required": 2,
        "unit_cost": "$1,850",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-REX-902-EQUIV",
        "vendor_lead_time": "24h Domestic",
    },
    {
        "sap_code": "SAP-REX-902-EQUIV",
        "name": "Rexroth Spool Seal Equivalent #RS-902",
        "dtc_code": "SPN 520204 / FMI 14",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["XCMG XE4000", "XCMG XE7000"],
        "location": "Warehouse Bay 03 (Bin B-06)",
        "on_hand": 2,
        "min_required": 1,
        "unit_cost": "$1,920",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-PARK-902-KIT",
        "vendor_lead_time": "24h Domestic",
    },
    {
        "sap_code": "SAP-PARK-902-XE7000",
        "name": "Parker Spool Seal Kit Heavy #PS-902-7K",
        "dtc_code": "SPN 520204 / FMI 14",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE7000"],
        "location": "Warehouse Bay 03 (Bin B-09)",
        "on_hand": 3,
        "min_required": 1,
        "unit_cost": "$2,400",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-REX-902-EQUIV",
        "vendor_lead_time": "24h Domestic",
    },
    # --- SPN 520210 / FMI 08: Main Relief Valve Flutter ---
    {
        "sap_code": "SAP-VLV-RELIEF-400",
        "name": "Main Relief Valve Cartridge 350-Bar",
        "dtc_code": "SPN 520210 / FMI 08",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE4000", "XCMG XE2000"],
        "location": "Warehouse Bay 01 (Bin A-12)",
        "on_hand": 2,
        "min_required": 1,
        "unit_cost": "$4,120",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-VLV-RELIEF-HP",
        "vendor_lead_time": "48h Express",
    },
    {
        "sap_code": "SAP-VLV-RELIEF-HP",
        "name": "High-Pressure Relief Valve 380-Bar Cartridge",
        "dtc_code": "SPN 520210 / FMI 08",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["UNIVERSAL"],
        "location": "Warehouse Bay 01 (Bin A-14)",
        "on_hand": 2,
        "min_required": 1,
        "unit_cost": "$4,450",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-VLV-RELIEF-400",
        "vendor_lead_time": "48h Express",
    },
    {
        "sap_code": "SAP-VLV-RELIEF-1250",
        "name": "Relief Valve Cartridge Medium #RV-1250",
        "dtc_code": "SPN 520210 / FMI 08",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE1250"],
        "location": "Warehouse Bay 01 (Bin A-19)",
        "on_hand": 4,
        "min_required": 1,
        "unit_cost": "$3,100",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-VLV-RELIEF-HP",
        "vendor_lead_time": "24h Domestic",
    },
    # --- SPN 520150 / FMI 00: Main Hydraulic Delivery Pump ---
    {
        "sap_code": "SAP-PUMP-ROT-700",
        "name": "Kawasaki K3V180 Cylinder Block & Piston Set",
        "dtc_code": "SPN 520150 / FMI 00",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE700D"],
        "location": "Warehouse Bay 04 (Heavy Rack 02)",
        "on_hand": 0,
        "min_required": 1,
        "unit_cost": "$12,800",
        "status": "Stock Shortage - Expedited PO Required",
        "substitute_sap_code": "",
        "vendor_lead_time": "4-6 Hours Air Freight",
    },
    {
        "sap_code": "SAP-PUMP-ROT-4000",
        "name": "Main Axial Piston Pump Rotating Group #K5V",
        "dtc_code": "SPN 520150 / FMI 00",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE4000"],
        "location": "Warehouse Bay 04 (Heavy Rack 05)",
        "on_hand": 2,
        "min_required": 1,
        "unit_cost": "$18,500",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-PUMP-REX-4000",
        "vendor_lead_time": "24h Air Freight",
    },
    {
        "sap_code": "SAP-PUMP-REX-4000",
        "name": "Rexroth A11VO Rotating Group OEM Substitute",
        "dtc_code": "SPN 520150 / FMI 00",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["XCMG XE4000"],
        "location": "Warehouse Bay 04 (Heavy Rack 06)",
        "on_hand": 1,
        "min_required": 1,
        "unit_cost": "$19,100",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-PUMP-ROT-4000",
        "vendor_lead_time": "24h Air Freight",
    },
    # --- SPN 520144 / FMI 07: Boom Cylinder Internal Bypass ---
    {
        "sap_code": "SAP-PARK-W200-HP",
        "name": "Parker Boom Wiper & Piston Pack #W-200",
        "dtc_code": "SPN 520144 / FMI 07",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE2000", "XCMG XE4000"],
        "location": "Warehouse Bay 01 (Bin C-14)",
        "on_hand": 0,
        "min_required": 2,
        "unit_cost": "$1,120",
        "status": "Stock Shortage - Use Substitute",
        "substitute_sap_code": "SAP-CAT-W200-EQUIV",
        "vendor_lead_time": "PO In Transit (ETA 8h)",
    },
    {
        "sap_code": "SAP-CAT-W200-EQUIV",
        "name": "Hallite 755 Heavy Boom Cylinder Packing Set",
        "dtc_code": "SPN 520144 / FMI 07",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["XCMG XE2000", "XCMG XE4000"],
        "location": "Warehouse Bay 01 (Bin C-16)",
        "on_hand": 3,
        "min_required": 1,
        "unit_cost": "$1,280",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-PARK-W200-HP",
        "vendor_lead_time": "Immediate (On Shelf)",
    },
    {
        "sap_code": "SAP-CYL-7000-PACK",
        "name": "Boom Cylinder Heavy Seal Kit #XE7K",
        "dtc_code": "SPN 520144 / FMI 07",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["XCMG XE7000"],
        "location": "Warehouse Bay 01 (Bin C-22)",
        "on_hand": 4,
        "min_required": 1,
        "unit_cost": "$2,150",
        "status": "In Stock - Ready",
        "substitute_sap_code": "",
        "vendor_lead_time": "24h Regional",
    },
    # --- SPN 520301 / FMI 16: Hydraulic Oil Cooler Thermal Excursion ---
    {
        "sap_code": "SAP-RAD-CORE-1250",
        "name": "Hydraulic Oil Cooler Core Radiator #RAD-1250",
        "dtc_code": "SPN 520301 / FMI 16",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE1250", "XCMG XE4000"],
        "location": "Warehouse Yard Staging (Pallet 04)",
        "on_hand": 2,
        "min_required": 1,
        "unit_cost": "$6,200",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-RAD-CORE-EQUIV",
        "vendor_lead_time": "48h Regional",
    },
    {
        "sap_code": "SAP-RAD-CORE-EQUIV",
        "name": "Modine Heavy Oil Cooler Core Equivalent #MOD-1250",
        "dtc_code": "SPN 520301 / FMI 16",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["UNIVERSAL"],
        "location": "Warehouse Yard Staging (Pallet 07)",
        "on_hand": 2,
        "min_required": 1,
        "unit_cost": "$6,450",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-RAD-CORE-1250",
        "vendor_lead_time": "48h Regional",
    },
    # --- SPN 520198 / FMI 02: Slew Pinion Gearbox Shock ---
    {
        "sap_code": "SAP-SLEW-PINION-700",
        "name": "Slew Pinion Drive Shaft 14-Tooth Heat-Treated",
        "dtc_code": "SPN 520198 / FMI 02",
        "tier": "PRIMARY",
        "compatible_models": ["XCMG XE7000", "XCMG XE4000"],
        "location": "Warehouse Bay 04 (Heavy Rack 08)",
        "on_hand": 2,
        "min_required": 1,
        "unit_cost": "$8,950",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-SLEW-PINION-EQUIV",
        "vendor_lead_time": "72h Heavy Courier",
    },
    {
        "sap_code": "SAP-SLEW-PINION-EQUIV",
        "name": "Bosch-Rexroth Slew Pinion Assembly #BR-14T",
        "dtc_code": "SPN 520198 / FMI 02",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["XCMG XE7000", "XCMG XE4000"],
        "location": "Warehouse Bay 04 (Heavy Rack 10)",
        "on_hand": 1,
        "min_required": 1,
        "unit_cost": "$9,300",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-SLEW-PINION-700",
        "vendor_lead_time": "72h Heavy Courier",
    },
    # --- SPN 520190 / FMI 01: Slew Bearing Drive Race ---
    {
        "sap_code": "SAP-LUBE-PURGE-08",
        "name": "Slew Bearing Grease Purge Pack #EP-2",
        "dtc_code": "SPN 520190 / FMI 01",
        "tier": "PRIMARY",
        "compatible_models": ["UNIVERSAL"],
        "location": "Warehouse Bay 02 (Bin A-09)",
        "on_hand": 12,
        "min_required": 4,
        "unit_cost": "$320",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-LUBE-MOBIL-EP2",
        "vendor_lead_time": "Immediate (Bulk Store)",
    },
    {
        "sap_code": "SAP-LUBE-MOBIL-EP2",
        "name": "Mobilith SHC 460 Mining Synthetic Grease",
        "dtc_code": "SPN 520190 / FMI 01",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["UNIVERSAL"],
        "location": "Warehouse Yard Staging (Lube Drum 01)",
        "on_hand": 8,
        "min_required": 4,
        "unit_cost": "$390",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-LUBE-PURGE-08",
        "vendor_lead_time": "Immediate (Bulk Store)",
    },
    # --- SPN 520188 / FMI 18: Return Line Filter Differential Pressure ---
    {
        "sap_code": "SAP-FLT-HYD-440",
        "name": "High-Pressure Return Filter Element #FLT-440",
        "dtc_code": "SPN 520188 / FMI 18",
        "tier": "PRIMARY",
        "compatible_models": ["UNIVERSAL"],
        "location": "Warehouse Bay 02 (Bin B-18)",
        "on_hand": 18,
        "min_required": 6,
        "unit_cost": "$320",
        "status": "In Stock - Ready",
        "substitute_sap_code": "SAP-DON-HYD-440",
        "vendor_lead_time": "Immediate (Consumable)",
    },
    {
        "sap_code": "SAP-DON-HYD-440",
        "name": "Donaldson Duramax Hydraulic Filter #P165705",
        "dtc_code": "SPN 520188 / FMI 18",
        "tier": "OEM_SUBSTITUTE",
        "compatible_models": ["UNIVERSAL"],
        "location": "Warehouse Bay 02 (Bin B-20)",
        "on_hand": 10,
        "min_required": 4,
        "unit_cost": "$345",
        "status": "In Stock - Substitute Ready",
        "substitute_sap_code": "SAP-FLT-HYD-440",
        "vendor_lead_time": "Immediate (Consumable)",
    },
]

# Jadwal default 3 Mobile Workshop Rigs dengan spesialisasi tumpang-tindih realistis
DEFAULT_RIG_SCHEDULE: Dict[str, Dict[str, Any]] = {
    "RIG_ALPHA": {
        "display_name": "Mobile Rig Alpha (Heavy Hydraulics)",
        "specialties": ["HEAVY_HYDRAULICS"],
        "available_shifts": ["IMMEDIATE", "SHIFT_1200", "SHIFT_1800", "SHIFT_0600"],
        "assigned_pit": "Workshop Staging Bay 1",
    },
    "RIG_BETA": {
        "display_name": "Mobile Rig Beta (Cooling & Hydraulics)",
        "specialties": ["COOLING", "HEAVY_HYDRAULICS"],
        "available_shifts": ["IMMEDIATE", "SHIFT_1200", "SHIFT_1800", "SHIFT_0600"],
        "assigned_pit": "Workshop Staging Bay 2",
    },
    "RIG_DELTA": {
        "display_name": "Mobile Rig Delta (Slew & Mechanical)",
        "specialties": ["SLEW_MECHANICAL", "HEAVY_HYDRAULICS"],
        "available_shifts": ["IMMEDIATE", "SHIFT_1200", "SHIFT_1800", "SHIFT_0600"],
        "assigned_pit": "Workshop Staging Bay 3",
    },
}


def resolve_unit_model(unit_id: str, explicit_model: Optional[str] = None) -> str:
    """Menormalkan nama model ekskavator (mis. 'XCMG XE4000 Mining Shovel' -> 'XCMG XE4000')."""
    if explicit_model:
        tokens = str(explicit_model).strip().split()
        if len(tokens) >= 2 and tokens[0].upper() == "XCMG":
            return f"XCMG {tokens[1].upper()}"
        return str(explicit_model).strip()
    meta = FLEET_UNIT_METADATA.get(unit_id.upper(), FLEET_UNIT_METADATA["EX-04"])
    return meta["model"]


def _fetch_supabase_table(table: str, timeout: float = 2.5) -> Optional[List[Dict[str, Any]]]:
    """Membaca tabel Supabase segar per-request dengan kredensial env-only & TLS terverifikasi."""
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = os.environ.get("SUPABASE_ANON_KEY", "").strip()
    if not url or not key:
        return None
    endpoint = f"{url}/rest/v1/{table}?select=*"
    req = urllib.request.Request(
        endpoint,
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        logger.warning("Supabase live fetch failed for table '%s': %s", table, exc)
        return None


def load_sap_catalog(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Dual-mode SAP MM loader:
    1. Jika sap_inventory_catalog sudah disuntikkan ke state -> kembalikan salinan (0 network).
    2. Live mode -> gabungkan data segar dari Supabase sap_inventory ke atas DEFAULT_SAP_CATALOG.
    """
    injected = state.get("sap_inventory_catalog")
    if isinstance(injected, list) and len(injected) > 0:
        return [dict(item) for item in injected]

    catalog_map = {item["sap_code"]: copy.deepcopy(item) for item in DEFAULT_SAP_CATALOG}
    live_rows = _fetch_supabase_table("sap_inventory")
    if live_rows:
        for row in live_rows:
            code = row.get("sap_code")
            if not code:
                continue
            if code in catalog_map:
                if row.get("on_hand") is not None:
                    catalog_map[code]["on_hand"] = int(row["on_hand"])
                if row.get("status"):
                    catalog_map[code]["status"] = row["status"]
                if row.get("location"):
                    catalog_map[code]["location"] = row["location"]
                if row.get("substitute_sap_code"):
                    catalog_map[code]["substitute_sap_code"] = row["substitute_sap_code"]
            else:
                catalog_map[code] = {
                    "sap_code": code,
                    "name": row.get("name", code),
                    "dtc_code": row.get("dtc_code", ""),
                    "tier": row.get("tier", "PRIMARY"),
                    "compatible_models": row.get("compatible_models") or ["UNIVERSAL"],
                    "location": row.get("location", "Warehouse Bay 01"),
                    "on_hand": int(row.get("on_hand", 0)),
                    "min_required": int(row.get("min_required", 1)),
                    "unit_cost": row.get("unit_cost", "$1,000"),
                    "status": row.get("status", "In Stock - Ready"),
                    "substitute_sap_code": row.get("substitute_sap_code", ""),
                    "vendor_lead_time": row.get("vendor_lead_time", "24h Domestic"),
                }
    return list(catalog_map.values())


def load_rig_schedule(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Dual-mode Mobile Workshop Rig schedule loader:
    1. Jika rig_schedule_snapshot sudah disuntikkan ke state -> kembalikan salinan (0 network).
    2. Live mode -> baca segar dari tabel mobile_workshop_rigs di Supabase bila tersedia,
       atau fallback ke DEFAULT_RIG_SCHEDULE.
    """
    injected = state.get("rig_schedule_snapshot")
    if isinstance(injected, dict) and len(injected) > 0:
        return copy.deepcopy(injected)

    schedule = copy.deepcopy(DEFAULT_RIG_SCHEDULE)
    live_rows = _fetch_supabase_table("mobile_workshop_rigs")
    if live_rows:
        for row in live_rows:
            rid = row.get("rig_id")
            if rid in schedule:
                if isinstance(row.get("specialties"), list):
                    schedule[rid]["specialties"] = row["specialties"]
                if isinstance(row.get("available_shifts"), list):
                    schedule[rid]["available_shifts"] = row["available_shifts"]
                if row.get("assigned_pit"):
                    schedule[rid]["assigned_pit"] = row["assigned_pit"]
    return schedule
