"""
schemas.py — Single Source of Truth Pydantic Schemas for TerraCortex Neuro-Symbolic CSP.
100% isomorfik dengan Persamaan (3.1)-(3.5) pada Proposal TA (Bab 3):
- TelemetryObservation (O_t)
- DiagnosisOutput (LLM Agent 1: diagnose_dtc_node)
- DispatchPlanOutput (LLM Agent 2: synthesize_dispatch_node)
- DirectLLMOutput (Baseline 1: direct_llm_node)
- CandidateDecision (v^(i))
- CSPVerificationResult
"""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

SeverityLevel = Literal["NOMINAL", "OPERATOR_DERATE", "WARNING", "CRITICAL"]
ProcurementMode = Literal["NONE", "PRIMARY", "OEM_SUBSTITUTE", "EMERGENCY_PO"]
AssignedRig = Literal["RIG_ALPHA", "RIG_BETA", "RIG_DELTA", "HELD_AT_WORKSHOP", "NONE"]
ShiftWindow = Literal["IMMEDIATE", "SHIFT_1200", "SHIFT_1800", "SHIFT_0600", "NONE"]
AblationMode = Literal["direct_llm", "linear_no_verifier", "no_confounder", "proposed"]

DEFAULT_SHIFT_WAIT_HOURS: Dict[str, float] = {
    "IMMEDIATE": 0.0,
    "SHIFT_1200": 4.0,
    "SHIFT_1800": 8.0,
    "SHIFT_0600": 14.0,
    "NONE": 0.0,
}

SHIFT_WINDOW_LABELS: Dict[str, str] = {
    "IMMEDIATE": "Immediate Work Stop Required (0h Delay)",
    "SHIFT_1200": "12:00 Lunch Break Window (+4h Delay)",
    "SHIFT_1800": "18:00 Shift Handover Window (+8h Delay)",
    "SHIFT_0600": "Tomorrow 06:00 Shift Window (+14h Delay)",
    "NONE": "Continuous Operation (No Workshop Interruption)",
}

VALID_DTC_CODES: List[str] = [
    "DTC_0x00",
    "SPN 520204 / FMI 14",  # Hydraulic Spool Valve Cavitation Collapse
    "SPN 520210 / FMI 08",  # Main Relief Valve High-Frequency Flutter
    "SPN 520150 / FMI 00",  # Main Hydraulic Delivery Pump Excursion
    "SPN 520144 / FMI 07",  # Boom Cylinder Internal Bypass Leakage
    "SPN 520301 / FMI 16",  # Hydraulic Oil Cooler Core Thermal Excursion
    "SPN 520198 / FMI 02",  # Slew Pinion Gearbox Harmonic Shock
    "SPN 520190 / FMI 01",  # Slew Bearing Drive Race Excessive Clearance
    "SPN 520188 / FMI 18",  # Return Line Filter Differential Pressure
]


class TelemetryObservation(BaseModel):
    """Tupel observasi telemetri terstruktur O_t (Persamaan 3.1 Proposal TA)."""

    strata_probs: List[float] = Field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    predicted_strata_class: int = Field(default=0, ge=0, le=3)
    predicted_strata_name: str = Field(default="Lunak (Soft Soil)")
    expected_strata: float = Field(default=1.0, ge=1.0, le=4.0)
    ae_recon_mse: float = Field(default=0.005, ge=0.0)
    ae_threshold: float = Field(default=0.033503, gt=0.0)
    alpha_t: float = Field(default=0.25, ge=0.0)
    is_anomaly: bool = Field(default=False)
    m_anom: float = Field(default=1.0, ge=1.0)
    s_inst: float = Field(default=1.0, ge=0.0)
    cmsi_display_100: float = Field(default=11.0, ge=0.0, le=100.0)
    hydraulic_pressure_bar: float = Field(default=180.0, ge=0.0)
    boom_pressure_bar: float = Field(default=185.0, ge=0.0)
    arm_pressure_bar: float = Field(default=175.0, ge=0.0)
    oil_temp_c: float = Field(default=62.0)
    cavitation_energy_db: float = Field(default=25.0, ge=0.0)
    vibration_rms_ms2: float = Field(default=3.0, ge=0.0)
    inference_latency_ms: float = Field(default=0.0, ge=0.0)


class DiagnosisOutput(BaseModel):
    """Structured Output untuk LLM Agent 1 (diagnose_dtc_node)."""

    severity: SeverityLevel = Field(
        description="One of NOMINAL, OPERATOR_DERATE, WARNING, CRITICAL"
    )
    dtc_code: str = Field(
        description="Exact SAE J1939 code from catalog (e.g. 'SPN 520204 / FMI 14') or 'DTC_0x00' if healthy"
    )
    component: str = Field(
        description="Affected subsystem or 'Ground Penetration High Load (Healthy)' / 'All Systems Nominal'"
    )
    estimated_rul_hours: float = Field(
        ge=0.0,
        description="Estimated Remaining Useful Life in operating hours (must obey physical severity bounds)",
    )
    diagnosis_summary: str = Field(
        description="Concise technical root-cause justification grounded in physical telemetry"
    )
    confidence: int = Field(default=92, ge=50, le=100)


class DispatchPlanOutput(BaseModel):
    """Structured Output untuk LLM Agent 2 (synthesize_dispatch_node)."""

    procurement_mode: ProcurementMode = Field(
        description="One of NONE, PRIMARY, OEM_SUBSTITUTE, EMERGENCY_PO"
    )
    allocated_sku: str = Field(
        description="Exact SAP SKU code allocated from catalog, or 'NULL' if NONE or EMERGENCY_PO"
    )
    assigned_rig: AssignedRig = Field(
        description="One of RIG_ALPHA, RIG_BETA, RIG_DELTA, HELD_AT_WORKSHOP, NONE"
    )
    shift_window: ShiftWindow = Field(
        description="One of IMMEDIATE, SHIFT_1200, SHIFT_1800, SHIFT_0600, NONE"
    )
    shift_wait_hours: float = Field(
        ge=0.0,
        description="Delay in hours corresponding to shift_window (0 for IMMEDIATE/NONE, 4 for SHIFT_1200, 8 for SHIFT_1800, 14 for SHIFT_0600)",
    )
    operator_alert: str = Field(
        description="Actionable in-cab operator directive aligned with the decision"
    )
    technical_justification: str = Field(
        description="Concise explanation of SKU fitment, stock resolution, rig specialty, and shift safety margin"
    )


class DirectLLMOutput(BaseModel):
    """Structured Output untuk Baseline 1 (direct_llm_node — single-turn)."""

    severity: SeverityLevel
    dtc_code: str
    component: str
    estimated_rul_hours: float = Field(ge=0.0)
    diagnosis_summary: str
    confidence: int = Field(default=90, ge=50, le=100)
    procurement_mode: ProcurementMode
    allocated_sku: str
    assigned_rig: AssignedRig
    shift_window: ShiftWindow
    shift_wait_hours: float = Field(ge=0.0)
    operator_alert: str
    technical_justification: str


class CandidateDecision(BaseModel):
    """Vektor variabel keputusan CSP v^(i) = (d, c_dtc, h_rul, m_mode, p_alloc, r_rig, w_shift)."""

    severity: SeverityLevel
    dtc_code: str
    component: str = "Hydraulic Subsystem"
    estimated_rul_hours: float = Field(ge=0.0)
    procurement_mode: ProcurementMode
    allocated_sku: str = "NULL"
    assigned_rig: AssignedRig
    shift_window: ShiftWindow
    shift_wait_hours: float = Field(ge=0.0)
    diagnosis_summary: str = ""
    operator_alert: str = ""
    technical_justification: str = ""
    confidence: int = Field(default=92, ge=50, le=100)


class CSPVerificationResult(BaseModel):
    """Hasil audit formal simpul symbolic_constraint_verifier_node."""

    csp_satisfied: bool
    violated_constraints: Dict[str, bool]
    symbolic_error_trace: List[str]
    iteration: int
