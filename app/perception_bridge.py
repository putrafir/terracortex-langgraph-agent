"""
perception_bridge.py — Bridge to Fase 1 FrozenNeuralPerceptionTool (terracortex-ai-engine).
Mendukung 3 jalur masukan bersih:
1. Tupel O_t sudah diekstrak (precomputed_observation — mis. Benchmark 500 Fase 3).
2. Jendela mentah 100 Hz dual-stream (excavator_window 5x200 + hydraulic_window 4x200)
   -> memanggil FrozenNeuralPerceptionTool.extract_observation() berbasis ONNX Runtime.
3. Payload skalar legacy dari UI/MQTT -> adapter terkalibrasi ke struktur TelemetryObservation.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.schemas import TelemetryObservation

logger = logging.getLogger(__name__)

AGENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AI_ENGINE_DIR = AGENT_ROOT.parent.parent / "terracortex-ai-engine"

_PERCEPTION_TOOL_SINGLETON: Any = None


def _get_ai_engine_dir() -> Path:
    env_dir = os.environ.get("TERRACORTEX_AI_ENGINE_DIR", "").strip()
    return Path(env_dir) if env_dir else DEFAULT_AI_ENGINE_DIR


def get_frozen_perception_tool() -> Any:
    """Lazy-load FrozenNeuralPerceptionTool (ONNX Runtime) dari terracortex-ai-engine."""
    global _PERCEPTION_TOOL_SINGLETON
    if _PERCEPTION_TOOL_SINGLETON is not None:
        return _PERCEPTION_TOOL_SINGLETON

    engine_dir = _get_ai_engine_dir()
    if not engine_dir.exists():
        raise FileNotFoundError(
            f"terracortex-ai-engine directory not found at '{engine_dir}'. "
            "Set TERRACORTEX_AI_ENGINE_DIR environment variable."
        )

    engine_str = str(engine_dir)
    if engine_str not in sys.path:
        sys.path.insert(0, engine_str)

    from src.intelligence.perception_tool import FrozenNeuralPerceptionTool

    _PERCEPTION_TOOL_SINGLETON = FrozenNeuralPerceptionTool(
        weights_dir=str(engine_dir / "weights")
    )
    logger.info("Loaded FrozenNeuralPerceptionTool from %s", engine_dir)
    return _PERCEPTION_TOOL_SINGLETON


def _bridge_legacy_cavitation_db(telem: Dict[str, Any]) -> float:
    """Mengonversi field kavitasi legacy (Hz) ke indeks energi akustik (dB) bila dB tidak tersedia."""
    if telem.get("cavitation_energy_db") is not None:
        return float(telem["cavitation_energy_db"])
    raw_hz = float(telem.get("cavitation_freq_hz") or telem.get("cavitation_hz") or 20.0)
    if raw_hz >= 130.0:
        return 76.0
    if raw_hz >= 95.0:
        return 66.0
    if raw_hz >= 60.0:
        return 61.0
    return round(20.0 + 0.5 * raw_hz, 1)


def adapt_legacy_scalar_telemetry(
    telem: Dict[str, Any], cmsi_hint: Optional[float] = None
) -> Dict[str, Any]:
    """Mengubah payload skalar legacy (dari UI/MQTT) menjadi TelemetryObservation terstruktur."""
    if telem.get("hydraulic_pressure_bar") is not None:
        p_bar = float(telem["hydraulic_pressure_bar"])
    elif telem.get("hydraulic_pressure_mpa") is not None:
        p_bar = float(telem["hydraulic_pressure_mpa"]) * 10.0
    else:
        p_bar = 200.0

    t_oil = float(telem.get("oil_temp_c") or telem.get("manifold_temp_c") or 65.0)
    e_cav_db = _bridge_legacy_cavitation_db(telem)

    if telem.get("vibration_rms_ms2") is not None:
        a_vib = float(telem["vibration_rms_ms2"])
    elif telem.get("vibe_rms_g") is not None:
        a_vib = float(telem["vibe_rms_g"]) * 9.81
    else:
        a_vib = 12.0

    # Estimasi ekspektasi strata jika tidak tersedia dari model 100 Hz
    if telem.get("expected_strata") is not None:
        e_strata = float(telem["expected_strata"])
    elif p_bar >= 260.0:
        e_strata = 3.6
    elif p_bar >= 220.0:
        e_strata = 2.6
    elif p_bar >= 165.0:
        e_strata = 1.5
    else:
        e_strata = 1.0

    # Estimasi alpha_t bila tidak tersedia dari Autoencoder
    dtc_hint = str(telem.get("dtc_code") or "").strip()
    has_explicit_dtc = bool(dtc_hint and dtc_hint not in ("0x00", "DTC_0x00", "0"))
    if telem.get("alpha_t") is not None:
        alpha_t = float(telem["alpha_t"])
    elif has_explicit_dtc or e_cav_db >= 60.0 or t_oil >= 90.0 or a_vib >= 35.0:
        alpha_t = 2.1
    else:
        alpha_t = 0.25

    is_anomaly = alpha_t > 1.0
    m_anom = 1.0 + min(1.5, 0.3 * alpha_t) if is_anomaly else 1.0
    s_inst = ((p_bar / 220.0) ** 2) * (1.0 + 0.5 * (a_vib / 4.0)) * e_strata * m_anom
    cmsi_100 = (
        float(cmsi_hint)
        if cmsi_hint is not None
        else round(100.0 * (s_inst / (s_inst + 8.0)), 2)
    )

    pred_cls = 3 if e_strata >= 3.2 else (2 if e_strata >= 2.2 else (1 if e_strata >= 1.3 else 0))
    strata_names = {
        0: "Lunak (Soft Soil)",
        1: "Sedang (Medium Soil)",
        2: "Keras (Hard Soil/Clay)",
        3: "Batu (Rock/Boulder)",
    }
    probs = [0.05, 0.05, 0.05, 0.05]
    probs[pred_cls] = 0.85

    obs = TelemetryObservation(
        strata_probs=probs,
        predicted_strata_class=pred_cls,
        predicted_strata_name=strata_names[pred_cls],
        expected_strata=round(e_strata, 4),
        ae_recon_mse=round(alpha_t * 0.033503, 6),
        ae_threshold=0.033503,
        alpha_t=round(alpha_t, 4),
        is_anomaly=is_anomaly,
        m_anom=round(m_anom, 4),
        s_inst=round(s_inst, 2),
        cmsi_display_100=round(min(100.0, max(0.0, cmsi_100)), 2),
        hydraulic_pressure_bar=round(p_bar, 2),
        boom_pressure_bar=round(p_bar * 1.03, 2),
        arm_pressure_bar=round(p_bar * 0.97, 2),
        oil_temp_c=round(t_oil, 2),
        cavitation_energy_db=round(e_cav_db, 2),
        vibration_rms_ms2=round(a_vib, 2),
        inference_latency_ms=0.0,
    )
    return obs.model_dump()


def resolve_telemetry_observation(state: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """
    Menghasilkan tupel observasi O_t tervalidasi dari sumber masukan terbaik yang tersedia.
    Returns: (observation_dict, perception_source)
    """
    if state.get("telemetry_observation"):
        validated = TelemetryObservation(**state["telemetry_observation"]).model_dump()
        source = str(state.get("perception_source") or "precomputed_observation")
        return validated, source

    exc_win = state.get("excavator_window")
    hyd_win = state.get("hydraulic_window")
    if exc_win is not None and hyd_win is not None:
        import numpy as np

        tool = get_frozen_perception_tool()
        telem = state.get("telemetry") or {}
        e_cav_db = _bridge_legacy_cavitation_db(telem)
        oil_override = telem.get("oil_temp_c") or telem.get("manifold_temp_c")
        obs_dict = tool.extract_observation(
            excavator_window=np.asarray(exc_win, dtype=np.float32),
            hydraulic_window=np.asarray(hyd_win, dtype=np.float32),
            cavitation_energy_db=e_cav_db,
            oil_temp_c=float(oil_override) if oil_override is not None else None,
        )
        for non_neg_key in (
            "hydraulic_pressure_bar",
            "boom_pressure_bar",
            "arm_pressure_bar",
            "cavitation_energy_db",
            "vibration_rms_ms2",
        ):
            if non_neg_key in obs_dict and obs_dict[non_neg_key] is not None:
                obs_dict[non_neg_key] = max(0.0, float(obs_dict[non_neg_key]))
        return TelemetryObservation(**obs_dict).model_dump(), "frozen_onnx_dual_stream"

    telem = state.get("telemetry") or {}
    cmsi_hint = state.get("cmsi_score")
    return adapt_legacy_scalar_telemetry(telem, cmsi_hint=cmsi_hint), "legacy_scalar_adapter"
