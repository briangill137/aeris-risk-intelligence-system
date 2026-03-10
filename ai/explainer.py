"""
AI Event Explanation Engine: generates short natural-language rationales for detected hazards.
"""
from __future__ import annotations

from typing import Dict, List


def explain_event(alerts: List[Dict], plume: Dict, cascades: List[Dict], source_label: str | None = None, source_conf: float | None = None, exposure: Dict | None = None) -> str:
    if alerts:
        top = alerts[0]
        title = top.get("title", "Hazard detected")
        sev = top.get("severity", "")
        src_txt = f" Probable source: {source_label} (confidence {source_conf})" if source_label else ""
        exp_txt = ""
        if exposure:
            exp_txt = f" Estimated affected population ~{exposure.get('estimated_population',0):,}."
        return (
            f"{title} (severity {sev}).{src_txt} Wind heading {plume.get('heading_deg','--')}° transports plume toward populated areas."
            f"{exp_txt}"
        )
    if cascades:
        return f"Detected cascade: {cascades[0]['chain']} — {cascades[0]['note']}"
    if plume:
        return (
            f"Plume moving heading {plume.get('heading_deg', '--')}°, "
            f"speed {plume.get('speed_kmh', '--')} km/h; projected path spans next 24h with declining concentration."
        )
    return "No significant atmospheric hazards detected; conditions stable."


__all__ = ["explain_event"]
