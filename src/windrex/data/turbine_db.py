"""Wind turbine database loader.

Loads turbine specifications from atlite's built-in YAML database
and optionally from the Open Energy Database (OEDB) REST API.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from windrex.config import TurbineSpec

logger = logging.getLogger(__name__)


def load_turbine_database(*, include_oedb: bool = False) -> list[TurbineSpec]:
    """Load turbine specs from available databases.

    Parameters
    ----------
    include_oedb : bool
        If True, also fetch from Open Energy Database (HTTP).

    Returns
    -------
    list[TurbineSpec]
        Sorted by manufacturer then rated power.
    """
    turbines: list[TurbineSpec] = []

    try:
        turbines.extend(_load_atlite_builtin_turbines())
    except Exception as exc:
        logger.warning("Could not load atlite built-in turbines: %s", exc)

    if include_oedb:
        try:
            oedb_turbines = _load_oedb_turbines()
            existing_keys = {t.key for t in turbines}
            for t in oedb_turbines:
                if t.key not in existing_keys:
                    turbines.append(t)
        except Exception as exc:
            logger.info("OEDB turbine database not available: %s", exc)

    turbines.sort(key=lambda t: (t.manufacturer.lower(), t.rated_power_mw))
    return turbines


def _load_atlite_builtin_turbines() -> list[TurbineSpec]:
    """Load turbines from atlite's bundled YAML resource files."""
    import importlib.resources

    import yaml

    turbines: list[TurbineSpec] = []

    try:
        resource_dir = importlib.resources.files("atlite") / "resources" / "windturbine"
        yaml_files = [p for p in resource_dir.iterdir() if str(p).endswith(".yaml")]
    except (AttributeError, TypeError, FileNotFoundError):
        import atlite
        resource_dir = Path(atlite.__file__).parent / "resources" / "windturbine"
        yaml_files = list(resource_dir.glob("*.yaml"))

    for yf in yaml_files:
        try:
            text = yf.read_text(encoding="utf-8") if hasattr(yf, "read_text") else Path(str(yf)).read_text(encoding="utf-8")
            data = yaml.safe_load(text)
            if not data:
                continue

            key = Path(str(yf)).stem
            wind_speeds = data.get("V", [])
            power_values = data.get("POW", [])
            rated_mw = max(power_values) if power_values else 0

            rotor_d = data.get("rotor_diameter", 0)
            if not rotor_d:
                rotor_d = _parse_rotor_diameter(data.get("name", key))

            turbines.append(TurbineSpec(
                key=key,
                name=data.get("name", key),
                manufacturer=data.get("manufacturer", _guess_manufacturer(key)),
                rated_power_mw=rated_mw,
                rotor_diameter_m=rotor_d,
                hub_height_m=float(data.get("HUB_HEIGHT", data.get("hub_height", 80))),
                source="atlite",
                wind_speeds=wind_speeds,
                power_curve=power_values,
            ))
        except Exception as exc:
            logger.debug("Skipping turbine file %s: %s", yf, exc)

    return turbines


def _load_oedb_turbines() -> list[TurbineSpec]:
    """Load turbine data from the Open Energy Database (OEDB) REST API."""
    import json

    import requests

    url = (
        "https://openenergyplatform.org/api/v0/schema/supply/"
        "tables/wind_turbine_library/rows/"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    rows = resp.json()

    turbines: list[TurbineSpec] = []
    for row in rows:
        try:
            has_curve = row.get("has_power_curve", False)
            nominal_w = row.get("nominal_power", 0) or 0
            rated_mw = nominal_w / 1e6

            if rated_mw <= 0 or not has_curve:
                continue

            rotor_d = float(row.get("rotor_diameter", 0) or 0)
            hub_str = str(row.get("hub_height", "80") or "80")
            hub_h = float(hub_str.split(";")[0].strip())

            ws_str = row.get("power_curve_wind_speeds", "[]")
            pw_str = row.get("power_curve_values", "[]")
            wind_speeds = json.loads(ws_str) if isinstance(ws_str, str) else (ws_str or [])
            power_kw = json.loads(pw_str) if isinstance(pw_str, str) else (pw_str or [])
            power_mw = [p / 1000.0 for p in power_kw] if power_kw else []

            turb_type = row.get("turbine_type", "")
            manufacturer = row.get("manufacturer", "")

            turbines.append(TurbineSpec(
                key=f"oedb:{turb_type}",
                name=row.get("name", turb_type) or turb_type,
                manufacturer=manufacturer,
                rated_power_mw=rated_mw,
                rotor_diameter_m=rotor_d,
                hub_height_m=hub_h,
                source="oedb",
                wind_speeds=wind_speeds,
                power_curve=power_mw,
            ))
        except Exception:
            continue

    return turbines


def _parse_rotor_diameter(name: str) -> float:
    """Try to extract rotor diameter from turbine name."""
    patterns = [
        r"[VE]-?(\d{2,3})",
        r"SWT[_\s-]?(\d{2,3})",
        r"S(\d{2,3})",
    ]
    for pat in patterns:
        m = re.search(pat, name, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return 0.0


def _guess_manufacturer(key: str) -> str:
    """Guess manufacturer from turbine key name."""
    key_lower = key.lower()
    if "vestas" in key_lower or key_lower.startswith("v"):
        return "Vestas"
    if "enercon" in key_lower or key_lower.startswith("e"):
        return "Enercon"
    if "nrel" in key_lower:
        return "NREL"
    if "siemens" in key_lower or "swt" in key_lower:
        return "Siemens"
    if "suzlon" in key_lower:
        return "Suzlon"
    if "bonus" in key_lower:
        return "Bonus"
    return "Unknown"
