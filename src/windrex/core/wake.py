"""Jensen/Park wake effect modeling.

Implements the Jensen single-wake deficit model with RSS superposition
for wind farm array efficiency estimation.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from windrex.core.wind_rose import WindRoseData


def jensen_wake_deficit(
    x_downstream: float,
    rotor_diameter: float,
    thrust_ct: float,
    wake_decay: float = 0.075,
) -> float:
    """Jensen single-wake velocity deficit.

    deltaV/V = (1 - sqrt(1 - Ct)) / (1 + 2*k*x/D)^2

    Parameters
    ----------
    x_downstream : float
        Downstream distance (m).
    rotor_diameter : float
        Rotor diameter (m).
    thrust_ct : float
        Thrust coefficient.
    wake_decay : float
        Wake decay constant (typically 0.04-0.10).

    Returns
    -------
    float
        Fractional velocity deficit (0 to 1).
    """
    if x_downstream <= 0 or rotor_diameter <= 0:
        return 0.0

    a = 1.0 - np.sqrt(1.0 - thrust_ct)
    denom = (1.0 + 2.0 * wake_decay * x_downstream / rotor_diameter) ** 2
    deficit = a / denom
    return float(min(deficit, 1.0))


def compute_array_efficiency(
    n_turbines: int,
    spacing_diameters: float,
    rotor_diameter: float,
    thrust_ct: float,
    wind_rose: WindRoseData,
    wake_decay: float = 0.075,
) -> float:
    """Estimate array efficiency for a regular grid layout.

    Uses vectorized pairwise displacement matrix with RSS wake
    superposition across all wind rose sectors.

    Parameters
    ----------
    n_turbines : int
        Number of turbines.
    spacing_diameters : float
        Spacing between turbines in rotor diameters.
    rotor_diameter : float
        Rotor diameter (m).
    thrust_ct : float
        Thrust coefficient.
    wind_rose : WindRoseData
        Wind rose with sector frequencies.
    wake_decay : float
        Wake decay constant.

    Returns
    -------
    float
        Array efficiency as fraction (0 to 1).
    """
    if n_turbines <= 1:
        return 1.0

    spacing_m = spacing_diameters * rotor_diameter
    n_side = max(1, int(np.ceil(np.sqrt(n_turbines))))

    # Generate grid positions
    positions = []
    for row in range(n_side):
        for col in range(n_side):
            if len(positions) >= n_turbines:
                break
            positions.append((col * spacing_m, row * spacing_m))
        if len(positions) >= n_turbines:
            break

    pos = np.array(positions)
    n = len(pos)

    # Pairwise displacement
    dx = pos[:, None, 0] - pos[None, :, 0]
    dy = pos[:, None, 1] - pos[None, :, 1]

    not_self = ~np.eye(n, dtype=bool)

    a = 1.0 - np.sqrt(1.0 - thrust_ct)
    D = rotor_diameter

    total_efficiency = 0.0
    total_weight = 0.0

    for sector_idx in range(len(wind_rose.sectors)):
        freq = wind_rose.frequencies[sector_idx]
        if freq < 1e-6:
            continue

        wind_dir_rad = np.radians(wind_rose.sectors[sector_idx])
        wx = np.sin(wind_dir_rad)
        wy = np.cos(wind_dir_rad)

        downstream = dx * wx + dy * wy
        lateral = np.abs(-dx * wy + dy * wx)
        wake_radius = D / 2.0 + wake_decay * downstream

        mask = not_self & (downstream > 0) & (lateral < wake_radius)

        denom = np.where(mask, (1.0 + 2.0 * wake_decay * downstream / D) ** 2, 1.0)
        deficit = np.where(mask, np.minimum(a / denom, 1.0), 0.0)

        deficit_sq_sum = np.sum(deficit ** 2, axis=1)
        speed_ratio = np.maximum(0.0, 1.0 - np.sqrt(deficit_sq_sum))
        sector_power = np.mean(speed_ratio ** 3)

        total_efficiency += freq * sector_power
        total_weight += freq

    if total_weight > 0:
        return float(total_efficiency / total_weight)
    return 1.0


def compute_spacing_curve(
    rotor_diameter: float,
    thrust_ct: float,
    wind_rose: WindRoseData,
    spacings: list[float] | None = None,
    n_turbines: int = 25,
    wake_decay: float = 0.075,
    max_workers: int = 0,
) -> tuple[list[float], list[float]]:
    """Compute array efficiency vs turbine spacing.

    Parameters
    ----------
    rotor_diameter : float
        Rotor diameter (m).
    thrust_ct : float
        Thrust coefficient.
    wind_rose : WindRoseData
        Wind rose data.
    spacings : list[float] or None
        Spacings in rotor diameters. Defaults to 3-12D.
    n_turbines : int
        Number of turbines for array.
    wake_decay : float
        Wake decay constant.
    max_workers : int
        Thread pool size (0 = auto).

    Returns
    -------
    tuple[list[float], list[float]]
        (spacings_D, efficiencies).
    """
    if spacings is None:
        spacings = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]

    def _eval(sp):
        return compute_array_efficiency(
            n_turbines, sp, rotor_diameter, thrust_ct, wind_rose, wake_decay,
        )

    workers = max_workers if max_workers > 0 else (os.cpu_count() or 4)
    n_workers = min(workers, len(spacings))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        efficiencies = list(pool.map(_eval, spacings))

    return list(spacings), efficiencies
