# WindreX — Wind Resource eXchange

[![Tests](https://github.com/msotocalvo/windrex/actions/workflows/tests.yml/badge.svg)](https://github.com/msotocalvo/windrex/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/1175040723.svg)](https://doi.org/10.5281/zenodo.18898424)
[![Downloads](https://img.shields.io/pypi/dm/windrex)](https://pypi.org/project/windrex/)

A Python library for wind resource assessment, wake modeling, turbine database
management, MCDA-based site suitability analysis, and capacity factor computation.

## Features

- **Weibull Analysis**: MLE fitting, PDF, mean power density
- **Wind Rose**: Directional frequency and speed distributions
- **Wind Shear**: Power-law extrapolation to hub height
- **Wake Modeling**: Jensen/Park single-wake deficit, array efficiency with RSS superposition
- **Capacity Factor**: Hourly CF from Open-Meteo, NASA POWER, or ERA5 data
- **Turbine Database**: atlite YAML + OEDB REST API
- **MCDA**: Multi-criteria site suitability (entropy, PCA, manual weights)
- **Economics**: LCOE, NPV, IRR, sensitivity analysis
- **Regional Analysis**: Grid-based resource assessment inside a polygon if given, with development zones and their capacity: suitable land (ESA WorldCover) x MW/km²

## Installation

```bash
pip install windrex
```

With optional dependencies:
```bash
pip install windrex[regional]  # Results table and development zones
pip install windrex[era5]      # Turbine database, ERA5 from Copernicus (atlite)
```

## Quick Start

```python
from windrex import fit_weibull, weibull_pdf, compute_wind_rose
import numpy as np

# Fit Weibull to measured speeds
speeds = np.random.weibull(2.0, 10000) * 7.0
k, A = fit_weibull(speeds)
print(f"Weibull k={k:.2f}, A={A:.2f}")

# Compute wind rose
directions = np.random.uniform(0, 360, len(speeds))
rose = compute_wind_rose(speeds, directions)
```

Hourly profile of a turbine:

```python
from windrex import compute_wind_hourly_cf

cf = compute_wind_hourly_cf(18.0, -76.8, 2022, "era5", hub_height=100)
```

## Weather sources

| `data_source` | Data | Account |
|---|---|---|
| `open_meteo` | Open-Meteo's best match: ERA5 up to 2016, ECMWF IFS (9 km) from 2017 | no |
| `era5` | ERA5 (0.25°), served by Open-Meteo | no |
| `nasa_power` | NASA POWER (MERRA-2) | no |
| `era5_atlite` | ERA5 from the Copernicus Climate Data Store, through atlite | yes |

Use `era5` for several years that cross 2016 and 2017: with `open_meteo` the
weather model changes between them. `era5_atlite` makes one request for the box
that holds all the places (`windrex.data.era5.download_era5`) and keeps the file
in `~/.cache/windrex/era5` (`WINDREX_ERA5_DIR` changes it). Open-Meteo's free API is
for non-commercial use, with limits per minute, hour and day.

## License

MIT
