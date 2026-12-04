"""Constants shared across the package."""

from __future__ import annotations

#: SDHDF definition version written by this package.
LATEST_VERSION = "4.0"

#: Canonical dimension names, in SDHDF order, for data-like arrays.
DATA_DIMS = ("time", "polarisation", "frequency", "bin")

#: Observation parameters that wrap at a full turn. The SDHDF definition gives
#: them in degrees, which is assumed when a file records no unit.
WRAPPING_ANGLES = (
    "AZIMUTH_ANGLE",
    "PARALLACTIC_ANGLE",
    "HOUR_ANGLE",
    "GALACTIC_LONGITUDE",
    "RA_DEG",
    "WIND_DIRECTION",
)
