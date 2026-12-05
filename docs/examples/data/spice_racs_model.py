"""Polarisation model of PKS 0043-424 for calibrators.toml, from SPICE-RACS DR2.

    python spice_racs_model.py

SPICE-RACS components within two beam widths of the source are read from
VizieR, rotated to local north and summed over the Parkes beam. The beam width
is measured from the PKS 0407-658 cross scan in this directory. Prints the
source's entry for calibrators.toml.
"""

from __future__ import annotations

import contextlib
import io
import urllib.parse
import urllib.request
from dataclasses import replace
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from sdhdf import SDHDF, calibration
from sdhdf.skymodel import (
    Source,
    integrate_beam_polarisation,
    rotate_to_local_north,
)


def spice_racs_components(position: SkyCoord, radius: u.Quantity) -> pd.DataFrame:
    """SPICE-RACS DR2 components within ``radius`` of ``position``, from VizieR."""
    query = urllib.parse.urlencode(
        {
            "-source": "J/other/PASA/43.89/srdr2",
            "-c": f"{position.ra.deg:.6f} {position.dec.deg:+.6f}",
            "-c.rm": f"{radius.to_value(u.arcmin):.3f}",
            "-out.all": "1",
            "-out.max": "unlimited",
        }
    )
    url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{query}"
    with urllib.request.urlopen(url, timeout=120) as response:
        text = response.read().decode()
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    # After the header come a units line and a dashes line
    rows = pd.read_csv(
        io.StringIO("\n".join(lines[:1] + lines[3:])), sep="\t", dtype=str
    )
    rows.columns = rows.columns.str.strip()
    for column in rows.columns:
        rows[column] = rows[column].str.strip()
        with contextlib.suppress(ValueError):
            rows[column] = pd.to_numeric(rows[column])
    distance = position.separation(
        SkyCoord(rows["RAJ2000"], rows["DEJ2000"], unit="deg")
    )
    return rows.assign(_r=distance.arcmin)


def beam_fwhm(frequency: u.Quantity, band: tuple[u.Quantity, u.Quantity]) -> u.Quantity:
    """Beam FWHM at ``frequency``, from the PKS 0407-658 cross scan within ``band``."""
    position = SkyCoord.from_name("PKS 0407-658")
    here = Path(__file__).parent
    width_times_frequency = []
    for name in ("uwl_240103_084042.hdf", "uwl_240103_084334.hdf"):
        for subband in SDHDF.from_file(here / name, progress=False).subbands:
            fit = calibration.fit_cross_scan(subband.astronomy_dataset, position)
            channel = fit["frequency"].to_numpy() * u.MHz
            inside = (channel >= band[0]) & (channel <= band[1])
            width_times_frequency += list(
                fit["fwhm"].to_numpy()[inside] * channel[inside].value
            )
    return np.nanmedian(width_times_frequency) * u.arcmin * u.MHz / frequency


def pks_0043_424() -> Source:
    """PKS 0043-424 with its SPICE-RACS polarisation, as seen by Parkes."""
    name = "PKS 0043-424"
    position = SkyCoord.from_name(name)
    reference_frequency = 943.5 * u.MHz
    nearby = spice_racs_components(position, 60 * u.arcmin)
    band = (
        (nearby["minFreq"].min() * u.Hz).to(u.MHz),
        (nearby["maxFreq"].max() * u.Hz).to(u.MHz),
    )
    fwhm = beam_fwhm(reference_frequency, band)
    components = rotate_to_local_north(
        nearby[nearby["_r"] <= 2 * fwhm.to_value(u.arcmin)]
    )
    model = integrate_beam_polarisation(components, fwhm, reference_frequency)
    model = replace(
        model,
        fraction=round(model.fraction, 4),
        angle=model.angle.round(2),
        rotation_measure=None
        if model.rotation_measure is None
        else model.rotation_measure.round(2),
        frequency_range=(band[0].round(1), band[1].round(1)),
        mjd=round(float(components["Start"].median()), 1),
        reference=(
            "SPICE-RACS DR2 (Thomson et al. 2026; VizieR J/other/PASA/43.89/srdr2), "
            "rotated to local north and summed over the "
            f"{fwhm.to_value(u.arcmin):.1f} arcmin Parkes beam by spice_racs_model.py; "
            "peak-pixel fractions of resolved lobes, so the fraction is an upper bound"
        ),
    )
    return Source(
        name, position, polarisation=(model,), aliases=("0043-424", "J0046-4207")
    )


if __name__ == "__main__":
    print(pks_0043_424().to_toml(), end="")
