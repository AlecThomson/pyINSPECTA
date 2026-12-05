"""Build sdhdf/data/calibrators.toml from published calibrator measurements.

    python scripts/build_calibrators.py [--server HOST]

- PKS 1934-638 flux density: Reynolds (1994).
- Polarisation: Perley & Butler (2013, PB13) for 3C138, the only one of their
  sources Parkes can reach, and Taylor & Legodi (2024, TL24) for their ten
  wide-band calibrators and 3C138. Other sources need a user sky model.
"""

from __future__ import annotations

import argparse
import contextlib
import urllib.parse
import urllib.request
from io import StringIO
from pathlib import Path

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.time import Time

from sdhdf.skymodel import (
    FluxModel,
    PolarisationModel,
    Source,
    TabulatedPolarisation,
)

HEADER = """\
# Built-in calibrator sky model, made by scripts/build_calibrators.py.
# User sky models use the same format.
#
# [[source]]
# name = "PKS 1934-638"
# aliases = ["1934-638"]             # other names it is looked up by
# ra = "19:39:25.026"                # hours; leave out ra and dec to resolve the name with Sesame
# dec = "-63:42:45.63"               # degrees
#
# [[source.flux]]                    # any number of epochs
# reference_frequency = "1 MHz"
# log_coefficients = [...]           # log10(S/Jy) = sum c_i log10(nu/reference_frequency)^i
# # coefficients = [...]             # or S/Jy = sum c_i (nu/reference_frequency)^i
# mjd = 55613.3                      # optional: epoch of the model, the nearest is used
# reference = "..."
#
# [[source.polarisation]]            # optional, any number
# reference_frequency = "943.5 MHz"  # fraction and angle are given at this frequency
# fraction = 0.15
# angle = "151.5 deg"                # east of north
# rotation_measure = "3.3 rad / m2"  # needed to compare at other frequencies
# fraction_index = -0.8              # optional: fraction proportional to wavelength^index
# frequency_range = ["744 MHz", "1032 MHz"]  # optional: where the model applies
# mjd = 60000                        # optional: epoch
# reference = "..."
#
# [[source.polarisation]]            # or a table, interpolated in wavelength squared
# frequency = ["1.05 GHz", "1.45 GHz"]
# fraction = [0.056, 0.075]
# angle = ["-14 deg", "-11 deg"]
#
# Each channel is compared with the model covering it that is nearest in time.
# TL24 measured each source once, and several are blazars (e.g. PKS 1510-089,
# AP Lib) whose polarisation can vary, so compare sources with each other.
"""


def query_vizier(table: str, server: str) -> pd.DataFrame:
    """All rows of a VizieR table, as strings and numbers."""
    query = urllib.parse.urlencode(
        {"-source": table, "-out.all": "", "-out.max": "unlimited"}
    )
    with urllib.request.urlopen(
        f"https://{server}/viz-bin/asu-tsv?{query}", timeout=120
    ) as response:
        text = response.read().decode()
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    # After the header come a units line and a dashes line
    rows = pd.read_csv(StringIO("\n".join(lines[:1] + lines[3:])), sep="\t", dtype=str)
    rows.columns = rows.columns.str.strip()
    for column in rows.columns:
        rows[column] = rows[column].str.strip()
        with contextlib.suppress(ValueError):
            rows[column] = pd.to_numeric(rows[column])
    return rows


def tl24_models(server: str) -> dict[str, PolarisationModel]:
    """TL24 polarisation models, by name."""
    table = query_vizier("J/AJ/167/273/table3", server)
    # Run 1 (19 Aug 2019) observed RA 11-23 h and run 2 (29 Aug 2020) RA 0-11 h
    epochs = {1: Time("2019-08-19").mjd, 2: Time("2020-08-29").mjd}
    models = {}
    for row in table.itertuples():
        run = 1 if int(row.Name[1:3]) >= 11 else 2
        models[row.Name] = PolarisationModel(
            reference_frequency=1400 * u.MHz,
            fraction=round(row.p1400 / 100, 6),
            angle=row.PA1400 * u.deg,
            rotation_measure=row.RM * u.rad / u.m**2,
            reference=(
                "Taylor & Legodi 2024, AJ 167, 273, table 3 (VizieR J/AJ/167/273); "
                f"MeerKAT {Time(epochs[run], format='mjd').iso[:10]}; ionosphere "
                "removed with RMextract, residual about 2 deg at 1.4 GHz"
            ),
            fraction_index=row.beta,
            frequency_range=(880 * u.MHz, 1680 * u.MHz),
            mjd=epochs[run],
        )
    return models


def pb13_3c138() -> TabulatedPolarisation:
    """PB13 table 4, 3C138 columns (December 2010; 3.75 GHz has no entry)."""
    frequency_ghz = [
        1.05, 1.45, 1.64, 1.95, 2.45, 2.95, 3.25, 4.5, 5.0, 6.5, 7.25, 8.1, 8.8,
        12.8, 13.7, 14.6, 15.5, 18.1, 19.0, 22.4, 23.3, 36.5, 43.5,
    ]  # fmt: skip
    percent = [
        5.6, 7.5, 8.4, 9.0, 10.4, 10.7, 10.0, 10.0, 10.4, 9.8, 10.0, 10.4, 10.1,
        8.4, 7.9, 7.7, 7.4, 6.7, 6.5, 6.7, 6.6, 6.6, 6.5,
    ]  # fmt: skip
    angle_deg = [
        -14, -11, -10, -10, -9, -10, -10, -11, -11, -12, -12, -10, -8,
        -7, -7, -8, -9, -12, -13, -16, -17, -24, -27,
    ]  # fmt: skip
    return TabulatedPolarisation(
        frequency=u.Quantity(frequency_ghz, u.GHz),
        fraction=tuple(round(p / 100, 6) for p in percent),
        angle=u.Quantity(angle_deg, u.deg, dtype=float),
        mjd=Time("2010-12-15").mjd,
        reference=(
            "Perley & Butler 2013, ApJS 206, 16, table 4; VLA, December 2010; "
            "3C138 has varied since a flare in 2003"
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", default="vizier.cds.unistra.fr", help="VizieR mirror")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[1] / "sdhdf" / "data" / "calibrators.toml",
    )
    args = parser.parse_args()
    tl24 = tl24_models(args.server)

    # Positions of the brightest SPICE-RACS DR2 component at each name
    wide_band = {
        "J0059+0006": ("0:59:05.429", "+0:06:51.74", ("0056-001",)),
        "J0108+0134": ("1:08:38.690", "+1:34:59.00", ("0106+013",)),
        "J1051-2023": ("10:51:32.107", "-20:23:48.74", ()),
        "J1239-1023": ("12:39:43.171", "-10:23:29.85", ("1237-101",)),
        "J1424-4913": ("14:24:32.333", "-49:13:50.95", ("1421-490",)),
        "J1512-0906": ("15:12:50.593", "-9:06:00.76", ("1510-089",)),
        "J1517-2422": ("15:17:41.857", "-24:22:20.14", ("1514-241", "AP Lib")),
        "J1550+0527": ("15:50:35.292", "+5:27:09.23", ("1548+056",)),
        "J1923-2104": ("19:23:32.088", "-21:04:32.76", ("1920-211",)),
        "J2131-1207": ("21:31:35.155", "-12:07:05.42", ("2128-123",)),
    }
    sources = [
        Source(
            "PKS 1934-638",
            # ATCA calibrator database
            SkyCoord("19:39:25.026", "-63:42:45.63", unit=(u.hourangle, u.deg)),
            flux=(
                FluxModel(
                    1 * u.MHz,
                    (-30.7667, 26.4908, -7.0977, 0.605334),
                    reference="Reynolds 1994, ATNF Technical Document AT/39.3/040",
                ),
            ),
            aliases=("1934-638", "J1939-6342"),
        ),
        *(
            Source(
                name,
                SkyCoord(ra, dec, unit=(u.hourangle, u.deg)),
                polarisation=(tl24[name],),
                aliases=aliases,
            )
            for name, (ra, dec, aliases) in wide_band.items()
        ),
        Source(
            "3C138",
            SkyCoord("5:21:09.972", "+16:38:20.76", unit=(u.hourangle, u.deg)),
            polarisation=(tl24["J0521+1638"], pb13_3c138()),
            aliases=("J0521+1638", "0518+165"),
        ),
    ]
    body = "\n".join(source.to_toml() for source in sources)
    args.output.write_text(f"{HEADER}\n{body}", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
