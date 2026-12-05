"""Build sdhdf/data/calibrators.toml from published calibrator measurements.

    python scripts/build_calibrators.py [--server HOST] [--output PATH]

Every number is read from a machine-readable source:

- Polarisation: Taylor & Legodi (2024, TL24) table 3 from VizieR, with their
  observing dates and band from the paper's arXiv source, and Perley & Butler
  (2013, PB13) table 4 for 3C138 from its arXiv source. 3C138 is the only PB13
  source Parkes can reach.
- Positions: Sesame. Each name must match its J2000 name and every alias must
  resolve to the same position.

The PKS 1934-638 flux model (Reynolds 1994) has no machine-readable source and
is kept as published. ``pytest -m network`` rebuilds the file and compares it
with the shipped one.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import re
import tarfile
import urllib.parse
import urllib.request
from datetime import datetime
from io import StringIO
from pathlib import Path

import astropy.units as u
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.coordinates.name_resolve import NameResolveError
from astropy.time import Time

from sdhdf.skymodel import (
    FluxModel,
    PolarisationModel,
    Source,
    TabulatedPolarisation,
)


def query_vizier(table: str, server: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """All rows of a VizieR table, and the unit of each column."""
    query = urllib.parse.urlencode(
        {"-source": table, "-out.all": "", "-out.max": "unlimited"}
    )
    with urllib.request.urlopen(
        f"https://{server}/viz-bin/asu-tsv?{query}", timeout=120
    ) as response:
        text = response.read().decode()
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    # After the header come a units line and a dashes line
    names = [name.strip() for name in lines[0].split("\t")]
    units = dict(
        zip(names, (unit.strip() for unit in lines[1].split("\t")), strict=True)
    )
    rows = pd.read_csv(StringIO("\n".join(lines[:1] + lines[3:])), sep="\t", dtype=str)
    rows.columns = names
    for column in rows.columns:
        rows[column] = rows[column].str.strip()
        with contextlib.suppress(ValueError):
            rows[column] = pd.to_numeric(rows[column])
    return rows, units


def arxiv_tex(identifier: str, title: str) -> str:
    """The LaTeX source of an arXiv paper, all .tex files joined.

    ``title`` must be the paper's, so a wrong identifier fails.
    """
    with urllib.request.urlopen(
        f"https://arxiv.org/e-print/{identifier}", timeout=120
    ) as response:
        data = gzip.decompress(response.read())
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            texts = [
                archive.extractfile(member).read().decode(errors="replace")
                for member in archive.getmembers()
                if member.isfile() and member.name.endswith(".tex")
            ]
    except tarfile.ReadError:
        # A single-file submission is the gzipped .tex itself
        texts = [data.decode(errors="replace")]
    tex = "\n".join(texts)
    if f"\\title{{{title}}}" not in tex:
        msg = f"arXiv {identifier} is not '{title}'"
        raise ValueError(msg)
    return tex


def search(pattern: str, text: str) -> re.Match[str]:
    """The first match of ``pattern``, or an error naming it."""
    match = re.search(pattern, text, flags=re.DOTALL)
    if match is None:
        msg = f"Pattern not found in the source: {pattern}"
        raise ValueError(msg)
    return match


def tl24_models(server: str) -> dict[str, PolarisationModel]:
    """TL24 polarisation models, by name."""
    table, units = query_vizier("J/AJ/167/273/table3", server)
    fraction_unit, angle_unit, rm_unit = (
        u.Unit(units[column], format="cds") for column in ("p1400", "PA1400", "RM")
    )
    tex = arxiv_tex(
        "2405.04131", "A MeerKAT Polarization Survey of Southern Calibration Sources"
    )
    runs = search(
        r"first observing run occurred on (\d+ \w+ \d{4}) and the second run on "
        r"(\d+ \w+ \d{4})\.\s+The first run observed \d+ sources in the RA range "
        r"(\d+)--(\d+) hours",
        tex,
    )
    first, second = (
        Time(datetime.strptime(runs.group(i), "%d %B %Y")).mjd for i in (1, 2)
    )
    first_run_hours = (int(runs.group(3)), int(runs.group(4)))
    band = search(r"between (\d+)\\,MHz to (\d+)\\,MHz", tex)
    frequency_range = (int(band.group(1)) * u.MHz, int(band.group(2)) * u.MHz)
    models = {}
    for row in table.itertuples():
        hour = int(row.Name[1:3])
        mjd = first if first_run_hours[0] <= hour <= first_run_hours[1] else second
        models[row.Name] = PolarisationModel(
            reference_frequency=1400 * u.MHz,
            fraction=round(float((row.p1400 * fraction_unit).to_value("")), 6),
            angle=(row.PA1400 * angle_unit).to(u.deg),
            rotation_measure=(row.RM * rm_unit).to(u.rad / u.m**2),
            reference=(
                "Taylor & Legodi 2024, AJ 167, 273, table 3 (VizieR J/AJ/167/273); "
                f"MeerKAT {Time(mjd, format='mjd').iso[:10]}; ionosphere "
                "removed with RMextract, residual about 2 deg at 1.4 GHz"
            ),
            fraction_index=row.beta,
            frequency_range=frequency_range,
            mjd=mjd,
        )
    return models


def pb13_3c138() -> TabulatedPolarisation:
    """PB13 table 4, 3C138 columns, skipping frequencies with no entry."""
    tex = arxiv_tex(
        "1302.6662",
        "Integrated Polarization Properties of 3C48, 3C138, 3C147, and 3C286",
    )
    table = search(
        r"tablecaption\{Polarization Properties of 3C48, 3C138.*?\\enddata.*?"
        r"\\tablecomments\{[^}]*",
        tex,
    ).group(0)
    head = re.findall(r"\\colhead\{([^}]*)\}", table.split("\\startdata")[0])
    # The second header row holds units, starting with GHz
    n_columns = head.index("GHz")
    fraction_column, angle_column = head.index("3C138p"), head.index("3C138$\\chi$")
    body = table.split("\\startdata")[1].split("\\enddata")[0]
    frequency, percent, angle = [], [], []
    for line in body.split("\\\\"):
        cells = [cell.strip() for cell in line.split("&")]
        if len(cells) != n_columns or cells[fraction_column] == "--":
            continue
        frequency.append(float(cells[0]))
        percent.append(float(cells[fraction_column]))
        angle.append(float(cells[angle_column]))
    measured = search(r"measured in (\w+ \d{4})", table).group(1)
    # Mid-month, as the paper gives only the month
    epoch = datetime.strptime(measured, "%B %Y").replace(day=15)
    return TabulatedPolarisation(
        frequency=u.Quantity(frequency, u.GHz),
        fraction=tuple(round(p / 100, 6) for p in percent),
        angle=u.Quantity(angle, u.deg),
        mjd=Time(epoch).mjd,
        reference=(
            f"Perley & Butler 2013, ApJS 206, 16, table 4; VLA, {measured}; "
            "3C138 has varied since a flare in 2003"
        ),
    )


def resolve(name: str) -> SkyCoord:
    """Sesame position of a name. Bare numbers are tried as PKS, then TXS, names."""
    if not re.fullmatch(r"J?\d{4}[+-]\d{3,4}", name):
        return SkyCoord.from_name(name)
    for catalogue in ("PKS", "TXS"):
        with contextlib.suppress(NameResolveError):
            return SkyCoord.from_name(f"{catalogue} {name}")
    msg = f"Sesame does not know {name}"
    raise NameResolveError(msg)


def matches_j2000_name(position: SkyCoord, name: str) -> bool:
    """Whether ``position`` matches a J2000 name such as J0521+1638.

    Catalogues truncate or round these names, so a position within two
    minutes of right ascension and two arcminutes of declination matches.
    """
    match = re.fullmatch(r"J(\d{2})(\d{2})([+-])(\d{2})(\d{2})", name)
    if match is None:
        return False
    hours, minutes, sign, degrees, arcmin = match.groups()
    ra_minutes = 60 * int(hours) + int(minutes)
    dec_arcmin = (1 if sign == "+" else -1) * (60 * int(degrees) + int(arcmin))
    d_ra = (position.ra.hour * 60 - ra_minutes + 720) % 1440 - 720
    d_dec = position.dec.arcmin - dec_arcmin
    return abs(d_ra) <= 2 and abs(d_dec) <= 2


def checked_position(name: str, aliases: tuple[str, ...]) -> SkyCoord:
    """Sesame position of a source, checked against all its names.

    Every name must resolve to the same position, except J2000 names that
    Sesame does not know, which must match the position instead.
    """
    names = (name, *aliases)
    positions = {}
    for candidate in names:
        try:
            positions[candidate] = resolve(candidate)
        except NameResolveError:
            if not re.fullmatch(r"J\d{4}[+-]\d{4}", candidate):
                raise
    position = positions[next(iter(positions))]
    for other, where in positions.items():
        if position.separation(where) > 10 * u.arcsec:
            msg = f"{other} resolves {position.separation(where).arcsec:.1f} arcsec from {name}"
            raise ValueError(msg)
    for other in names:
        if other.startswith("J") and not matches_j2000_name(position, other):
            msg = f"{name} is at {position.to_string('hmsdms')}, not {other}"
            raise ValueError(msg)
    return position


def build_calibrators(server: str) -> str:
    """The built-in calibrator sky model, as TOML.

    Args:
        server (str): VizieR server, e.g. ``vizier.cfa.harvard.edu``.

    Returns:
        str: The contents of ``sdhdf/data/calibrators.toml``.
    """
    header = """\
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
    # Other names of each source, all checked against Sesame
    aliases_by_name = {
        "PKS 1934-638": ("1934-638", "J1939-6342"),
        "J0059+0006": ("0056-001",),
        "J0108+0134": ("0106+013",),
        "J1051-2023": (),
        "J1239-1023": ("1237-101",),
        "J1424-4913": ("1421-490",),
        "J1512-0906": ("1510-089",),
        "J1517-2422": ("1514-241", "AP Lib"),
        "J1550+0527": ("1548+056",),
        "J1923-2104": ("1920-211",),
        "J2131-1207": ("2128-123",),
        "3C138": ("J0521+1638", "0518+165"),
    }
    tl24 = tl24_models(server)
    polarisation = {name: (model,) for name, model in tl24.items()}
    polarisation["3C138"] = (tl24["J0521+1638"], pb13_3c138())
    flux = {
        "PKS 1934-638": (
            FluxModel(
                1 * u.MHz,
                (-30.7667, 26.4908, -7.0977, 0.605334),
                reference="Reynolds 1994, ATNF Technical Document AT/39.3/040",
            ),
        )
    }
    sources = [
        Source(
            name,
            checked_position(name, aliases),
            flux=flux.get(name, ()),
            polarisation=polarisation.get(name, ()),
            aliases=aliases,
        )
        for name, aliases in aliases_by_name.items()
    ]
    body = "\n".join(source.to_toml() for source in sources)
    return f"{header}\n{body}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--server", default="vizier.cds.unistra.fr", help="VizieR mirror"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[1] / "sdhdf" / "data" / "calibrators.toml",
    )
    args = parser.parse_args()
    args.output.write_text(build_calibrators(args.server), encoding="utf-8")


if __name__ == "__main__":
    main()
