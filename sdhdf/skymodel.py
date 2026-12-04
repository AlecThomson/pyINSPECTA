"""Calibrator sky models: flux density and polarisation of calibrator sources.

A sky model is a TOML file (see ``sdhdf/data/calibrators.toml`` for the
format). Catalogue fetchers return the same objects, so a fetched model can be
saved and reused offline.
"""

from __future__ import annotations

import contextlib
import functools
import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from importlib import resources
from io import StringIO
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.constants import c as speed_of_light  # ty: ignore[missing-module-member]
from astropy.coordinates import SkyCoord
from astropy.units import Quantity

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


@dataclass(frozen=True)
class FluxModel:
    """A Stokes I spectrum, as a polynomial in frequency.

    With ``log`` set, ``log10(S / Jy) = sum(c_i * log10(nu / nu_ref)^i)``,
    otherwise ``S / Jy = sum(c_i * (nu / nu_ref)^i)``.

    Attributes:
        reference_frequency (Quantity): ``nu_ref``.
        coefficients (tuple[float, ...]): ``c_i``, lowest order first.
        log (bool): Whether the polynomial is in log space.
        mjd (float | None): Epoch of the model, or None if it does not vary.
        reference (str): Where the model comes from.
    """

    reference_frequency: Quantity
    coefficients: tuple[float, ...]
    log: bool = True
    mjd: float | None = None
    reference: str = ""

    def flux_density(self, frequency: Quantity) -> Quantity:
        """Stokes I flux density at ``frequency``."""
        x = (frequency / self.reference_frequency).to_value(u.dimensionless_unscaled)
        if self.log:
            return u.Quantity(
                10 ** np.polynomial.polynomial.polyval(np.log10(x), self.coefficients),
                u.Jy,
            )
        return u.Quantity(np.polynomial.polynomial.polyval(x, self.coefficients), u.Jy)


@dataclass(frozen=True)
class PolarisationModel:
    """Linear polarisation of a source.

    Attributes:
        reference_frequency (Quantity): Frequency at which ``fraction`` and
            ``angle`` are given.
        fraction (float): Linearly polarised fraction.
        angle (Quantity): Polarisation angle, east of north.
        rotation_measure (Quantity | None): Rotation measure, if known.
        reference (str): Where the model comes from.
    """

    reference_frequency: Quantity
    fraction: float
    angle: Quantity
    rotation_measure: Quantity | None = None
    reference: str = ""

    def angle_at(self, frequency: Quantity) -> Quantity:
        """Polarisation angle at ``frequency``, using the rotation measure."""
        if self.rotation_measure is None:
            msg = "The polarisation model has no rotation measure"
            raise ValueError(msg)
        delta_wavelength_sq = (speed_of_light / frequency) ** 2 - (
            speed_of_light / self.reference_frequency
        ) ** 2
        rotation = (self.rotation_measure * delta_wavelength_sq).to(u.rad)
        return (self.angle + rotation).to(u.deg)


@functools.cache
def _resolve_name(name: str) -> SkyCoord:
    """Position of a named source from Sesame, looked up once per session."""
    return SkyCoord.from_name(name)


def _normalise_name(name: str) -> str:
    return name.lower().replace(" ", "").removeprefix("pks")


@dataclass(frozen=True)
class Source:
    """A calibrator source.

    Attributes:
        name (str): Source name.
        position (SkyCoord): Position.
        flux (tuple[FluxModel, ...]): Flux models, one per epoch.
        polarisation (PolarisationModel | None): Polarisation, if known.
        aliases (tuple[str, ...]): Other names of the source.
    """

    name: str
    position: SkyCoord
    flux: tuple[FluxModel, ...] = ()
    polarisation: PolarisationModel | None = None
    aliases: tuple[str, ...] = ()

    def matches(self, name: str) -> bool:
        """Whether ``name`` is the name or an alias of this source."""
        return _normalise_name(name) in {
            _normalise_name(n) for n in (self.name, *self.aliases)
        }

    def flux_model(self, mjd: float | None = None) -> FluxModel:
        """The flux model nearest in time to ``mjd``.

        Models without an epoch are used when there is no dated model. With
        no ``mjd``, the latest dated model is used.
        """
        if not self.flux:
            msg = f"No flux model for {self.name}"
            raise ValueError(msg)
        dated = [m for m in self.flux if m.mjd is not None]
        if not dated:
            return self.flux[0]
        if mjd is None:
            return max(dated, key=lambda m: m.mjd or 0)
        return min(dated, key=lambda m: abs((m.mjd or 0) - mjd))

    def flux_density(self, frequency: Quantity, mjd: float | None = None) -> Quantity:
        """Stokes I flux density at ``frequency``, from the model nearest ``mjd``."""
        return self.flux_model(mjd).flux_density(frequency)

    @classmethod
    def from_dict(cls, entry: dict[str, Any]) -> Source:
        """Read one ``[[source]]`` entry of a sky model file.

        Without ``ra`` and ``dec`` the position is resolved from the name with Sesame.
        """
        flux = []
        for model in entry.get("flux", []):
            log = "log_coefficients" in model
            flux.append(
                FluxModel(
                    reference_frequency=u.Quantity(model["reference_frequency"]),
                    coefficients=tuple(
                        model["log_coefficients" if log else "coefficients"]
                    ),
                    log=log,
                    mjd=model.get("mjd"),
                    reference=model.get("reference", ""),
                )
            )
        polarisation = None
        if (pol := entry.get("polarisation")) is not None:
            rm = pol.get("rotation_measure")
            polarisation = PolarisationModel(
                reference_frequency=u.Quantity(pol["reference_frequency"]),
                fraction=pol["fraction"],
                angle=u.Quantity(pol["angle"]),
                rotation_measure=None if rm is None else u.Quantity(rm),
                reference=pol.get("reference", ""),
            )
        if "ra" in entry:
            position = SkyCoord(entry["ra"], entry["dec"], unit=(u.hourangle, u.deg))
        else:
            position = _resolve_name(entry["name"])
        return cls(
            name=entry["name"],
            position=position,
            flux=tuple(flux),
            polarisation=polarisation,
            aliases=tuple(entry.get("aliases", [])),
        )

    def to_toml(self) -> str:
        """This source as a ``[[source]]`` entry of a sky model file."""
        ra = self.position.ra.to_string(unit=u.hourangle, sep=":", precision=3)
        dec = self.position.dec.to_string(sep=":", precision=2, alwayssign=True)
        lines = [
            "[[source]]",
            f"name = {json.dumps(self.name)}",
            f"aliases = {json.dumps(list(self.aliases))}",
            f'ra = "{ra}"',
            f'dec = "{dec}"',
        ]
        for model in self.flux:
            key = "log_coefficients" if model.log else "coefficients"
            lines += [
                "",
                "[[source.flux]]",
                f'reference_frequency = "{model.reference_frequency}"',
                f"{key} = {json.dumps(list(model.coefficients))}",
            ]
            if model.mjd is not None:
                lines.append(f"mjd = {model.mjd}")
            lines.append(f"reference = {json.dumps(model.reference)}")
        if (pol := self.polarisation) is not None:
            lines += [
                "",
                "[source.polarisation]",
                f'reference_frequency = "{pol.reference_frequency}"',
                f"fraction = {pol.fraction}",
                f'angle = "{pol.angle}"',
            ]
            if pol.rotation_measure is not None:
                lines.append(f'rotation_measure = "{pol.rotation_measure}"')
            lines.append(f"reference = {json.dumps(pol.reference)}")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class SkyModel:
    """A set of calibrator sources.

    Attributes:
        sources (tuple[Source, ...]): The sources.
    """

    sources: tuple[Source, ...] = ()

    @classmethod
    def from_toml(cls, text: str) -> SkyModel:
        """Read a sky model from TOML text."""
        entries = tomllib.loads(text).get("source", [])
        return cls(tuple(Source.from_dict(entry) for entry in entries))

    @classmethod
    def from_file(cls, path: str | Path) -> SkyModel:
        """Read a sky model file."""
        return cls.from_toml(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def builtin(cls) -> SkyModel:
        """The sky model bundled with the package."""
        text = (resources.files("sdhdf.data") / "calibrators.toml").read_text(
            encoding="utf-8"
        )
        return cls.from_toml(text)

    def to_file(self, path: str | Path) -> None:
        """Write the sky model to a TOML file."""
        text = "\n".join(source.to_toml() for source in self.sources)
        Path(path).write_text(text, encoding="utf-8")

    def with_sources(self, *sources: Source) -> SkyModel:
        """A sky model with ``sources`` added, replacing any of the same name."""
        kept = tuple(
            s for s in self.sources if not any(new.matches(s.name) for new in sources)
        )
        return replace(self, sources=kept + sources)

    def source(self, name: str) -> Source:
        """The source called ``name`` (or with ``name`` as an alias)."""
        for source in self.sources:
            if source.matches(name):
                return source
        msg = f"{name} is not in the sky model"
        raise KeyError(msg)

    def nearest(self, position: SkyCoord, radius: Quantity) -> Source | None:
        """The source nearest ``position`` within ``radius``, if any."""
        if not self.sources:
            return None
        separations = [position.separation(s.position) for s in self.sources]
        index = int(np.argmin(u.Quantity(separations)))
        return self.sources[index] if separations[index] <= radius else None


def _post_json(url: str, **fields: str) -> dict[str, Any]:
    data = urllib.parse.urlencode(fields).encode()
    with urllib.request.urlopen(url, data=data, timeout=60) as response:
        result: dict[str, Any] = json.loads(response.read())
    return result


def fetch_atca_source(
    name: str,
    band: str = "16cm",
    url: str = "https://www.narrabri.atnf.csiro.au/cgi-bin/Calibrators/new/caldb_v3.pl",
) -> Source:
    """Fetch a source's position and every flux model from the ATCA calibrator database.

    Each model is valid within the ATCA band it was measured in (16cm is
    about 1.1 to 3.1 GHz) and is an extrapolation outside it.

    Args:
        name (str): ATCA calibrator name (e.g. ``"0407-658"``).
        band (str, optional): ATCA band. Defaults to ``"16cm"``.
        url (str, optional): Database query URL.

    Returns:
        Source: The source, with one flux model per epoch.
    """
    info = _post_json(url, action="info", source=name)
    if "rightascension" not in info:
        msg = f"{name} is not in the ATCA calibrator database"
        raise KeyError(msg)
    series = _post_json(url, action="band_timeseries", source=name, band=band)
    flux = []
    for epoch in series.get("time_series", []):
        coefficients = epoch["fluxdensity_coefficients"]
        log = coefficients[-1] == "log"
        flux.append(
            FluxModel(
                reference_frequency=1 * u.GHz,
                coefficients=tuple(float(c) for c in coefficients if c != "log"),
                log=log,
                mjd=float(epoch["observation_mjd"]),
                reference=f"ATCA calibrator database ({band})",
            )
        )
    flux.sort(key=lambda m: m.mjd or 0)
    return Source(
        name=info["name"],
        position=SkyCoord(
            info["rightascension"], info["declination"], unit=(u.hourangle, u.deg)
        ),
        flux=tuple(flux),
    )


def query_vizier(
    table: str,
    position: SkyCoord,
    radius: Quantity,
    columns: list[str],
    server: str = "vizier.cds.unistra.fr",
) -> pd.DataFrame:
    """Cone search of a VizieR table.

    Args:
        table (str): VizieR table (e.g. ``"J/other/PASA/43.89/srdr2"``).
        position (SkyCoord): Search centre.
        radius (Quantity): Search radius.
        columns (list[str]): Columns to return. ``_r`` (distance from the
            centre, arcmin) is always added.
        server (str, optional): VizieR server or mirror.

    Returns:
        pd.DataFrame: The matching rows.
    """
    icrs = position.icrs
    query = urllib.parse.urlencode(
        {
            "-source": table,
            "-c": f"{icrs.ra.deg} {icrs.dec.deg}",
            "-c.rm": radius.to_value(u.arcmin),
            "-out": ",".join([*columns, "_r"]),
            "-out.max": "unlimited",
        }
    )
    url = f"https://{server}/viz-bin/asu-tsv?{query}"
    with urllib.request.urlopen(url, timeout=60) as response:
        text = response.read().decode()
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    # After the header come a units line and a dashes line
    body = "\n".join(lines[:1] + lines[3:])
    rows = pd.read_csv(StringIO(body), sep="\t", dtype=str)
    rows.columns = rows.columns.str.strip()
    for column in rows.columns:
        rows[column] = rows[column].str.strip()
        with contextlib.suppress(ValueError):
            rows[column] = pd.to_numeric(rows[column])
    return rows


def integrate_beam_polarisation(
    components: pd.DataFrame,
    beam_fwhm: Quantity,
    reference_frequency: Quantity,
    min_snr: float = 8,
    reference: str = "",
) -> PolarisationModel:
    """Polarisation of a group of components as seen by a single beam.

    Components are weighted by a Gaussian beam centred on the search position
    and their Q and U are summed, each rotated to ``reference_frequency`` with
    its own rotation measure.

    Args:
        components (pd.DataFrame): SPICE-RACS rows with ``Name``, ``FTotI``
            (Jy), ``FracPol``, ``PolPA`` (deg), ``RM`` (rad/m2), ``refFreqPol``
            (Hz), ``SNRpolint`` and ``_r`` (arcmin).
        beam_fwhm (Quantity): Beam FWHM at ``reference_frequency``.
        reference_frequency (Quantity): Frequency of the result.
        min_snr (float, optional): Polarised components below this S/N count
            towards Stokes I only. Defaults to 8.
        reference (str, optional): Where the components come from.

    Returns:
        PolarisationModel: Fraction and angle at ``reference_frequency``, with
        the polarised-intensity-weighted mean rotation measure.
    """
    # Components measured in overlapping fields appear more than once
    components = components.sort_values("SNRpolint", ascending=False).drop_duplicates(
        "Name"
    )
    distance = components["_r"].to_numpy() * u.arcmin
    weight = np.exp(-4 * np.log(2) * (distance / beam_fwhm).to_value("") ** 2)
    stokes_i = np.sum(weight * components["FTotI"].to_numpy())

    polarised = (components["SNRpolint"] >= min_snr) & (components["FracPol"] > 0)
    pol = components[polarised]
    pol_weight = weight[polarised.to_numpy()]
    wavelength_sq = (speed_of_light / (pol["refFreqPol"].to_numpy() * u.Hz)) ** 2
    reference_wavelength_sq = (speed_of_light / reference_frequency) ** 2
    rm = pol["RM"].to_numpy() * u.rad / u.m**2
    angle = pol["PolPA"].to_numpy() * u.deg + (
        rm * (reference_wavelength_sq - wavelength_sq)
    ).to(u.deg)
    polarised_intensity = (
        pol_weight * pol["FracPol"].to_numpy() * pol["FTotI"].to_numpy()
    )
    q = np.sum(polarised_intensity * np.cos(2 * angle))
    u_stokes = np.sum(polarised_intensity * np.sin(2 * angle))
    return PolarisationModel(
        reference_frequency=reference_frequency.to(u.MHz),
        fraction=float(np.hypot(q, u_stokes) / stokes_i),
        angle=(0.5 * np.arctan2(u_stokes, q)).to(u.deg) % (180 * u.deg),
        rotation_measure=np.average(rm, weights=polarised_intensity),
        reference=reference,
    )


def fetch_spice_racs_polarisation(
    position: SkyCoord,
    beam_fwhm: Quantity,
    reference_frequency: Quantity = 943.5 * u.MHz,
    server: str = "vizier.cds.unistra.fr",
    table: str = "J/other/PASA/43.89/srdr2",
    min_snr: float = 8,
) -> PolarisationModel:
    """Polarisation of a calibrator, summed over a beam from SPICE-RACS.

    Args:
        position (SkyCoord): Pointing centre.
        beam_fwhm (Quantity): Beam FWHM at ``reference_frequency``.
        reference_frequency (Quantity, optional): Frequency of the result.
            Defaults to 943.5 MHz, the SPICE-RACS DR2 centre frequency.
        server (str, optional): VizieR server or mirror.
        table (str, optional): VizieR table. Defaults to SPICE-RACS DR2.
        min_snr (float, optional): See :func:`integrate_beam_polarisation`.

    Returns:
        PolarisationModel: The summed polarisation.
    """
    columns = ["Name", "FTotI", "FracPol", "PolPA", "RM", "refFreqPol", "SNRpolint"]
    components = query_vizier(table, position, 2 * beam_fwhm, columns, server=server)
    if components.empty:
        msg = f"No {table} components within {2 * beam_fwhm} of {position}"
        raise ValueError(msg)
    return integrate_beam_polarisation(
        components,
        beam_fwhm,
        reference_frequency,
        min_snr=min_snr,
        reference=f"{table} via {server}",
    )
