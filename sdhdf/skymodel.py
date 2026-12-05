"""Calibrator sky models: flux density and polarisation of calibrator sources.

A sky model is a TOML file (see ``sdhdf/data/calibrators.toml`` for the
format). The built-in models are made by ``scripts/build_calibrators.py`` from
the published tables. :func:`fetch_atca_source` returns the same objects, so a
fetched model can be saved and reused offline.
"""

from __future__ import annotations

import functools
import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.constants import c as speed_of_light  # ty: ignore[missing-module-member]
from astropy.coordinates import SkyCoord
from astropy.units import Quantity
from numpy.typing import NDArray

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


def _wavelength_sq(frequency: Quantity) -> NDArray[np.float64]:
    return np.asarray((speed_of_light / frequency).to_value(u.m) ** 2, dtype=float)


def _within(
    frequency: Quantity, frequency_range: tuple[Quantity, Quantity] | None
) -> NDArray[np.bool_]:
    if frequency_range is None:
        return np.ones(np.shape(frequency), dtype=bool)
    low, high = frequency_range
    return np.asarray((frequency >= low) & (frequency <= high), dtype=bool)


@dataclass(frozen=True)
class PolarisationModel:
    """Linear polarisation of a source: a power law in wavelength with Faraday rotation.

    The fraction is ``fraction * (lambda / lambda_ref) ** fraction_index`` and
    the angle ``angle + rotation_measure * (lambda**2 - lambda_ref**2)``.

    Attributes:
        reference_frequency (Quantity): Frequency at which ``fraction`` and
            ``angle`` are given.
        fraction (float): Linearly polarised fraction.
        angle (Quantity): Polarisation angle, east of north.
        rotation_measure (Quantity | None): Rotation measure, if known.
        reference (str): Where the model comes from.
        fraction_index (float): Power-law index of the fraction in wavelength.
        frequency_range (tuple[Quantity, Quantity] | None): Frequencies the
            model was measured over, or None for no limit.
        mjd (float | None): Epoch of the model.
    """

    reference_frequency: Quantity
    fraction: float
    angle: Quantity
    rotation_measure: Quantity | None = None
    reference: str = ""
    fraction_index: float = 0.0
    frequency_range: tuple[Quantity, Quantity] | None = None
    mjd: float | None = None

    def fraction_at(self, frequency: Quantity) -> NDArray[np.float64]:
        """Linearly polarised fraction at ``frequency``."""
        ratio = (self.reference_frequency / frequency).to_value(
            u.dimensionless_unscaled
        )
        return np.asarray(self.fraction * ratio**self.fraction_index, dtype=float)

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

    def covers(self, frequency: Quantity) -> NDArray[np.bool_]:
        """Whether each frequency is within ``frequency_range``."""
        return _within(frequency, self.frequency_range)

    @classmethod
    def from_dict(cls, entry: dict[str, Any]) -> PolarisationModel:
        """Read one ``[[source.polarisation]]`` entry of a sky model file."""
        rm = entry.get("rotation_measure")
        frequency_range = entry.get("frequency_range")
        return cls(
            reference_frequency=u.Quantity(entry["reference_frequency"]),
            fraction=entry["fraction"],
            angle=u.Quantity(entry["angle"]),
            rotation_measure=None if rm is None else u.Quantity(rm),
            reference=entry.get("reference", ""),
            fraction_index=entry.get("fraction_index", 0.0),
            frequency_range=None
            if frequency_range is None
            else (u.Quantity(frequency_range[0]), u.Quantity(frequency_range[1])),
            mjd=entry.get("mjd"),
        )

    def to_toml(self) -> str:
        """This model as a ``[[source.polarisation]]`` entry of a sky model file."""
        lines = [
            "[[source.polarisation]]",
            f'reference_frequency = "{self.reference_frequency}"',
            f"fraction = {self.fraction}",
            f'angle = "{self.angle}"',
        ]
        if self.rotation_measure is not None:
            lines.append(f'rotation_measure = "{self.rotation_measure}"')
        if self.fraction_index:
            lines.append(f"fraction_index = {self.fraction_index}")
        if self.frequency_range is not None:
            low, high = self.frequency_range
            lines.append(f'frequency_range = ["{low}", "{high}"]')
        if self.mjd is not None:
            lines.append(f"mjd = {self.mjd}")
        lines.append(f"reference = {json.dumps(self.reference)}")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True, eq=False)
class TabulatedPolarisation:
    """Linear polarisation of a source tabulated against frequency.

    Fraction and angle are interpolated linearly in wavelength squared, and
    are NaN outside the tabulated frequencies.

    Attributes:
        frequency (Quantity): Tabulated frequencies.
        fraction (tuple[float, ...]): Linearly polarised fraction at each.
        angle (Quantity): Polarisation angle at each, east of north.
        mjd (float | None): Epoch of the table.
        reference (str): Where the table comes from.
    """

    frequency: Quantity
    fraction: tuple[float, ...]
    angle: Quantity
    mjd: float | None = None
    reference: str = ""

    @property
    def frequency_range(self) -> tuple[Quantity, Quantity]:
        """Lowest and highest tabulated frequency."""
        return self.frequency.min(), self.frequency.max()

    def _interpolate(
        self, frequency: Quantity, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        order = np.argsort(_wavelength_sq(self.frequency))
        result = np.interp(
            _wavelength_sq(frequency),
            _wavelength_sq(self.frequency)[order],
            values[order],
        )
        return np.asarray(np.where(self.covers(frequency), result, np.nan))

    def fraction_at(self, frequency: Quantity) -> NDArray[np.float64]:
        """Linearly polarised fraction at ``frequency``."""
        return self._interpolate(frequency, np.asarray(self.fraction, dtype=float))

    def angle_at(self, frequency: Quantity) -> Quantity:
        """Polarisation angle at ``frequency``."""
        order = np.argsort(self.frequency)
        unwrapped = np.empty(len(order))
        unwrapped[order] = np.unwrap(self.angle.to_value(u.deg)[order], period=180)
        return u.Quantity(self._interpolate(frequency, unwrapped), u.deg)

    def covers(self, frequency: Quantity) -> NDArray[np.bool_]:
        """Whether each frequency is within the table."""
        return _within(frequency, self.frequency_range)

    @classmethod
    def from_dict(cls, entry: dict[str, Any]) -> TabulatedPolarisation:
        """Read one tabulated ``[[source.polarisation]]`` entry of a sky model file."""
        return cls(
            frequency=u.Quantity([u.Quantity(f) for f in entry["frequency"]]),
            fraction=tuple(entry["fraction"]),
            angle=u.Quantity([u.Quantity(a) for a in entry["angle"]]),
            mjd=entry.get("mjd"),
            reference=entry.get("reference", ""),
        )

    def to_toml(self) -> str:
        """This table as a ``[[source.polarisation]]`` entry of a sky model file."""
        lines = [
            "[[source.polarisation]]",
            f"frequency = {json.dumps([str(f) for f in self.frequency])}",
            f"fraction = {json.dumps(list(self.fraction))}",
            f"angle = {json.dumps([str(a) for a in self.angle])}",
        ]
        if self.mjd is not None:
            lines.append(f"mjd = {self.mjd}")
        lines.append(f"reference = {json.dumps(self.reference)}")
        return "\n".join(lines) + "\n"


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
        polarisation (tuple): Polarisation models
            (:class:`PolarisationModel` or :class:`TabulatedPolarisation`).
        aliases (tuple[str, ...]): Other names of the source.
    """

    name: str
    position: SkyCoord
    flux: tuple[FluxModel, ...] = ()
    polarisation: tuple[PolarisationModel | TabulatedPolarisation, ...] = ()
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

    def choose_polarisation_models(
        self, frequency: Quantity, mjd: float | None = None
    ) -> NDArray[np.int64]:
        """Index into ``polarisation`` of the model to use at each frequency.

        Of the models covering a frequency, the one nearest in time to
        ``mjd`` is used (the latest with no ``mjd``). Models without an epoch
        come last.

        Args:
            frequency (Quantity): Frequencies.
            mjd (float, optional): Epoch of the observation.

        Returns:
            NDArray: Model index for each frequency, -1 where none covers it.
        """

        def distance(index: int) -> float:
            epoch = self.polarisation[index].mjd
            if epoch is None:
                return np.inf
            return -epoch if mjd is None else abs(epoch - mjd)

        chosen = np.full(np.shape(frequency), -1, dtype=np.int64)
        for index in sorted(range(len(self.polarisation)), key=distance):
            covered = self.polarisation[index].covers(frequency)
            chosen = np.where((chosen < 0) & covered, index, chosen)
        return chosen

    @classmethod
    def from_dict(cls, entry: dict[str, Any]) -> Source:
        """Read one ``[[source]]`` entry of a sky model file.

        Without ``ra`` and ``dec`` the position is resolved from the name with
        Sesame. ``polarisation`` may be one table or a list of them.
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
        entries = entry.get("polarisation", [])
        polarisation = tuple(
            TabulatedPolarisation.from_dict(pol)
            if "frequency" in pol
            else PolarisationModel.from_dict(pol)
            for pol in ([entries] if isinstance(entries, dict) else entries)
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
        for pol in self.polarisation:
            lines += ["", pol.to_toml().rstrip("\n")]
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


def rotate_to_local_north(components: pd.DataFrame) -> pd.DataFrame:
    """SPICE-RACS DR2 components with ``PolPA`` east of local north.

    ASKAP measures angles from north at the field's boresight, the latitude
    direction of a frame centred on it. Each angle is rotated by the angle from
    local north to that direction at the component, as in
    POSSUM-Collaboration/spice-racs-fix. Boresights are the RACS-low3 field
    centres in ``sdhdf/data/spice_racs_fields.csv``.

    Args:
        components (pd.DataFrame): SPICE-RACS rows with ``TileID``,
            ``RAJ2000``, ``DEJ2000`` and ``PolPA``, in degrees. If ``Sep``, the
            catalogue's distance from the field centre, is present it is
            checked against the boresight.

    Returns:
        pd.DataFrame: A copy with ``PolPA`` rotated.

    Raises:
        KeyError: If a tile is not a known field.
        ValueError: If a boresight disagrees with ``Sep`` by more than 1 arcsec.
    """
    with resources.as_file(
        resources.files("sdhdf.data") / "spice_racs_fields.csv"
    ) as path:
        fields = pd.read_csv(path, comment="#", index_col="FIELD_NAME")
    boresight = fields.loc[list(components["TileID"].str.strip())]
    ra0 = np.radians(boresight["RA_DEG"].to_numpy())
    dec0 = np.radians(boresight["DEC_DEG"].to_numpy())
    ra = np.radians(components["RAJ2000"].to_numpy(dtype=float))
    dec = np.radians(components["DEJ2000"].to_numpy(dtype=float))
    if "Sep" in components:
        separation = SkyCoord(ra0, dec0, unit="rad").separation(
            SkyCoord(ra, dec, unit="rad")
        )
        worst = np.max(np.abs(separation.deg - components["Sep"].to_numpy(dtype=float)))
        if worst * 3600 > 1:
            msg = (
                f"A SPICE-RACS boresight is {worst * 3600:.1f} arcsec from the "
                "catalogue's field centre; the field table may be for another epoch"
            )
            raise ValueError(msg)
    gamma = np.arctan2(
        np.sin(dec0) * np.sin(ra - ra0),
        np.cos(dec) * np.cos(dec0) + np.sin(dec) * np.sin(dec0) * np.cos(ra - ra0),
    )
    return components.assign(PolPA=components["PolPA"] + np.degrees(gamma))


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
    its own rotation measure. Angles must be east of local north, so pass
    SPICE-RACS DR2 components through :func:`rotate_to_local_north` first.

    SPICE-RACS gives the polarisation at each component's peak pixel, and an
    interferometer misses extended emission. For components larger than the
    synthesised beam the fraction is therefore only a rough upper bound, and
    the angle is the more reliable part of the result.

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
