"""Core SDHDF module"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import astropy.units as u
import dask
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from astropy.coordinates import EarthLocation
from astropy.units import Quantity
from dask.diagnostics import ProgressBar
from matplotlib.axes import Axes

from sdhdf import averaging, calibration, flagging, history, polarisation
from sdhdf.definition import definition
from sdhdf.logger import logger
from sdhdf.reader import read_band, table_row
from sdhdf.schema import (
    VersionInfo,
    band_labels,
    beam_labels,
    detect_version,
    find_child,
    find_group,
)
from sdhdf.tables import SDHDFTable

__all__ = ["SDHDF", "Beam", "MetaData", "SubBand", "upgrade"]


def _read_tables(
    group: h5py.Group | None, kinds: dict[str, tuple[str, ...]]
) -> dict[str, SDHDFTable]:
    tables = {}
    for kind, candidates in kinds.items():
        dset = find_child(group, candidates)
        if isinstance(dset, h5py.Dataset):
            tables[kind] = SDHDFTable.from_dataset(dset, kind)
    return tables


@dataclass
class MetaData:
    """File-level SDHDF metadata.

    Tables are available as attributes by their SDHDF 4.0 names, e.g.
    ``metadata.primary_header``.

    Attributes:
        version_info (VersionInfo): Recorded and inferred definition version.
        tables (dict[str, SDHDFTable]): Metadata and configuration tables.
    """

    version_info: VersionInfo
    tables: dict[str, SDHDFTable] = field(default_factory=dict)

    @classmethod
    def from_file(cls, h5: h5py.File) -> MetaData:
        """Read the file-level metadata of an open SDHDF file."""
        groups = definition().groups
        meta = find_child(h5, groups["metadata"])
        config = find_child(h5, groups["configuration"])
        tables = {
            **_read_tables(
                meta if isinstance(meta, h5py.Group) else None,
                definition().file_tables,
            ),
            **_read_tables(
                config if isinstance(config, h5py.Group) else None,
                definition().configuration_tables,
            ),
        }
        if "history" not in tables:
            tables["history"] = SDHDFTable(history.append(None), name="history")
        return cls(version_info=detect_version(h5), tables=tables)

    def __getattr__(self, name: str) -> SDHDFTable:
        tables = self.__dict__.get("tables", {})
        if name in tables:
            table: SDHDFTable = tables[name]
            return table
        msg = f"'{type(self).__name__}' has no table '{name}'"
        raise AttributeError(msg)

    def __dir__(self) -> list[str]:
        return [*super().__dir__(), *self.tables]

    @property
    def version(self) -> str:
        """SDHDF definition version of the file."""
        return self.version_info.version

    @property
    def telescope(self) -> str | None:
        return self._primary_header_value("TELESCOPE")

    @property
    def receiver(self) -> str | None:
        return self._primary_header_value("RECEIVER")

    @property
    def diode_duty_cycle(self) -> float:
        """Fraction of time the noise diode is on.

        Read from ``CAL_DUTY_CYCLE`` in the instrument configuration, or 0.5
        when the file does not record it.
        """
        for name in ("calibrator_instrument_configuration", "instrument_configuration"):
            table = self.tables.get(name)
            try:
                fraction = float(table.get("CAL_DUTY_CYCLE")) if table else np.nan
            except (TypeError, ValueError):
                fraction = np.nan
            if 0 < fraction < 1:
                return fraction
        logger.info("The file does not record the diode duty cycle; assuming 0.5")
        return 0.5

    def _primary_header_value(self, column: str) -> str | None:
        primary_header = self.tables.get("primary_header")
        value = primary_header.get(column) if primary_header is not None else None
        return None if value is None else str(value)

    def with_history(
        self, process: str, description: str, arguments: dict[str, Any]
    ) -> MetaData:
        """Copy of the metadata with a row added to the history table."""
        row = history.generate_history_row(process, description, arguments)
        table = SDHDFTable(
            history.append(self.tables["history"].table, row),
            name="history",
            attrs=self.tables["history"].attrs,
            units=self.tables["history"].units,
        )
        return replace(self, tables={**self.tables, "history": table})

    def print_tables(self, kinds: dict[str, tuple[str, ...]]) -> None:
        for kind in kinds:
            if kind in self.tables:
                print(kind)  # noqa: T201
                print(self.tables[kind].table.to_string())  # noqa: T201

    def print_obs_metadata(self) -> None:
        """Print the observation metadata tables."""
        self.print_tables(definition().file_tables)

    def print_obs_config(self) -> None:
        """Print the observation configuration tables."""
        self.print_tables(definition().configuration_tables)


@dataclass(repr=False)
class SubBand:
    """An SDHDF band of one beam.

    Attributes:
        label (str): Band label (e.g. ``"band_SB0"``).
        beam_label (str): Label of the parent beam.
        astronomy_dataset (xr.Dataset): Astronomy data, flags and weights.
        calibrator_dataset (xr.Dataset | None): Noise diode data, if recorded.
        band_parameters (dict): This band's row of ``band_parameters``.
        calibrator_band_parameters (dict): This band's row of
            ``calibrator_band_parameters``.
    """

    label: str
    beam_label: str
    astronomy_dataset: xr.Dataset
    calibrator_dataset: xr.Dataset | None = None
    band_parameters: dict[str, Any] = field(default_factory=dict)
    calibrator_band_parameters: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(
        cls,
        h5: h5py.File,
        beam_label: str,
        label: str,
        band_parameters: dict[str, Any],
        calibrator_band_parameters: dict[str, Any],
    ) -> SubBand:
        """Read one band of an open SDHDF file, lazily."""
        astronomy, calibrator = read_band(
            h5,
            beam_label,
            label,
            band_row=band_parameters,
            calibrator_band_row=calibrator_band_parameters,
        )
        return cls(
            label=label,
            beam_label=beam_label,
            astronomy_dataset=astronomy,
            calibrator_dataset=calibrator,
            band_parameters=band_parameters,
            calibrator_band_parameters=calibrator_band_parameters,
        )

    def __repr__(self) -> str:
        sizes = dict(self.astronomy_dataset["data"].sizes)
        return f"SubBand(label={self.label!r}, beam={self.beam_label!r}, sizes={sizes})"

    def apply(
        self, func: Callable[..., xr.Dataset], calibrator: bool = True, **kwargs: Any
    ) -> SubBand:
        """Apply a Dataset function to the astronomy (and calibrator) data."""
        calibrator_dataset = self.calibrator_dataset
        if calibrator and calibrator_dataset is not None:
            calibrator_dataset = func(calibrator_dataset, **kwargs)
        return replace(
            self,
            astronomy_dataset=func(self.astronomy_dataset, **kwargs),
            calibrator_dataset=calibrator_dataset,
        )

    def plot_waterfall(
        self,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes | None:
        """Waterfall plot of the data

        Args:
            polarisation (int | str, optional): Polarisation index or label.
                Defaults to 0.
            flag (bool, optional): Blank flagged data. Defaults to False.

        Returns:
            Axes | None: The plot axes, or None for a single integration.
        """
        ds = _select_polarisation(self.astronomy_dataset, polarisation).isel(bin=0)
        if ds.sizes["time"] == 1:
            logger.warning("Cannot create a waterfall plot with a single integration!")
            return None
        data = ds["data"].where(~ds["flags"]) if flag else ds["data"]
        data.plot(x="frequency", **plot_kwargs)
        ax = plt.gca()
        ax.set_title(f"Waterfall Plot (flagged = {flag!s})", fontsize=10)
        return ax

    def plot_spectrum(
        self,
        time: int = 0,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes:
        """Plot a single spectrum

        Args:
            time (int, optional): Integration index. Defaults to 0.
            polarisation (int | str, optional): Polarisation index or label.
            flag (bool, optional): Blank flagged data. Defaults to False.

        Returns:
            Axes: The plot axes.
        """
        ds = _select_polarisation(
            self.astronomy_dataset.isel(time=time), polarisation
        ).isel(bin=0)
        data = ds["data"].where(~ds["flags"]) if flag else ds["data"]
        plot_kwargs.setdefault("x", "frequency")
        data.plot(**plot_kwargs)
        ax = plt.gca()
        ax.set_title(f"Spectrum (flagged = {flag!s})", fontsize=10)
        return ax

    def flag_persistent_rfi(
        self,
        rfi: pd.DataFrame,
        telescope: str | None = None,
        receiver: str | None = None,
    ) -> SubBand:
        """Flag persistent RFI (see :func:`sdhdf.flagging.flag_persistent_rfi`)."""
        return self.apply(
            flagging.flag_persistent_rfi,
            rfi=rfi,
            telescope=telescope,
            receiver=receiver,
        )

    def flag_outliers(
        self, sigma: float = 3, width: int | Quantity = 8 * u.MHz
    ) -> SubBand:
        """Flag outliers by windowed sigma clipping of each spectrum.

        See :func:`sdhdf.flagging.flag_sigma_clip`.
        """
        return self.apply(
            flagging.flag_sigma_clip, calibrator=False, sigma=sigma, width=width
        )

    def flag_aoflagger(self, strategy: str | Path | None = None) -> SubBand:
        """Flag RFI with AOFlagger (see :func:`sdhdf.flagging.flag_aoflagger`).

        The noise diode data are too coarse for AOFlagger. Each of their
        samples that overlaps a newly flagged sample is flagged too, and so
        are channels with steady RFI
        (:func:`sdhdf.flagging.flag_noisy_diode_channels`).
        """
        astronomy = flagging.flag_aoflagger(self.astronomy_dataset, strategy=strategy)
        calibrator = self.calibrator_dataset
        if calibrator is not None:
            new = astronomy["flags"] & ~self.astronomy_dataset["flags"]
            calibrator = flagging.transfer_flags(new, calibrator)
            calibrator = flagging.flag_noisy_diode_channels(calibrator)
        return replace(self, astronomy_dataset=astronomy, calibrator_dataset=calibrator)

    def average(
        self,
        time: int | Quantity | None = None,
        frequency: int | Quantity | None = None,
        method: str = "mean",
    ) -> SubBand:
        """Weighted average in time and/or frequency (see :func:`sdhdf.averaging.average`).

        The calibrator data are averaged in time only, since their frequency
        resolution is independent of the astronomy data.
        """
        calibrator_dataset = self.calibrator_dataset
        if calibrator_dataset is not None and time is not None:
            try:
                calibrator_dataset = averaging.average(
                    calibrator_dataset, time=time, method=method
                )
            except ValueError as e:
                logger.warning(f"Calibrator data of {self.label} not averaged: {e}")
        return replace(
            self,
            astronomy_dataset=averaging.average(
                self.astronomy_dataset, time=time, frequency=frequency, method=method
            ),
            calibrator_dataset=calibrator_dataset,
        )

    def calibrate(
        self,
        solution: xr.Dataset,
        unit: str = "Jy",
        duty_cycle: float = 0.5,
        diode: bool | None = None,
    ) -> SubBand:
        """Flux calibrate the astronomy data.

        See :func:`sdhdf.calibration.apply_flux_calibration`. The band's own
        calibrator data, if recorded, tracks the gain. The calibrator data
        are left in counts.

        Args:
            solution (xr.Dataset): Result of
                :func:`sdhdf.calibration.measure_noise_diode_flux` for this band.
            unit (str, optional): ``"Jy"``, or ``"K"`` for main-beam
                brightness temperature. Defaults to "Jy".
            duty_cycle (float, optional): Fraction of time the diode is on.
                Defaults to 0.5.
            diode (bool, optional): Override whether the diode was on. None
                (the default) detects it from the calibrator data; use False
                for files whose calibration metadata is wrong.

        Returns:
            SubBand: The calibrated band.
        """
        return replace(
            self,
            astronomy_dataset=calibration.apply_flux_calibration(
                self.astronomy_dataset,
                solution,
                calibrator=self.calibrator_dataset,
                unit=unit,
                duty_cycle=duty_cycle,
                diode=diode,
            ),
        )

    def to_stokes(
        self,
        solution: xr.Dataset,
        feed_angle: Quantity = 45 * u.deg,
        diode: bool | None = None,
        leakage: xr.DataArray | None = None,
        angle_offset: Quantity | None = None,
    ) -> SubBand:
        """Convert flux-calibrated data to IAU Stokes I, Q, U and V.

        See :func:`sdhdf.polarisation.convert_to_stokes`. The phase between
        the receptors comes from the band's own diode signal, or from the
        diode at calibration when the diode was off.

        Args:
            solution (xr.Dataset): Flux solution with the diode ``counts``,
                e.g. from :func:`sdhdf.calibration.add_noise_diode`.
            feed_angle (Quantity, optional): Position angle of receptor A from
                the vertical. Defaults to 45 deg.
            diode (bool, optional): Override whether the diode was on.
            leakage (xr.DataArray, optional): Instrumental polarisation from
                :func:`sdhdf.polarisation.measure_leakage`. Defaults to the
                solution's ``leakage``, if any.
            angle_offset (Quantity, optional): Polarisation angle error to
                remove, e.g. the median ``offset`` from
                :func:`sdhdf.polarisation.measure_angle_offsets`. Defaults to
                the solution's ``angle_offset``, or 0 deg.

        Returns:
            SubBand: The band in Stokes parameters.
        """
        counts = calibration.select_diode_counts(
            self.calibrator_dataset, solution, diode
        )
        if counts is None:
            counts = solution["counts"]
        if leakage is None and "leakage" in solution:
            leakage = solution["leakage"].rename(stokes="polarisation")
        if angle_offset is None:
            angle_offset = solution.attrs.get("angle_offset", 0.0) * u.deg
        ds = self.astronomy_dataset
        phase = polarisation.measure_xy_phase(counts, ds["frequency"])
        return replace(
            self,
            astronomy_dataset=polarisation.convert_to_stokes(
                ds, phase, Quantity(feed_angle - angle_offset), leakage
            ),
        )

    def remove_faraday_rotation(self, rotation_measure: xr.DataArray) -> SubBand:
        """Derotate Stokes Q and U. See :func:`sdhdf.polarisation.remove_faraday_rotation`."""
        rm = rotation_measure
        if "time" in rm.dims:
            rm = rm.interp(time=self.astronomy_dataset["time"])
        return replace(
            self,
            astronomy_dataset=polarisation.remove_faraday_rotation(
                self.astronomy_dataset, rm
            ),
        )


def _normalisation_factors(beams: list[Beam]) -> set[float]:
    """Numeric NORMALISATION_FACTOR values of all data arrays (0.0 means unset)."""
    factors = set()
    for sb in (sb for beam in beams for sb in beam.subbands):
        for ds in (sb.astronomy_dataset, sb.calibrator_dataset):
            for arr in ds.data_vars.values() if ds is not None else ():
                with suppress(KeyError, TypeError, ValueError):
                    factors.add(float(arr.attrs["NORMALISATION_FACTOR"]))
    return factors


def _select_polarisation(ds: xr.Dataset, polarisation: int | str) -> xr.Dataset:
    if isinstance(polarisation, str):
        return ds.sel(polarisation=polarisation)
    return ds.isel(polarisation=polarisation)


@dataclass(repr=False)
class Beam:
    """An SDHDF beam.

    Attributes:
        label (str): The beam label.
        subbands (list[SubBand]): The bands of this beam.
        band_parameters (SDHDFTable | None): Band parameters table.
        calibrator_band_parameters (SDHDFTable | None): Calibrator band
            parameters table.
    """

    label: str
    subbands: list[SubBand]
    band_parameters: SDHDFTable | None = None
    calibrator_band_parameters: SDHDFTable | None = None

    @classmethod
    def from_file(cls, h5: h5py.File, label: str) -> Beam:
        """Read one beam of an open SDHDF file, lazily."""
        tables = _read_tables(
            find_group(h5[label], "metadata"), definition().beam_tables
        )
        band_parameters = tables.get("band_parameters")
        calibrator_band_parameters = tables.get("calibrator_band_parameters")
        subbands = [
            SubBand.from_file(
                h5,
                beam_label=label,
                label=band,
                band_parameters=table_row(band_parameters, band),
                calibrator_band_parameters=table_row(calibrator_band_parameters, band),
            )
            for band in _ordered_band_labels(h5[label], band_parameters)
        ]
        return cls(
            label=label,
            subbands=subbands,
            band_parameters=band_parameters,
            calibrator_band_parameters=calibrator_band_parameters,
        )

    def __repr__(self) -> str:
        return (
            f"Beam(label={self.label!r}, subbands={[sb.label for sb in self.subbands]})"
        )

    def __getattr__(self, name: str) -> SubBand:
        for sb in self.__dict__.get("subbands", []):
            if sb.label == name:
                subband: SubBand = sb
                return subband
        msg = f"'{type(self).__name__}' has no attribute '{name}'"
        raise AttributeError(msg)

    def __getitem__(self, key: int | str) -> SubBand:
        if isinstance(key, int):
            return self.subbands[key]
        return self.__getattr__(key)

    def plot_waterfall(
        self,
        subband: int | str,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes | None:
        return self[subband].plot_waterfall(
            polarisation=polarisation, flag=flag, **plot_kwargs
        )

    def plot_spectrum(
        self,
        subband: int | str,
        time: int = 0,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes:
        return self[subband].plot_spectrum(
            time=time, polarisation=polarisation, flag=flag, **plot_kwargs
        )

    def plot_wide(
        self,
        time: int = 0,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes:
        """Plot spectra from all bands on one axis."""
        ax = plot_kwargs.pop("ax", None) or plt.subplots()[1]
        for sb in self.subbands:
            sb.plot_spectrum(
                time=time,
                polarisation=polarisation,
                flag=flag,
                ax=ax,
                label=sb.label,
                **plot_kwargs,
            )
        ax.legend()
        ax.set_title(f"Wide-band Spectrum (flagged = {flag!s})", fontsize=10)
        return ax


def _ordered_band_labels(
    beam: h5py.Group, band_parameters: SDHDFTable | None
) -> list[str]:
    """Band labels in band_parameters order, then any others found in the file."""
    in_file = band_labels(beam)
    ordered: list[str] = []
    if band_parameters is not None and "LABEL" in band_parameters.columns:
        ordered = [b for b in band_parameters["LABEL"] if b in in_file]
    return ordered + [b for b in in_file if b not in ordered]


@dataclass(repr=False)
class SDHDF:
    """An SDHDF file, of any definition version.

    Use :meth:`from_file` to read a file. Files of every version are read into
    the same SDHDF 4.0 representation. Processing methods return a new SDHDF
    and leave the original unchanged.

    Attributes:
        metadata (MetaData): File-level metadata.
        beams (list[Beam]): The beams in the file.
        filename (Path | None): The file the data were read from, if any.
    """

    metadata: MetaData
    beams: list[Beam]
    filename: Path | None = None

    @classmethod
    def from_file(
        cls, filename: str | Path, in_memory: bool = False, progress: bool = True
    ) -> SDHDF:
        """Read an SDHDF file of any version.

        Args:
            filename (str | Path): Path to the SDHDF file.
            in_memory (bool, optional): Load the data into memory. Defaults to
                False, reading data only when needed.
            progress (bool, optional): Show a progress bar when loading into
                memory. Defaults to True.

        Returns:
            SDHDF: The file contents.
        """
        filename = Path(filename)
        with h5py.File(filename, "r") as h5:
            metadata = MetaData.from_file(h5)
            beams = [Beam.from_file(h5, label) for label in beam_labels(h5)]
        logger.info(f"Read '{filename.name}' (SDHDF {metadata.version})")
        factors = _normalisation_factors(beams) - {0.0, 1.0}
        if factors:
            logger.warning(
                f"'{filename.name}' has NORMALISATION_FACTOR {sorted(factors)}. The "
                "SDHDF definition describes a normalisation already applied, so the "
                "data are left as they are."
            )
        sdhdf = cls(metadata=metadata, beams=beams, filename=filename)
        return sdhdf.load(progress=progress) if in_memory else sdhdf

    def __repr__(self) -> str:
        return (
            f"SDHDF(filename={str(self.filename)!r}, version={self.metadata.version!r}, "
            f"beams={[b.label for b in self.beams]})"
        )

    def __getattr__(self, name: str) -> Beam:
        for beam in self.__dict__.get("beams", []):
            if beam.label == name:
                found: Beam = beam
                return found
        msg = f"'{type(self).__name__}' has no attribute '{name}'"
        raise AttributeError(msg)

    def __getitem__(self, key: int | str) -> Beam:
        if isinstance(key, int):
            return self.beams[key]
        return self.__getattr__(key)

    @property
    def subbands(self) -> list[SubBand]:
        """All bands of all beams."""
        return [sb for beam in self.beams for sb in beam.subbands]

    @property
    def history(self) -> pd.DataFrame:
        return self.metadata.history.table

    def find_band_covering(self, band: SubBand) -> SubBand:
        """The band of ``band``'s beam here that covers most of its channels.

        Args:
            band (SubBand): A band, usually of another file.

        Returns:
            SubBand: The matching band of this file.

        Raises:
            KeyError: If no band covers any of its channels.
        """
        candidates = self[band.beam_label].subbands
        index = calibration.find_covering(
            band.astronomy_dataset["frequency"],
            [sb.astronomy_dataset["frequency"] for sb in candidates],
            f"{band.beam_label}/{band.label}",
            f"'{self.filename.name}'" if self.filename else "the other file",
        )
        return candidates[index]

    def map_subbands(self, func: Callable[[SubBand], SubBand]) -> SDHDF:
        """Copy with ``func`` applied to every band of every beam."""
        beams = [
            replace(beam, subbands=[func(sb) for sb in beam.subbands])
            for beam in self.beams
        ]
        return replace(self, beams=beams)

    def with_history(
        self, process: str, description: str, arguments: dict[str, Any]
    ) -> SDHDF:
        """Copy with a row added to the history table."""
        return replace(
            self, metadata=self.metadata.with_history(process, description, arguments)
        )

    def measure_count_scale(self, duty_cycle: float | None = None) -> float:
        """Median over bands of the astronomy to calibrator count ratio.

        See :func:`sdhdf.calibration.measure_count_scale`.

        Args:
            duty_cycle (float, optional): Fraction of time the diode is on.
                Defaults to the file's (:attr:`MetaData.diode_duty_cycle`).

        Returns:
            float: The median ratio, or NaN if no band has calibrator data.
        """
        if duty_cycle is None:
            duty_cycle = self.metadata.diode_duty_cycle
        ratios = [
            calibration.measure_count_scale(
                sb.astronomy_dataset, sb.calibrator_dataset, duty_cycle
            )
            for sb in self.subbands
            if sb.calibrator_dataset is not None and "on" in sb.calibrator_dataset
        ]
        finite = [r for r in ratios if np.isfinite(r)]
        return float(np.median(finite)) if finite else float("nan")

    def check_pointing(self, location: EarthLocation | None = None) -> dict[str, float]:
        """Compare the recorded pointing angles with those from time and position.

        Warns when any differs by more than 0.5 deg
        (:func:`sdhdf.calibration.measure_pointing_errors`).

        Args:
            location (EarthLocation, optional): The telescope. Defaults to the
                site of the file's telescope.

        Returns:
            dict: Largest absolute difference in deg of each recorded angle.
        """
        if location is None:
            location = EarthLocation.of_site(self.metadata.telescope or "Parkes")
        worst: dict[str, float] = {}
        for beam in self.beams:
            ds = beam.subbands[0].astronomy_dataset
            if not {"RIGHT_ASCENSION", "DECLINATION"} <= set(ds.coords):
                continue
            errors = calibration.measure_pointing_errors(ds, location)
            for name, error in errors.items():
                largest = float(np.nanmax(np.abs(error.to_numpy())))
                worst[str(name)] = max(worst.get(str(name), 0.0), largest)
        off = [
            f"{name} by up to {value:.2g} deg"
            for name, value in worst.items()
            if value > 0.5
        ]
        if off:
            logger.warning(
                f"The recorded {', '.join(off)} differ from the values computed "
                "from time and position. Calibration uses the recorded values."
            )
        return worst

    def calibrate(
        self,
        solutions: Mapping[tuple[str, str], xr.Dataset],
        unit: str = "Jy",
        duty_cycle: float | None = None,
        diode: bool | None = None,
        location: EarthLocation | None = None,
    ) -> SDHDF:
        """Flux calibrate every band, recording the solutions in the history.

        See :meth:`SubBand.calibrate`.

        Args:
            solutions (Mapping): Solution for each (beam label, band label),
                e.g. from :func:`sdhdf.calibration.solve_flux_scales`. Each
                band uses the solution of its beam that covers most of its
                channels (:func:`sdhdf.calibration.select_solution`).
            unit (str, optional): ``"Jy"``, or ``"K"`` for main-beam
                brightness temperature. Defaults to "Jy".
            duty_cycle (float, optional): Fraction of time the diode is on.
                Defaults to the file's (:attr:`MetaData.diode_duty_cycle`).
            diode (bool, optional): Override whether the diode was on. None
                (the default) detects it from the calibrator data.
            location (EarthLocation, optional): The telescope, to check the
                recorded pointing (:meth:`check_pointing`). Defaults to the
                site of the file's telescope; if that is unknown, the check is
                skipped with a warning.

        Returns:
            SDHDF: The calibrated copy.

        Raises:
            KeyError: If no solution covers a band.
        """
        matched = {
            (sb.beam_label, sb.label): calibration.select_solution(solutions, sb)
            for sb in self.subbands
        }
        try:
            pointing = self.check_pointing(location)
        except (KeyError, ValueError, OSError) as error:
            # An unknown site, unreadable RA/DEC or no network for the site list
            logger.warning(f"Skipped the pointing check: {error}")
            pointing = {}
        if duty_cycle is None:
            duty_cycle = self.metadata.diode_duty_cycle
        count_scale = (
            float("nan") if diode is False else self.measure_count_scale(duty_cycle)
        )
        if abs(count_scale - 1) > 0.1:
            steps = list(
                dict.fromkeys(self.history.get("PROCESS", pd.Series()).astype(str))
            )
            logger.warning(
                f"Astronomy counts are {count_scale:.3g} times the calibrator counts "
                "(median over bands), where they should be equal. Calibration "
                "subtracts the diode, measured in calibrator counts, from the "
                "astronomy counts, so the result will be wrong. The file records "
                f"these processing steps: {', '.join(steps) or 'none'}."
            )
        calibrated = self.map_subbands(
            lambda sb: sb.calibrate(
                matched[(sb.beam_label, sb.label)],
                unit=unit,
                duty_cycle=duty_cycle,
                diode=diode,
            )
        )
        used = [solution.attrs for solution in matched.values()]
        curve_dates = {
            solution["relative_gain"].attrs.get("curve_date", "unknown")
            for solution in matched.values()
            if "relative_gain" in solution
        }
        transferred = sorted(
            {
                f"{a['transferred_to_mjd']:.5f}"
                for a in used
                if "transferred_to_mjd" in a
            }
        )
        return calibrated.with_history(
            "sdhdf.calibrate",
            "Flux calibrated to main-beam brightness temperature (K)"
            if unit == "K"
            else f"Flux calibrated to {unit}",
            {
                "unit": unit,
                "diode": str(diode),
                "duty_cycle": f"{duty_cycle:.4g}",
                "count_scale": f"{count_scale:.4g}",
                "pointing_error_deg": ", ".join(
                    f"{name}: {value:.2g}" for name, value in pointing.items()
                )
                or "not checked",
                "calibrator": ", ".join(sorted({a["calibrator"] for a in used})),
                "flux_reference": ", ".join(
                    sorted({a["flux_reference"] for a in used})
                ),
                "calibrator_mjd": ", ".join(
                    sorted({f"{a['scan_mjd']:.5f}" for a in used})
                ),
                "elevation_corrected": str(all("elevation" in a for a in used)),
                "gain_curves": ", ".join(sorted(curve_dates)) or "none",
                "transferred_to_mjd": ", ".join(transferred) or "none",
            },
        )

    def to_stokes(
        self,
        solutions: Mapping[tuple[str, str], xr.Dataset],
        feed_angle: Quantity = 45 * u.deg,
        diode: bool | None = None,
        leakage: xr.DataArray | None = None,
        angle_offset: Quantity | None = None,
    ) -> SDHDF:
        """Convert every flux-calibrated band to IAU Stokes parameters.

        See :meth:`SubBand.to_stokes`.

        Args:
            solutions (Mapping): Solution for each (beam label, band label),
                with the diode ``counts``, matched to bands as in
                :meth:`calibrate`.
            feed_angle (Quantity, optional): Position angle of receptor A from
                the vertical. Defaults to 45 deg.
            diode (bool, optional): Override whether the diode was on.
            leakage (xr.DataArray, optional): Instrumental polarisation over
                all bands, from
                :func:`sdhdf.polarisation.measure_leakage`. Defaults to the
                solutions' ``leakage``, if any.
            angle_offset (Quantity, optional): Polarisation angle error to
                remove. Defaults to the solutions' ``angle_offset``, or 0 deg.

        Returns:
            SDHDF: The copy in Stokes parameters.
        """
        stokes = self.map_subbands(
            lambda sb: sb.to_stokes(
                calibration.select_solution(solutions, sb),
                feed_angle,
                diode,
                leakage,
                angle_offset,
            )
        )
        return stokes.with_history(
            "sdhdf.to_stokes",
            "Converted to IAU Stokes parameters",
            {
                "feed_angle": str(feed_angle.to(u.deg)),
                "diode": str(diode),
                "angle_offset": "from solutions"
                if angle_offset is None
                else str(angle_offset.to(u.deg)),
                "leakage": "from solutions"
                if leakage is None
                else str(leakage.attrs.get("source", "given")),
            },
        )

    def correct_ionosphere(
        self,
        location: EarthLocation | None = None,
        iono_model_name: str = "ionex",
        **iono_kwargs: Any,
    ) -> SDHDF:
        """Remove ionospheric Faraday rotation from Stokes data.

        The rotation measure is computed once per beam along the dish's line
        of sight (:func:`sdhdf.polarisation.compute_ionospheric_rotation_measure`).

        Args:
            location (EarthLocation, optional): The telescope. Defaults to
                the site of the file's telescope.
            iono_model_name (str, optional): spinifex ionospheric model.
                Defaults to "ionex".
            **iono_kwargs: Passed to spinifex, e.g. ``output_directory``.

        Returns:
            SDHDF: The corrected copy.
        """
        if location is None:
            location = EarthLocation.of_site(self.metadata.telescope or "Parkes")
        rms = {
            beam.label: polarisation.compute_ionospheric_rotation_measure(
                beam.subbands[0].astronomy_dataset,
                location,
                iono_model_name,
                **iono_kwargs,
            )
            for beam in self.beams
        }
        corrected = self.map_subbands(
            lambda sb: sb.remove_faraday_rotation(rms[sb.beam_label])
        )
        median = float(
            np.median(np.concatenate([rm.to_numpy() for rm in rms.values()]))
        )
        return corrected.with_history(
            "sdhdf.correct_ionosphere",
            "Removed ionospheric Faraday rotation",
            {
                "model": iono_model_name,
                "median_rotation_measure": f"{median:.3f} rad / m2",
                **{key: str(value) for key, value in iono_kwargs.items()},
            },
        )

    def load(self, progress: bool = True) -> SDHDF:
        """Copy with all data loaded into memory.

        Args:
            progress (bool, optional): Show a progress bar. Defaults to True.

        Returns:
            SDHDF: The loaded copy.
        """
        datasets = [
            ds
            for sb in self.subbands
            for ds in (sb.astronomy_dataset, sb.calibrator_dataset)
            if ds is not None
        ]
        with ProgressBar() if progress else nullcontext():
            loaded = iter(dask.compute(*datasets))

        def load_subband(sb: SubBand) -> SubBand:
            astronomy = next(loaded)
            calibrator = next(loaded) if sb.calibrator_dataset is not None else None
            return replace(
                sb, astronomy_dataset=astronomy, calibrator_dataset=calibrator
            )

        return self.map_subbands(load_subband)

    def plot_waterfall(
        self,
        beam: int | str,
        subband: int | str,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes | None:
        """Waterfall plot of one band."""
        return self[beam].plot_waterfall(
            subband=subband, polarisation=polarisation, flag=flag, **plot_kwargs
        )

    def plot_spectrum(
        self,
        beam: int | str,
        subband: int | str,
        time: int = 0,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes:
        """Plot a single spectrum of one band."""
        return self[beam].plot_spectrum(
            subband=subband,
            time=time,
            polarisation=polarisation,
            flag=flag,
            **plot_kwargs,
        )

    def plot_wide(
        self,
        beam: int | str,
        time: int = 0,
        polarisation: int | str = 0,
        flag: bool = False,
        **plot_kwargs: Any,
    ) -> Axes:
        """Plot spectra from all bands of a beam."""
        return self[beam].plot_wide(
            time=time, polarisation=polarisation, flag=flag, **plot_kwargs
        )

    def print_obs_metadata(self) -> None:
        self.metadata.print_obs_metadata()

    def print_obs_config(self) -> None:
        self.metadata.print_obs_config()

    def flag_persistent_rfi(self, rfi: pd.DataFrame | None = None) -> SDHDF:
        """Flag persistent RFI in all bands.

        Args:
            rfi (pd.DataFrame, optional): RFI table. Defaults to the bundled
                table for the file's telescope.

        Returns:
            SDHDF: Flagged copy.
        """
        telescope = self.metadata.telescope
        if telescope is None:
            logger.warning("No telescope recorded in file; assuming Parkes.")
            telescope = "Parkes"
        if rfi is None:
            rfi = flagging.get_persistent_rfi(telescope=telescope)
        receiver = self.metadata.receiver
        flagged = self.map_subbands(
            lambda sb: sb.flag_persistent_rfi(
                rfi, telescope=telescope, receiver=receiver
            )
        )
        return flagged.with_history(
            "sdhdf.flag_persistent_rfi",
            "Flagged persistent RFI",
            {"telescope": telescope, "receiver": receiver, "n_entries": len(rfi)},
        )

    def auto_flag_rfi(
        self,
        sigma: float = 3,
        width: int | Quantity = 8 * u.MHz,
        flag_persistent: bool = True,
    ) -> SDHDF:
        """Automatic flagging: persistent RFI, then windowed sigma clipping.

        Args:
            sigma (float, optional): Clipping threshold. Defaults to 3.
            width (int | Quantity, optional): Window width, as a number of
                channels or a frequency width (see
                :func:`sdhdf.flagging.flag_sigma_clip`). Defaults to 8 MHz.
            flag_persistent (bool, optional): Flag persistent RFI first.

        Returns:
            SDHDF: Flagged copy.
        """
        sdhdf = self.flag_persistent_rfi() if flag_persistent else self
        skipped = [
            f"{sb.beam_label}/{sb.label}"
            for sb in sdhdf.subbands
            if flagging.sigma_clip_window(sb.astronomy_dataset, width) is None
        ]
        flagged = sdhdf.map_subbands(
            lambda sb: sb.flag_outliers(sigma=sigma, width=width)
        )
        if len(skipped) == len(sdhdf.subbands):
            description = "Skipped sigma clipping: too few channels per window"
        elif skipped:
            description = (
                "Flagged outliers by windowed sigma clipping, except in "
                f"{', '.join(skipped)} (too few channels per window)"
            )
        else:
            description = "Flagged outliers by windowed sigma clipping"
        return flagged.with_history(
            "sdhdf.auto_flag_rfi", description, {"sigma": sigma, "width": str(width)}
        )

    def flag_aoflagger(
        self, strategy: str | Path | None = None, flag_persistent: bool = True
    ) -> SDHDF:
        """Flag RFI with AOFlagger after removing the sky and the bandpass.

        Flag at native resolution, before averaging. The noise diode data are
        flagged where they overlap the new flags and in channels with steady
        RFI. Needs AOFlagger
        (``pip install sdhdf[aoflagger]``, Linux x86_64 only).

        Args:
            strategy (str | Path, optional): AOFlagger Lua strategy file.
                Defaults to the bundled strategy (see
                :func:`sdhdf.flagging.flag_aoflagger`).
            flag_persistent (bool, optional): Flag persistent RFI first.

        Returns:
            SDHDF: Flagged copy.
        """
        sdhdf = self.flag_persistent_rfi() if flag_persistent else self
        flagged = sdhdf.map_subbands(lambda sb: sb.flag_aoflagger(strategy=strategy))
        return flagged.with_history(
            "sdhdf.flag_aoflagger",
            "Flagged RFI with AOFlagger after removing the sky",
            {"strategy": "bundled" if strategy is None else str(strategy)},
        )

    def average(
        self,
        time: int | Quantity | None = None,
        frequency: int | Quantity | None = None,
        method: str = "mean",
    ) -> SDHDF:
        """Weighted average of all bands in time and/or frequency.

        Args:
            time (int | Quantity, optional): Number of integrations to average,
                or the integration time to average to (e.g. ``10 * u.s``).
            frequency (int | Quantity, optional): Number of channels to
                average, or the channel width to average to (e.g.
                ``0.5 * u.MHz``).
            method (str, optional): "mean" (weighted) or "median".

        Returns:
            SDHDF: Averaged copy.
        """
        averaged = self.map_subbands(
            lambda sb: sb.average(time=time, frequency=frequency, method=method)
        )
        return averaged.with_history(
            "sdhdf.average",
            "Weighted average in time and/or frequency",
            {"time": str(time), "frequency": str(frequency), "method": method},
        )

    def decimate(
        self, bins: int | Quantity, axis: str = "frequency", use_median: bool = False
    ) -> SDHDF:
        """Average along one axis. Prefer :meth:`average`.

        Args:
            bins (int | Quantity): The number of samples to average, or the
                width to average to.
            axis (str, optional): "frequency" or "time". Defaults to "frequency".
            use_median (bool, optional): Use the median. Defaults to False.

        Returns:
            SDHDF: Averaged copy.

        Raises:
            TypeError: If ``bins`` is a plain float.
        """
        return self.average(**{axis: bins}, method="median" if use_median else "mean")

    def write(
        self, filename: str | Path, overwrite: bool = False, progress: bool = True
    ) -> None:
        """Write to a new file in the latest SDHDF format (4.0).

        Args:
            filename (str | Path): Output file.
            overwrite (bool, optional): Overwrite an existing file.
            progress (bool, optional): Show a progress bar. Defaults to True.
        """
        from sdhdf.writer import write_sdhdf  # noqa: PLC0415

        write_sdhdf(self, filename, overwrite=overwrite, progress=progress)


def upgrade(src: str | Path, dst: str | Path, overwrite: bool = False) -> None:
    """Convert an SDHDF file of any version to the latest version (4.0).

    Reading and writing any file also upgrades it; this adds a history row
    recording the conversion.

    Args:
        src (str | Path): Input file.
        dst (str | Path): Output file.
        overwrite (bool, optional): Overwrite ``dst`` if it exists.
    """
    sdhdf = SDHDF.from_file(src)
    sdhdf.with_history(
        "sdhdf.upgrade",
        f"Converted from SDHDF {sdhdf.metadata.version} to {definition().latest_version}",
        {"src": str(src), "dst": str(dst)},
    ).write(dst, overwrite=overwrite)
