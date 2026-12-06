"""Flux calibration from cross scans of calibrators and a switched noise diode.

A cross scan (two arms through a calibrator with a known flux density) gives
Jy per count, valid while the gain stays the same. :func:`measure_system_power` finds
where the gain changed, and :func:`transfer_flux_scale` carries the scale
across those steps. The noise diode's on - off signal, measured with the same
gain, expresses the diode in Jy, so observations with the diode on track
their own gain. Data are corrected for the dish gain at each elevation.
"""

from __future__ import annotations

import itertools
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np
import pandas as pd
import xarray as xr
from astropy.coordinates import (
    TETE,
    AltAz,
    Angle,
    EarthLocation,
    IllegalSecondWarning,
    SkyCoord,
)
from astropy.time import Time
from astropy.units import Quantity
from numpy.typing import NDArray
from scipy.optimize import curve_fit

from sdhdf import averaging
from sdhdf.attributes import angle_in_degrees, parse_unit
from sdhdf.logger import logger
from sdhdf.skymodel import SkyModel, Source

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

if TYPE_CHECKING:
    from sdhdf.sdhdf import SDHDF, SubBand


def _gaussian(
    x: NDArray[np.float64], fwhm: NDArray[np.float64] | float
) -> NDArray[np.float64]:
    result: NDArray[np.float64] = np.exp(-4 * np.log(2) * (x / fwhm) ** 2)
    return result


def _gaussian_with_baseline(
    x: NDArray[np.float64],
    amplitude: float,
    centre: float,
    fwhm: float,
    offset: float,
    slope: float,
) -> NDArray[np.float64]:
    return amplitude * _gaussian(x - centre, fwhm) + offset + slope * x


def _frequency_unit(ds: xr.Dataset | xr.DataArray) -> u.UnitBase:
    return parse_unit(ds["frequency"].attrs.get("units"), "MHz")


def _pointing(ds: xr.Dataset) -> SkyCoord:
    with warnings.catch_warnings():
        # Some files round seconds up to 60, which astropy carries into the minute
        warnings.simplefilter("ignore", IllegalSecondWarning)
        return SkyCoord(
            ds["RIGHT_ASCENSION"].to_numpy().astype(str),
            ds["DECLINATION"].to_numpy().astype(str),
            unit=(u.hourangle, u.deg),
        )


def measure_pointing_errors(
    astronomy: xr.Dataset, location: EarthLocation
) -> xr.Dataset:
    """Recorded pointing angles minus those computed from time and position.

    The parallactic angle, azimuth and elevation are computed from each
    integration's time, ``RIGHT_ASCENSION`` and ``DECLINATION``. The azimuth
    difference is scaled by cos(elevation), giving the offset on the sky,
    which stays meaningful near the zenith.

    Args:
        astronomy (xr.Dataset): Dataset with ``RIGHT_ASCENSION`` and
            ``DECLINATION`` coordinates, and time in MJD.
        location (EarthLocation): The telescope.

    Returns:
        xr.Dataset: Difference in deg (time) for each of
        ``PARALLACTIC_ANGLE``, ``AZIMUTH_ANGLE`` and ``ELEVATION_ANGLE`` that
        the data record.
    """
    times = Time(astronomy["time"].to_numpy(), format="mjd", scale="utc")
    position = _pointing(astronomy)
    altaz = position.transform_to(AltAz(obstime=times, location=location))
    apparent = position.transform_to(TETE(obstime=times, location=location))
    hour_angle = times.sidereal_time("apparent", longitude=location.lon) - apparent.ra
    parallactic = np.arctan2(
        np.sin(hour_angle),
        np.tan(location.lat) * np.cos(apparent.dec)
        - np.sin(apparent.dec) * np.cos(hour_angle),
    )
    computed = {
        "PARALLACTIC_ANGLE": parallactic,
        "AZIMUTH_ANGLE": altaz.az,
        "ELEVATION_ANGLE": altaz.alt,
    }
    errors = {}
    for name, value in computed.items():
        if name not in astronomy.coords:
            continue
        recorded = astronomy[name].to_numpy().astype(float) * parse_unit(
            astronomy[name].attrs.get("units"), "deg"
        )
        difference = Angle(recorded - value).wrap_at(180 * u.deg)
        if name == "AZIMUTH_ANGLE":
            difference = difference * np.cos(altaz.alt)
        errors[name] = ("time", difference.to_value(u.deg), {"units": "deg"})
    return xr.Dataset(errors, coords={"time": astronomy["time"].to_numpy()})


def find_scanned_source(
    scan: SDHDF, sky: SkyModel | None = None, radius: Quantity = 1 * u.deg
) -> Source:
    """Find the sky model source nearest the middle of a scan.

    Args:
        scan (SDHDF): The scan, e.g. one arm of a cross scan.
        sky (SkyModel, optional): Sources to search. Defaults to the built-in
            calibrators.
        radius (Quantity, optional): Search radius. Defaults to 1 deg.

    Returns:
        Source: The nearest source.
    """
    pointing = _pointing(scan.beams[0].subbands[0].astronomy_dataset)
    middle = pointing[len(pointing) // 2]
    source = (SkyModel.builtin() if sky is None else sky).nearest(middle, radius)
    if source is None:
        msg = f"No sky model source within {radius} of {middle.to_string('hmsdms')}"
        raise ValueError(msg)
    return source


def compute_scan_offsets(
    ds: xr.Dataset, position: SkyCoord
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Offsets of each integration from ``position``, along and across the scan.

    Args:
        ds (xr.Dataset): Band dataset with ``RIGHT_ASCENSION`` and
            ``DECLINATION`` coordinates.
        position (SkyCoord): Source position.

    Returns:
        tuple: Offsets along and across the scan (arcmin), and the scan
        direction as an (east, north) unit vector.
    """
    pointing = _pointing(ds)
    east, north = position.spherical_offsets_to(pointing)
    offsets = np.stack([east.to_value(u.arcmin), north.to_value(u.arcmin)], axis=-1)
    direction = offsets[-1] - offsets[0]
    direction /= np.hypot(*direction)
    normal = np.array([-direction[1], direction[0]])
    return offsets @ direction, offsets @ normal, direction


def _unflagged_weights(ds: xr.Dataset, dims: tuple[str, ...]) -> NDArray[np.float64]:
    weights = (ds["weights"] * ~ds["flags"]).astype(np.float64)
    shape = xr.ones_like(ds["data"].isel(bin=0, polarisation=0), dtype=np.float64)
    return np.asarray(
        (weights * shape).transpose(*dims).fillna(0).to_numpy(), dtype=np.float64
    )


def _unflagged_data(ds: xr.Dataset) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Data (polarisation, frequency, time), zero where flagged, and their weights."""
    data = np.asarray(
        ds["data"]
        .isel(bin=0)
        .transpose("polarisation", "frequency", "time")
        .to_numpy(),
        dtype=np.float64,
    )
    # Data that are not finite, e.g. where a flux scale is missing, count as flagged
    weights = _unflagged_weights(ds, ("frequency", "time"))
    weights = np.where(np.isfinite(data).all(axis=0), weights, 0)
    return np.where(weights > 0, data, 0), weights


def fit_beam_shape(
    bands: xr.Dataset | Sequence[xr.Dataset],
    position: SkyCoord,
    n_shape_bins: int = 16,
) -> xr.Dataset:
    """Fit the beam centre and width to one arm of a cross scan in frequency bins.

    A Gaussian plus a linear baseline is fitted to the total power (AA + BB)
    in ``n_shape_bins`` frequency bins of each band. Fitting all bands of an
    arm together lets :func:`fit_cross_scan` use one beam width curve across
    them.

    Args:
        bands (xr.Dataset | Sequence[xr.Dataset]): Astronomy dataset of one
            band of the arm, or of several.
        position (SkyCoord): Calibrator position.
        n_shape_bins (int, optional): Number of frequency bins per band.
            Defaults to 16.

    Returns:
        xr.Dataset: ``centre`` and ``fwhm`` (arcmin) of each bin that could
        be fitted, at its mean ``frequency`` (MHz).

    Raises:
        RuntimeError: If no bin could be fitted.
    """
    bin_frequency, bin_centre, bin_fwhm = [], [], []
    for ds in [bands] if isinstance(bands, xr.Dataset) else bands:
        along, _, _ = compute_scan_offsets(ds, position)
        data, weights = _unflagged_data(ds)
        polarisations = list(ds["polarisation"].to_numpy())
        total = data[polarisations.index("AA")] + data[polarisations.index("BB")]
        total = np.where(weights > 0, total, np.nan)
        frequency_mhz = (ds["frequency"].to_numpy() * _frequency_unit(ds)).to_value(
            u.MHz
        )
        half_length = np.ptp(along) / 2
        for channels in np.array_split(np.arange(frequency_mhz.size), n_shape_bins):
            # The median over channels keeps narrowband RFI out of the beam shape
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                profile = np.nanmedian(total[channels], axis=0)
            use = np.isfinite(profile)
            if use.sum() < 10:
                continue
            x, profile = along[use], profile[use]
            baseline = np.median(profile)
            p0 = [profile.max() - baseline, 0.0, half_length / 4, baseline, 0.0]
            bounds = (
                [0, -half_length / 2, 0, -np.inf, -np.inf],
                [np.inf, half_length / 2, half_length, np.inf, np.inf],
            )
            try:
                popt, _ = curve_fit(
                    _gaussian_with_baseline, x, profile, p0=p0, bounds=bounds
                )
            except (RuntimeError, ValueError):
                continue
            bin_frequency.append(frequency_mhz[channels].mean())
            bin_centre.append(popt[1])
            bin_fwhm.append(popt[2])
    if not bin_centre:
        msg = "Could not fit the beam in any frequency bin"
        raise RuntimeError(msg)
    order = np.argsort(bin_frequency)
    return xr.Dataset(
        {
            "centre": ("frequency", np.array(bin_centre)[order], {"units": "arcmin"}),
            "fwhm": ("frequency", np.array(bin_fwhm)[order], {"units": "arcmin"}),
        },
        coords={
            "frequency": (
                "frequency",
                np.array(bin_frequency)[order],
                {"units": "MHz"},
            )
        },
    )


def fit_cross_scan(
    ds: xr.Dataset,
    position: SkyCoord,
    n_shape_bins: int = 16,
    beam: xr.Dataset | None = None,
) -> xr.Dataset:
    """Fit a Gaussian beam plus a linear baseline to one arm of a cross scan.

    The beam centre is the median of the :func:`fit_beam_shape` bins. The
    beam scales roughly as 1 / frequency, so FWHM x frequency is smoothed
    with a running median across the bins, leaving out bins far from the
    rest, and interpolated to each channel.
    The amplitude and baseline of each channel and polarisation are then a
    weighted linear least-squares fit.

    Args:
        ds (xr.Dataset): Astronomy dataset of the scan.
        position (SkyCoord): Calibrator position.
        n_shape_bins (int, optional): See :func:`fit_beam_shape`. Defaults
            to 16.
        beam (xr.Dataset, optional): :func:`fit_beam_shape` result to use,
            e.g. of all bands of the arm. Defaults to fitting this band.

    Returns:
        xr.Dataset: ``amplitude``, ``amplitude_error`` and the off-source
        ``baseline`` at the source (polarisation, frequency) in the data's
        units, ``centre`` and ``fwhm`` (frequency) in arcmin. The scan
        geometry is kept in the attributes.
    """
    along, across, direction = compute_scan_offsets(ds, position)
    data, weights = _unflagged_data(ds)
    if beam is None:
        beam = fit_beam_shape(ds, position, n_shape_bins)
    frequency = np.asarray(ds["frequency"].to_numpy(), dtype=np.float64)
    frequency_mhz = (frequency * _frequency_unit(ds)).to_value(u.MHz)
    bin_frequency_mhz = beam["frequency"].to_numpy()
    bin_fwhm_frequency = beam["fwhm"].to_numpy() * bin_frequency_mhz
    # Bins far from the rest are failed fits, e.g. from RFI. The running median
    # over 9 bins keeps a few poor fits from moving the curve.
    deviation = np.abs(bin_fwhm_frequency - np.median(bin_fwhm_frequency))
    good = deviation <= 5 * np.median(deviation)
    bin_frequency_mhz, bin_fwhm_frequency = (
        bin_frequency_mhz[good],
        bin_fwhm_frequency[good],
    )
    fwhm_frequency = [
        np.median(bin_fwhm_frequency[max(k - 4, 0) : k + 5])
        for k in range(bin_fwhm_frequency.size)
    ]
    fwhm = np.interp(frequency_mhz, bin_frequency_mhz, fwhm_frequency) / frequency_mhz
    centre = np.full(frequency.size, float(beam["centre"].median()))

    # (frequency, time, 3) design matrix: beam, offset, slope
    design = np.stack(
        [
            _gaussian(along[None, :] - centre[:, None], fwhm[:, None]),
            np.ones((frequency.size, along.size)),
            np.broadcast_to(along, (frequency.size, along.size)),
        ],
        axis=-1,
    )
    normal_matrix = np.einsum("fti,ft,ftj->fij", design, weights, design)
    singular = np.linalg.cond(normal_matrix) > 1e12
    normal_matrix[singular] = np.eye(3)
    covariance = np.linalg.inv(normal_matrix)
    params = np.einsum("fij,ftj,ft,pft->pfi", covariance, design, weights, data)
    residual = data - np.einsum("fti,pfi->pft", design, params)
    n_good = (weights > 0).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = (weights * residual**2).sum(axis=-1) / (n_good - 3)
        amplitude_error = np.sqrt(scale * covariance[:, 0, 0])
    amplitude = np.where(singular | (n_good <= 3), np.nan, params[..., 0])
    baseline = params[..., 1] + params[..., 2] * centre

    dims = ("polarisation", "frequency")
    data_units = ds["data"].attrs.get("units")
    units = {"units": data_units} if data_units is not None else {}
    return xr.Dataset(
        {
            "amplitude": (dims, amplitude, units),
            "amplitude_error": (
                dims,
                amplitude_error,
                units,
            ),
            "baseline": (dims, baseline, units),
            "centre": ("frequency", centre, {"units": "arcmin"}),
            "fwhm": ("frequency", fwhm, {"units": "arcmin"}),
        },
        coords={
            "polarisation": ds["polarisation"].to_numpy(),
            "frequency": ("frequency", frequency, ds["frequency"].attrs),
        },
        attrs={
            "direction_east": direction[0],
            "direction_north": direction[1],
            "across": float(np.median(across)),
            "mjd": float(ds["time"].mean()),
        },
    )


def measure_cross_scan_peak(first: xr.Dataset, second: xr.Dataset) -> xr.Dataset:
    """Peak beam response from two arms of a cross scan.

    The two arms' beam centres locate the source. Each arm's amplitude is
    corrected for how far the arm passed from it, using the beam width
    measured by the other arm, and the two are averaged.

    Args:
        first (xr.Dataset): :func:`fit_cross_scan` result for one arm.
        second (xr.Dataset): The same for the other arm.

    Returns:
        xr.Dataset: ``peak``, ``peak_error`` and off-source ``baseline``
        (polarisation, frequency), ``beam_solid_angle`` (frequency, sr) and the source's ``offset_east``
        and ``offset_north`` from its catalogue position (frequency, arcmin).
    """
    second = second.interp(frequency=first["frequency"])
    directions = np.array(
        [
            [first.attrs["direction_east"], first.attrs["direction_north"]],
            [second.attrs["direction_east"], second.attrs["direction_north"]],
        ]
    )
    if abs(np.linalg.det(directions)) < 0.5:
        msg = "The two scan arms are too close to parallel"
        raise ValueError(msg)
    centres = np.stack(
        [first["centre"].to_numpy(), second["centre"].to_numpy()], axis=-1
    )
    source_offset = np.linalg.solve(directions, centres[..., None])[..., 0]

    peaks, variances = [], []
    for arm, other in ((first, second), (second, first)):
        normal = np.array([-arm.attrs["direction_north"], arm.attrs["direction_east"]])
        miss = source_offset @ normal - arm.attrs["across"]
        correction = 1 / _gaussian(miss, other["fwhm"].to_numpy())
        peaks.append(arm["amplitude"] * correction)
        variances.append((arm["amplitude_error"] * correction) ** 2)
    inverse_variance = 1 / variances[0] + 1 / variances[1]
    peak = (peaks[0] / variances[0] + peaks[1] / variances[1]) / inverse_variance
    peak = peak.fillna(0.5 * (peaks[0] + peaks[1]))

    solid_angle = (
        np.pi
        / (4 * np.log(2))
        * (first["fwhm"] * second["fwhm"]).to_numpy()
        * u.arcmin**2
    ).to_value(u.sr)
    return xr.Dataset(
        {
            "peak": peak.assign_attrs(first["amplitude"].attrs),
            "peak_error": ((1 / inverse_variance) ** 0.5).assign_attrs(
                first["amplitude"].attrs
            ),
            "baseline": 0.5 * (first["baseline"] + second["baseline"]),
            "beam_solid_angle": ("frequency", solid_angle, {"units": "sr"}),
            "offset_east": ("frequency", source_offset[:, 0], {"units": "arcmin"}),
            "offset_north": ("frequency", source_offset[:, 1], {"units": "arcmin"}),
        },
        attrs={"mjd": 0.5 * (first.attrs["mjd"] + second.attrs["mjd"])},
    )


def measure_count_scale(
    astronomy: xr.Dataset,
    calibrator: xr.Dataset,
    duty_cycle: float = 0.5,
    n_integrations: int = 8,
) -> float:
    """Ratio of astronomy to calibrator counts in the same channels and time.

    Both record the same signal, so the ratio is 1 when they share a count
    scale. Flux calibration subtracts the diode, measured in calibrator counts,
    from the astronomy counts, which needs that. The first ``n_integrations``
    of the calibrator data are compared with the astronomy integrations over
    the same time, on the coarser of the two channel grids, for AA and BB.

    Args:
        astronomy (xr.Dataset): Astronomy dataset, in counts.
        calibrator (xr.Dataset): Calibrator dataset of the same band.
        duty_cycle (float, optional): Fraction of time the diode is on.
            Defaults to 0.5.
        n_integrations (int, optional): Calibrator integrations to use.
            Defaults to 8.

    Returns:
        float: Median ratio over channels and AA and BB, or NaN if the two
        share no unflagged channels.
    """
    autos = [
        p
        for p in ("AA", "BB")
        if p in astronomy["polarisation"] and p in calibrator["polarisation"]
    ]
    if not autos:
        return float("nan")
    cal = calibrator.isel(time=slice(0, n_integrations))
    on, off = (cal[v].isel(bin=0).sel(polarisation=autos) for v in ("on", "off"))
    level = (off + duty_cycle * (on - off)).where(~cal["flags"]).median("time")

    times = cal["time"].to_numpy().astype(float)
    pad = np.ptp(times) / max(times.size - 1, 1) / 2
    astro_times = astronomy["time"].to_numpy().astype(float)
    inside = np.flatnonzero(
        (astro_times >= times.min() - pad) & (astro_times <= times.max() + pad)
    )
    if inside.size == 0:
        inside = np.array([np.argmin(np.abs(astro_times - times.mean()))])
    ast = astronomy.isel(time=inside)
    sky = ast["data"].isel(bin=0).sel(polarisation=autos).where(~ast["flags"])
    sky = sky.median("time")

    unit = _frequency_unit(astronomy)
    sky_frequency = sky["frequency"].to_numpy().astype(float)
    cal_frequency = (
        level["frequency"].to_numpy().astype(float) * _frequency_unit(calibrator)
    ).to_value(unit)
    with warnings.catch_warnings():
        # Fully flagged channels give NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        sky_values = sky.transpose("polarisation", "frequency").to_numpy()
        cal_values = level.transpose("polarisation", "frequency").to_numpy()
    if measure_channel_width(calibrator).to_value(unit) >= measure_channel_width(
        astronomy
    ).to_value(unit):
        ratio = _mean_in_channels(sky_values, sky_frequency, cal_frequency) / cal_values
    else:
        ratio = sky_values / _mean_in_channels(cal_values, cal_frequency, sky_frequency)
    if not np.isfinite(ratio).any():
        return float("nan")
    return float(np.nanmedian(ratio))


def _mean_in_channels(
    values: NDArray[np.float64],
    frequency: NDArray[np.float64],
    centres: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Mean of ``values`` (..., frequency) within each channel centred on ``centres``."""
    order = np.argsort(centres)
    ascending = centres[order]
    half = (ascending[1] - ascending[0]) / 2 if centres.size > 1 else np.inf
    edges = np.concatenate(
        [
            [ascending[0] - half],
            (ascending[1:] + ascending[:-1]) / 2,
            [ascending[-1] + half],
        ]
    )
    out = np.full((*values.shape[:-1], centres.size), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # channels with no data
        for i, (low, high) in enumerate(itertools.pairwise(edges)):
            inside = (frequency >= low) & (frequency < high)
            if inside.any():
                out[..., order[i]] = np.nanmean(values[..., inside], axis=-1)
    return out


def measure_noise_diode_counts(calibrator: xr.Dataset) -> xr.DataArray:
    """Time-averaged noise diode signal (on - off) of each polarisation and channel.

    Args:
        calibrator (xr.Dataset): Calibrator dataset with ``on`` and ``off``.

    Returns:
        xr.DataArray: Weighted mean of on - off (polarisation, frequency).
    """
    weights = (calibrator["weights"] * ~calibrator["flags"]).astype(np.float64)
    difference = (calibrator["on"] - calibrator["off"]).isel(bin=0)
    weights = weights.broadcast_like(difference)
    counts = (difference * weights).sum("time") / weights.sum("time")
    return (
        counts.transpose("polarisation", "frequency")
        .compute()
        .assign_attrs(calibrator["on"].attrs)
    )


def measure_diode_signal(calibrator: xr.Dataset) -> pd.DataFrame:
    """Typical noise diode signal of an observation, measured from the data.

    Metadata about the diode can be wrong, so its state is read from the
    difference between the on and off bins.

    Args:
        calibrator (xr.Dataset): Calibrator dataset with ``on`` and ``off``.

    Returns:
        pd.DataFrame: For AA and BB, the median over channels of the diode
        ``counts`` (on - off), and that signal as a ``fraction`` of the off
        power.
    """
    counts = measure_noise_diode_counts(calibrator).sel(polarisation=["AA", "BB"])
    off = calibrator["off"].isel(bin=0).sel(polarisation=["AA", "BB"])
    off = off.where(~calibrator["flags"]).median("time").compute()
    fraction = (counts / off).transpose("polarisation", "frequency").to_numpy()
    return pd.DataFrame(
        {
            "counts": np.nanmedian(counts.to_numpy(), axis=1),
            "fraction": np.nanmedian(fraction, axis=1),
        },
        index=["AA", "BB"],
    )


def _has_diode_bins(calibrator: xr.Dataset) -> bool:
    polarisations = set(calibrator["polarisation"].to_numpy().astype(str))
    return {"on", "off"} <= set(calibrator.data_vars) and {"AA", "BB"} <= polarisations


def is_diode_on(signal: pd.DataFrame, threshold: float = 0.01) -> bool:
    """Whether a :func:`measure_diode_signal` result shows the diode switching.

    Warns when the signal is negative in both AA and BB, as when the on and
    off bins are swapped.

    Args:
        signal (pd.DataFrame): Result of :func:`measure_diode_signal`.
        threshold (float, optional): Smallest ``fraction`` of the off power
            that counts as switching. Defaults to 0.01.

    Returns:
        bool: True if the diode signal of AA or BB is above ``threshold``.
    """
    if (signal["fraction"] < -threshold).all():
        logger.warning(
            "The noise diode signal is negative: the on and off bins look swapped"
        )
    return bool((signal["fraction"].abs() > threshold).any())


def measure_channel_width(ds: xr.Dataset) -> Quantity:
    """Median channel width of a band dataset, in the file's units."""
    width = float(np.median(np.abs(np.diff(ds["frequency"].to_numpy()))))
    return width * _frequency_unit(ds)


def load_gain_elevation_curves(path: str | Path | None = None) -> pd.DataFrame:
    """Normalised gain-elevation curves of the dish.

    Args:
        path (str | Path, optional): TOML file of curves, in the format of
            ``sdhdf/data/gain_elevation.toml``. Defaults to the built-in
            Murriyang UWL curves.

    Returns:
        pd.DataFrame: One row per curve: ``frequency`` (MHz), ``mjd``,
        ``elevation_min``, ``elevation_max`` (deg) and ``coefficients``.
    """
    text = (
        Path(path).read_text(encoding="utf-8")
        if path is not None
        else (resources.files("sdhdf.data") / "gain_elevation.toml").read_text(
            encoding="utf-8"
        )
    )
    rows = [
        {
            "frequency": Quantity(curve["frequency"]).to_value(u.MHz),
            "mjd": Time(str(curve["date"])).mjd,
            "elevation_min": curve["elevation_range"][0],
            "elevation_max": curve["elevation_range"][1],
            "coefficients": tuple(curve["coefficients"]),
        }
        for curve in tomllib.loads(text)["curve"]
    ]
    return pd.DataFrame(rows)


def select_curve_set(curves: pd.DataFrame, mjd: float) -> pd.DataFrame:
    """The complete set of gain-elevation curves measured nearest in time to ``mjd``.

    A set is the curves measured on one date. It is complete when it spans
    the frequencies of all the curves; if none is, the widest sets are used.
    Curves from different dates are never mixed, since interpolating between
    them in frequency creates gain structure that neither set has.

    Args:
        curves (pd.DataFrame): Result of :func:`load_gain_elevation_curves`.
        mjd (float): Epoch of the observation.

    Returns:
        pd.DataFrame: The curves of the chosen set, by frequency.
    """
    low, high = curves["frequency"].min(), curves["frequency"].max()
    spans = curves.groupby("mjd")["frequency"].agg(["min", "max"])
    complete = spans.index[(spans["min"] <= low) & (spans["max"] >= high)]
    if complete.empty:
        width = spans["max"] - spans["min"]
        complete = spans.index[width == width.max()]
        logger.warning(
            f"No gain-elevation curve set spans {low:.0f}-{high:.0f} MHz; using "
            "the widest, held flat beyond its frequencies"
        )
    nearest = complete[np.argmin(np.abs(complete.to_numpy() - mjd))]
    chosen: pd.DataFrame = curves[curves["mjd"] == nearest]
    return chosen.sort_values("frequency")


def compute_relative_gain(
    elevation: NDArray[np.float64],
    frequency: Quantity,
    mjd: float,
    curves: pd.DataFrame,
) -> NDArray[np.float64]:
    """Dish gain relative to its peak, from the curve set nearest in time to ``mjd``.

    The set is chosen by :func:`select_curve_set`. Curves are extrapolated
    beyond their fitted elevation ranges, and interpolated linearly in
    frequency, held flat beyond the lowest and highest.

    Args:
        elevation (NDArray): Elevations in degrees.
        frequency (Quantity): Frequencies.
        mjd (float): Epoch, to pick the curve set.
        curves (pd.DataFrame): Result of :func:`load_gain_elevation_curves`.

    Returns:
        NDArray: Relative gain (elevation, frequency).
    """
    elevation = np.atleast_1d(np.asarray(elevation, dtype=float))
    nearest = select_curve_set(curves, mjd)
    by_elevation = np.array(
        [
            np.polynomial.polynomial.polyval(elevation, coefficients)
            for coefficients in nearest["coefficients"]
        ]
    ).T
    target = np.atleast_1d(frequency.to_value(u.MHz))
    nodes = nearest["frequency"].to_numpy(dtype=float)
    return np.array([np.interp(target, nodes, row) for row in by_elevation])


def _warn_outside_fit(elevation: xr.DataArray, gain: xr.DataArray, what: str) -> None:
    low, high = gain.attrs["fitted_elevation"]
    values = np.ravel(elevation.to_numpy())
    outside = values[(values < low) | (values > high)]
    if outside.size:
        logger.warning(
            f"{what} at elevation {float(outside[0]):.1f} deg is outside the "
            f"{low:.0f}-{high:.0f} deg the gain-elevation curves were fitted over; "
            "they are extrapolated"
        )


def _elevation(ds: xr.Dataset) -> xr.DataArray:
    if "ELEVATION_ANGLE" not in ds.coords:
        msg = "No ELEVATION_ANGLE in the data; pass gain_elevation=False to skip it"
        raise ValueError(msg)
    return angle_in_degrees(ds["ELEVATION_ANGLE"])


def solve_flux_scale(
    first_scan: xr.Dataset,
    second_scan: xr.Dataset,
    source: Source,
    *,
    mjd: float | None = None,
    n_shape_bins: int = 16,
    beams: Sequence[xr.Dataset] | None = None,
    gain_elevation: bool | str | Path = True,
) -> xr.Dataset:
    """Flux scale (Jy per count) from a cross scan of a flux calibrator.

    The scale holds for any data taken with the same gain, which
    :func:`measure_system_power` can check. The calibrator is taken as unpolarised,
    giving half its flux density to each of AA and BB.

    Args:
        first_scan (xr.Dataset): Astronomy dataset of one arm.
        second_scan (xr.Dataset): Astronomy dataset of the other arm.
        source (Source): The flux calibrator.
        mjd (float, optional): Epoch for the flux model. Defaults to the
            time of the scans.
        n_shape_bins (int, optional): See :func:`fit_cross_scan`.
        beams (Sequence[xr.Dataset], optional): :func:`fit_beam_shape`
            result for each arm, e.g. of all their bands. Defaults to
            fitting these bands.
        gain_elevation (bool | str | Path, optional): Correct for the dish
            gain at the calibrator's elevation, so the scale is for peak
            gain. True uses the built-in curves, a path a curve file of the
            same format, False none. Defaults to True.

    Returns:
        xr.Dataset: ``jy_per_count`` (polarisation, frequency), the
        cross-scan ``peak`` and off-source ``baseline``, the
        ``beam_solid_angle`` and, when correcting for elevation, the
        ``compute_relative_gain`` (elevation, frequency) to apply to the data.
    """
    scans = (first_scan, second_scan)
    arms = [
        fit_cross_scan(scan, source.position, n_shape_bins=n_shape_bins, beam=beam)
        for scan, beam in zip(scans, beams or (None, None), strict=True)
    ]
    peak = measure_cross_scan_peak(*arms)
    autos = ["AA", "BB"]
    scan_mjd = peak.attrs["mjd"]
    epoch = scan_mjd if mjd is None else mjd
    model = source.flux_model(epoch)
    frequency = peak["frequency"].to_numpy() * _frequency_unit(first_scan)
    flux_density = xr.DataArray(
        model.flux_density(frequency).to_value(u.Jy),
        dims="frequency",
        coords={"frequency": peak["frequency"]},
    )
    auto = (flux_density / 2) / peak["peak"].sel(polarisation=autos)
    solution = xr.Dataset(
        {
            "jy_per_count": _products_scale(auto, peak["polarisation"]),
            "peak": peak["peak"],
            "baseline": peak["baseline"].sel(polarisation=autos),
            "beam_solid_angle": peak["beam_solid_angle"],
        },
        attrs={
            "calibrator": source.name,
            "flux_reference": model.reference,
            "mjd": epoch,
            "scan_mjd": scan_mjd,
        },
    )
    if gain_elevation is False:
        logger.info("No gain-elevation correction")
        return solution
    curves = load_gain_elevation_curves(
        None if gain_elevation is True else gain_elevation
    )
    elevation = float(np.mean([float(_elevation(scan).mean()) for scan in scans]))
    grid = np.arange(0, 90.5, 0.5)
    curve_set = select_curve_set(curves, scan_mjd)
    fitted = [curve_set["elevation_min"].max(), curve_set["elevation_max"].min()]
    curve_date = Time(float(curve_set["mjd"].iloc[0]), format="mjd").iso[:10]
    gain = xr.DataArray(
        compute_relative_gain(grid, frequency, scan_mjd, curves),
        dims=("elevation", "frequency"),
        coords={"elevation": grid, "frequency": peak["frequency"]},
        attrs={
            "fitted_elevation": [float(x) for x in fitted],
            "curve_date": curve_date,
        },
    )
    logger.info(f"Gain-elevation curves measured {curve_date}")
    _warn_outside_fit(xr.DataArray(elevation), gain, source.name)
    at_calibrator = gain.interp(elevation=elevation)
    logger.info(
        f"{source.name} at elevation {elevation:.1f} deg, relative gain "
        f"{float(at_calibrator.median()):.3f}"
    )
    return solution.assign(
        jy_per_count=solution["jy_per_count"] * at_calibrator.drop_vars("elevation"),
        relative_gain=gain,
    ).assign_attrs(elevation=elevation)


def add_noise_diode(solution: xr.Dataset, cold_sky: xr.Dataset) -> xr.Dataset:
    """Express the noise diode in Jy using a flux scale with the same gain.

    Args:
        solution (xr.Dataset): Flux scale, e.g. from :func:`solve_flux_scale`,
            valid for the gain of ``cold_sky``.
        cold_sky (xr.Dataset): Calibrator dataset of a pointing with the
            diode on.

    Returns:
        xr.Dataset: ``solution`` on the diode's channels, with the diode's
        ``noise_diode`` (Jy) and ``counts``.
    """
    counts = measure_noise_diode_counts(cold_sky)
    solution = solution.interp(frequency=counts["frequency"])
    noise_diode = counts * solution["jy_per_count"].sel(
        polarisation=counts["polarisation"]
    )
    logger.info(
        f"Noise diode median {float(noise_diode.sel(polarisation='AA').median()):.3f} "
        "Jy (AA)"
    )
    return solution.assign(
        noise_diode=noise_diode.assign_attrs(units="Jy"), counts=counts
    )


def find_cross_scans(
    observations: Sequence[SDHDF],
    position: SkyCoord,
    radius: Quantity = 10 * u.arcmin,
    max_length: Quantity = 5 * u.deg,
) -> list[tuple[SDHDF, SDHDF]]:
    """Pairs of cross-scan arms through ``position``, in time order.

    An arm is a scan shorter than ``max_length`` passing within ``radius`` of
    the source. Consecutive arms in clearly different directions are paired.

    Args:
        observations (Sequence[SDHDF]): Observations to search.
        position (SkyCoord): Source position.
        radius (Quantity, optional): Largest miss distance. Defaults to 10
            arcmin.
        max_length (Quantity, optional): Longest arm. Defaults to 5 deg.

    Returns:
        list[tuple[SDHDF, SDHDF]]: The arms of each cross scan.
    """
    arms = []
    for obs in sorted(
        observations,
        key=lambda o: float(o.subbands[0].astronomy_dataset["time"].min()),
    ):
        ds = obs.subbands[0].astronomy_dataset
        pointing = _pointing(ds)
        length = pointing[0].separation(pointing[-1])
        if (
            length < max_length
            and length > 2 * radius
            and pointing.separation(position).min() < radius
        ):
            arms.append((obs, compute_scan_offsets(ds, position)[2]))
    pairs = []
    index = 0
    while index < len(arms) - 1:
        (first, direction), (second, other) = arms[index], arms[index + 1]
        if abs(float(direction @ other)) < 0.5:
            pairs.append((first, second))
            index += 2
        else:
            index += 1
    return pairs


def solve_flux_scales(
    first_scan: SDHDF,
    second_scan: SDHDF,
    source: Source | None = None,
    cold_sky: SDHDF | None = None,
    sky: SkyModel | None = None,
    **kwargs: Any,
) -> dict[tuple[str, str], xr.Dataset]:
    """:func:`solve_flux_scale` for every band of a cross scan.

    The beam width of each arm is fitted across all bands of its beam
    (:func:`fit_beam_shape`).

    Args:
        first_scan (SDHDF): One arm.
        second_scan (SDHDF): The other arm.
        source (Source, optional): The flux calibrator. Defaults to the
            source in ``sky`` nearest the scan (:func:`find_scanned_source`).
        cold_sky (SDHDF, optional): A pointing with the diode on, with the
            same gain, to express the diode in Jy (:func:`add_noise_diode`).
        sky (SkyModel, optional): Sources to find the calibrator in. Defaults
            to the built-in calibrators.
        **kwargs: Passed to :func:`solve_flux_scale`.

    Returns:
        dict: Solutions keyed by (beam label, band label).
    """
    if source is None:
        source = find_scanned_source(first_scan, sky)
    n_shape_bins = kwargs.pop("n_shape_bins", 16)
    beams = {
        beam.label: [
            fit_beam_shape(
                [sb.astronomy_dataset for sb in scan[beam.label].subbands],
                source.position,
                n_shape_bins,
            )
            for scan in (first_scan, second_scan)
        ]
        for beam in first_scan.beams
    }
    solutions = {}
    for first in first_scan.subbands:
        key = (first.beam_label, first.label)
        second = second_scan.find_band_covering(first)
        solution = solve_flux_scale(
            first.astronomy_dataset,
            second.astronomy_dataset,
            source,
            beams=beams[first.beam_label],
            **kwargs,
        )
        if cold_sky is not None:
            calibrator = cold_sky.find_band_covering(first).calibrator_dataset
            if calibrator is None:
                msg = f"No calibrator data in the cold-sky pointing for {key}"
                raise ValueError(msg)
            solution = add_noise_diode(solution, calibrator)
        solutions[key] = solution
    return solutions


def _diode_off_level(calibrator: xr.Dataset) -> xr.DataArray:
    weights = (calibrator["weights"] * ~calibrator["flags"]).astype(np.float64)
    off = calibrator["off"].isel(bin=0)
    weights = weights.broadcast_like(off)
    level = (off * weights).sum("time") / weights.sum("time")
    return level.transpose("polarisation", "frequency").compute()


def measure_noise_diode_flux(
    first_scan: xr.Dataset,
    second_scan: xr.Dataset,
    cold_sky: xr.Dataset,
    source: Source,
    *,
    assume: str,
    mjd: float | None = None,
    n_shape_bins: int = 16,
    gain_elevation: bool | str | Path = True,
) -> xr.Dataset:
    """Flux density of the noise diode from a cross scan of a flux calibrator.

    Combines :func:`solve_flux_scale` and :func:`add_noise_diode`. The
    calibrator scans (diode off) and the cold-sky diode reference may be
    taken with different gains, for example in different sessions.
    ``assume`` says how to relate them:

    - ``"gain"``: the gain did not change between them.
    - ``"system_temperature"``: the gain may have changed but the system
      temperature did not, so each is scaled by its own off-source power.

    When the gain changed between sessions, :func:`transfer_flux_scale`
    across a measured gain step is better than either.

    The off-source power ratio between the two is stored and logged, with a
    warning if it differs from 1 by more than 10% when assuming constant gain.
    The scans are averaged to the diode's channel width when finer.

    Args:
        first_scan (xr.Dataset): Astronomy dataset of one arm (diode off).
        second_scan (xr.Dataset): Astronomy dataset of the other arm.
        cold_sky (xr.Dataset): Calibrator dataset of a cold-sky pointing with
            the diode on.
        source (Source): The flux calibrator.
        assume (str): ``"gain"`` or ``"system_temperature"``, see above.
        mjd (float, optional): Epoch for the flux model. Defaults to the
            time of the scans.
        n_shape_bins (int, optional): See :func:`fit_cross_scan`.
        gain_elevation (bool | str | Path, optional): See
            :func:`solve_flux_scale`.

    Returns:
        xr.Dataset: :func:`add_noise_diode` result, with the
        ``system_power_ratio`` (calibrator / reference off-source power).
    """
    if assume not in ("gain", "system_temperature"):
        msg = f"assume must be 'gain' or 'system_temperature', got {assume!r}"
        raise ValueError(msg)
    diode_width = measure_channel_width(cold_sky)
    first_scan, second_scan = (
        averaging.average(scan, frequency=diode_width)
        if measure_channel_width(scan) < 0.75 * diode_width
        else scan
        for scan in (first_scan, second_scan)
    )
    solution = solve_flux_scale(
        first_scan,
        second_scan,
        source,
        mjd=mjd,
        n_shape_bins=n_shape_bins,
        gain_elevation=gain_elevation,
    ).interp(frequency=cold_sky["frequency"])
    autos = ["AA", "BB"]
    power_ratio = solution["baseline"] / _diode_off_level(cold_sky).sel(
        polarisation=autos
    )
    hours = 24 * (float(cold_sky["time"].mean()) - solution.attrs["scan_mjd"])
    ratio_aa = float(power_ratio.sel(polarisation="AA").median())
    ratio_bb = float(power_ratio.sel(polarisation="BB").median())
    logger.info(
        f"Diode reference is {hours:+.1f} h from the {source.name} scans; "
        f"off-source power ratio (calibrator / reference) AA {ratio_aa:.3f}, "
        f"BB {ratio_bb:.3f}; assuming constant {assume.replace('_', ' ')}"
    )
    if assume == "gain" and max(abs(ratio_aa - 1), abs(ratio_bb - 1)) > 0.1:
        logger.warning(
            f"Off-source power differs by more than 10% between the {source.name} "
            f"scans and the diode reference ({hours:+.1f} h): the gain may have "
            "changed. Consider transfer_flux_scale or assume='system_temperature'."
        )
    ratio = _products_scale(power_ratio, solution["polarisation"])
    if assume == "system_temperature":
        solution["jy_per_count"] = solution["jy_per_count"] * ratio
    return (
        add_noise_diode(solution, cold_sky)
        .assign(system_power_ratio=ratio)
        .assign_attrs(assume=assume, hours_to_reference=hours)
    )


def transfer_flux_scale(
    solution: xr.Dataset,
    power: pd.DataFrame,
    band: str,
    mjd: float,
    beam: str | None = None,
) -> xr.Dataset:
    """Carry a flux scale across the gain steps between its scans and ``mjd``.

    Args:
        solution (xr.Dataset): Flux scale for ``band``, e.g. from
            :func:`solve_flux_scale`.
        power (pd.DataFrame): :func:`measure_system_power` table of the files from
            the calibrator to the target, without gaps.
        band (str): Band label of the solution.
        mjd (float): A time during the target observation.
        beam (str, optional): Beam label. Needed if ``power`` has several.

    Returns:
        xr.Dataset: The solution with ``jy_per_count`` (and diode ``counts``)
        for the gain at ``mjd``.
    """
    rows = power[power["band"] == band]
    if beam is not None:
        rows = rows[rows["beam"] == beam]
    if len(set(rows["beam"])) > 1:
        msg = "power has several beams; pass beam"
        raise ValueError(msg)
    start = solution.attrs["scan_mjd"]
    low, high = sorted((start, mjd))
    steps = rows[(rows["mjd"] > low) & (rows["mjd"] <= high) & rows["gain_step"]]
    gain = xr.DataArray(
        [float(steps["AA_step"].prod()), float(steps["BB_step"].prod())],
        dims="polarisation",
        coords={"polarisation": ["AA", "BB"]},
    )
    if mjd < start:
        gain = 1 / gain
    for row in steps.itertuples():
        logger.info(
            f"{band}: gain step at MJD {row.mjd:.4f} (AA {row.AA_step:.3f}, "
            f"BB {row.BB_step:.3f}, after a {row.gap_minutes:.1f} min gap)"
        )
        if row.gap_minutes > 10:
            logger.warning(
                f"{band}: the gain step at MJD {row.mjd:.4f} spans a "
                f"{row.gap_minutes:.0f} min gap, so the sky and elevation changed too"
            )
    scale = _products_scale(gain, solution["polarisation"])
    transferred = solution.assign(jy_per_count=solution["jy_per_count"] / scale)
    if "counts" in solution:
        transferred["counts"] = solution["counts"] * scale.sel(
            polarisation=solution["counts"]["polarisation"]
        )
    return transferred.assign_attrs(transferred_to_mjd=mjd)


def _products_scale(auto: xr.DataArray, polarisations: xr.DataArray) -> xr.DataArray:
    """Per-product scale from the AA and BB scales; cross products use both."""
    aa = auto.sel(polarisation="AA", drop=True)
    bb = auto.sel(polarisation="BB", drop=True)
    scales = [
        aa if p == "AA" else bb if p == "BB" else (aa * bb) ** 0.5
        for p in polarisations.to_numpy()
    ]
    return xr.concat(scales, dim=polarisations)


def interpolate_to_frequency(
    arr: xr.DataArray, frequency: xr.DataArray
) -> xr.DataArray:
    """Interpolate onto ``frequency``, holding the edge values for half a channel.

    Args:
        arr (xr.DataArray): Values on a ``frequency`` axis.
        frequency (xr.DataArray): Frequencies to interpolate to, converted to
            the units of ``arr``'s frequency axis.

    Returns:
        xr.DataArray: ``arr`` at ``frequency``, NaN beyond half a channel
        from its edges.
    """
    grid = np.asarray(arr["frequency"].to_numpy())
    half = 0.5 * float(np.median(np.abs(np.diff(grid))))
    low, high = grid.min(), grid.max()
    target = (
        np.asarray(frequency.to_numpy())
        * parse_unit(frequency.attrs.get("units"), "MHz")
    ).to_value(_frequency_unit(arr))
    target = np.where((target < low) & (target >= low - half), low, target)
    target = np.where((target > high) & (target <= high + half), high, target)
    return arr.interp(frequency=target).assign_coords(frequency=frequency.to_numpy())


def _covered_channels(frequency: xr.DataArray, axis: xr.DataArray) -> NDArray[np.bool_]:
    """Channels of ``frequency`` within ``axis``, allowing the half channel held at its edges."""
    grid = np.asarray(axis.to_numpy(), dtype=float)
    half = 0.5 * float(np.median(np.abs(np.diff(grid)))) if grid.size > 1 else 0.0
    target = (
        np.asarray(frequency.to_numpy())
        * parse_unit(frequency.attrs.get("units"), "MHz")
    ).to_value(parse_unit(axis.attrs.get("units"), "MHz"))
    covered: NDArray[np.bool_] = (target >= grid.min() - half) & (
        target <= grid.max() + half
    )
    return covered


def find_covering(
    frequency: xr.DataArray, axes: Sequence[xr.DataArray], name: str, among: str
) -> int:
    """Index of the frequency axis that covers most channels of ``frequency``.

    Band labels differ between files (ATOA products renumber bands), so bands
    and their solutions are matched by frequency. Channels the best axis does
    not cover will be NaN, and are reported.

    Args:
        frequency (xr.DataArray): Channel frequencies of the band to match.
        axes (Sequence): Frequency axis of each candidate, in any unit.
        name (str): The band to match, for messages.
        among (str): What the candidates are, for messages.

    Returns:
        int: Index of the best candidate.

    Raises:
        KeyError: If no candidate covers any of the channels.
    """
    counts = [int(_covered_channels(frequency, axis).sum()) for axis in axes]
    if not any(counts):
        msg = f"No band in {among} covers {name}"
        raise KeyError(msg)
    best = int(np.argmax(counts))
    if counts[best] < frequency.size:
        logger.warning(
            f"{frequency.size - counts[best]} of {frequency.size} channels of "
            f"{name} are not covered by {among} and will be NaN"
        )
    return best


def select_solution(
    solutions: Mapping[tuple[str, str], xr.Dataset], band: SubBand
) -> xr.Dataset:
    """The solution of ``band``'s beam that covers most of its channels.

    Args:
        solutions (Mapping): Solution for each (beam label, band label).
        band (SubBand): The band to calibrate.

    Returns:
        xr.Dataset: The matching solution.

    Raises:
        KeyError: If no solution covers any of the band's channels.
    """
    candidates = [s for (beam, _), s in solutions.items() if beam == band.beam_label]
    index = find_covering(
        band.astronomy_dataset["frequency"],
        [s["frequency"] for s in candidates],
        f"{band.beam_label}/{band.label}",
        "the solutions",
    )
    return candidates[index]


def compute_flux_scale(
    solution: xr.Dataset,
    frequency: xr.DataArray,
    diode_counts: xr.DataArray | None = None,
    unit: str = "Jy",
) -> xr.DataArray:
    """Factor converting counts to ``unit`` for each product, at ``frequency``.

    Args:
        solution (xr.Dataset): Result of :func:`solve_flux_scale` or
            :func:`measure_noise_diode_flux`.
        frequency (xr.DataArray): Channel frequencies to evaluate at, in the
            same units as the solution's.
        diode_counts (xr.DataArray, optional): The diode signal (on - off) of
            the observation being calibrated, to track its gain. Defaults to
            the solution's gain.
        unit (str, optional): ``"Jy"``, or ``"K"`` for main-beam brightness
            temperature using the measured beam solid angle. Defaults to "Jy".

    Returns:
        xr.DataArray: Scale (polarisation, frequency).
    """
    if diode_counts is None:
        per_count = solution["jy_per_count"]
    else:
        counts = diode_counts.interp(frequency=solution["frequency"])
        auto = (solution["noise_diode"] / counts).sel(polarisation=["AA", "BB"])
        per_count = _products_scale(auto, solution["polarisation"])
    scale = interpolate_to_frequency(per_count, frequency)
    if unit == "Jy":
        return scale
    if unit == "K":
        frequency_unit = _frequency_unit(solution)
        solid_angle = interpolate_to_frequency(solution["beam_solid_angle"], frequency)
        # Rayleigh-Jeans main-beam brightness temperature
        # TODO: full-beam scale for emission wider than the main beam, which
        # needs the beam efficiency and the stray radiation
        jy_to_k = (1 * u.Jy).to_value(
            u.K,
            equivalencies=u.brightness_temperature(
                np.asarray(frequency.to_numpy()) * frequency_unit,
                beam_area=np.asarray(solid_angle.to_numpy()) * u.sr,
            ),
        )
        return scale * xr.DataArray(
            jy_to_k, dims="frequency", coords={"frequency": frequency.to_numpy()}
        )
    msg = f"Unknown unit '{unit}', expected 'Jy' or 'K'"
    raise ValueError(msg)


def select_diode_counts(
    calibrator: xr.Dataset | None, solution: xr.Dataset, diode: bool | None = None
) -> xr.DataArray | None:
    """The diode signal of an observation, if the diode was on.

    Args:
        calibrator (xr.Dataset, optional): The observation's calibrator data.
        solution (xr.Dataset): Flux solution with the diode ``counts`` at
            calibration.
        diode (bool, optional): None detects the diode, False ignores it and
            True requires it.

    Returns:
        xr.DataArray | None: On - off counts (polarisation, frequency), or None.

    Raises:
        ValueError: If ``diode`` is True and no diode signal is detected.
    """
    if diode is True and calibrator is None:
        msg = "diode=True but there is no calibrator data"
        raise ValueError(msg)
    if calibrator is None:
        return None
    if diode is False:
        if not _has_diode_bins(calibrator):
            return None
        signal = measure_diode_signal(calibrator)
        if is_diode_on(signal):
            logger.warning(
                "diode=False, but the calibrator data show the noise diode "
                f"switching ({signal['fraction'].abs().max():.1%} of the off power). "
                "Its signal is left in the data."
            )
        return None
    diode_counts = measure_noise_diode_counts(calibrator)
    # Some files record calibrator data while the diode was not switching
    own = float(np.nanmedian(diode_counts.sel(polarisation="AA").to_numpy()))
    expected = float(np.nanmedian(solution["counts"].sel(polarisation="AA").to_numpy()))
    if own > 0.1 * expected:
        return diode_counts
    if diode is True:
        msg = f"diode=True but no diode signal detected ({own:.3g} counts)"
        raise ValueError(msg)
    logger.warning(
        f"Noise diode not detected in the calibrator data ({own:.3g} counts, "
        f"{expected:.3g} at calibration); using the gain from calibration"
    )
    return None


def apply_flux_calibration(
    astronomy: xr.Dataset,
    solution: xr.Dataset,
    calibrator: xr.Dataset | None = None,
    unit: str = "Jy",
    duty_cycle: float = 0.5,
    diode: bool | None = None,
) -> xr.Dataset:
    """Flux calibrate a band's astronomy data.

    Args:
        astronomy (xr.Dataset): Astronomy dataset, in counts.
        solution (xr.Dataset): Result of :func:`solve_flux_scale` or
            :func:`measure_noise_diode_flux`, for this observation's gain (see
            :func:`transfer_flux_scale`). If it has a ``compute_relative_gain``, each
            integration is corrected for the dish gain at its elevation.
        calibrator (xr.Dataset, optional): The observation's own calibrator
            data, when the diode was on. Its diode signal tracks the gain,
            and the diode's mean contribution is removed from the astronomy
            data. Without it, or if its diode signal is below 10% of that at
            calibration, the gain is assumed unchanged since calibration.
        unit (str, optional): ``"Jy"``, or ``"K"`` for main-beam brightness
            temperature, marked by the ``TEMPERATURE_SCALE`` attribute.
            Defaults to "Jy".
        duty_cycle (float, optional): Fraction of time the diode is on.
            Defaults to 0.5.
        diode (bool, optional): Whether the diode was on during the
            observation, overriding the file. None (the default) uses the
            calibrator data if its diode signal is detected. False ignores
            the calibrator data. True requires a detected diode signal.

    Returns:
        xr.Dataset: The calibrated dataset.

    Raises:
        ValueError: If ``diode`` is True and no diode signal is detected.
    """
    data = astronomy["data"]
    diode_counts = select_diode_counts(calibrator, solution, diode)
    if diode_counts is not None:
        diode_in_data = interpolate_to_frequency(diode_counts, astronomy["frequency"])
        data = data - duty_cycle * diode_in_data.sel(polarisation=data["polarisation"])
    scale = compute_flux_scale(
        solution, astronomy["frequency"], diode_counts, unit=unit
    )
    calibrated = data * scale.sel(polarisation=data["polarisation"])
    if "relative_gain" in solution:
        gain = interpolate_to_frequency(
            solution["relative_gain"], astronomy["frequency"]
        )
        elevation = _elevation(astronomy)
        if "fitted_elevation" in solution["relative_gain"].attrs:
            _warn_outside_fit(elevation, solution["relative_gain"], "The data")
        calibrated = calibrated / gain.interp(elevation=elevation)
    calibrated = calibrated.astype(astronomy["data"].dtype)
    attrs = {**astronomy["data"].attrs, "units": unit}
    for key in ("UNIT", "unit"):
        if key in attrs:
            attrs[key] = unit
    if unit == "K":
        attrs["TEMPERATURE_SCALE"] = "main beam"
    return astronomy.assign(
        data=calibrated.transpose(*astronomy["data"].dims).assign_attrs(attrs)
    )


def _overlap_ratio(
    series: dict[str, NDArray[np.float64]],
    pointing: SkyCoord,
    reference_series: dict[str, NDArray[np.float64]],
    reference_pointing: SkyCoord,
    match_radius: Quantity,
) -> dict[str, float] | None:
    """Median power ratio over matching pointings, or None if they don't overlap."""
    index, separation, _ = pointing.match_to_catalog_sky(reference_pointing)
    matched = separation < match_radius
    # Matches piling onto a few earlier pointings (e.g. the centre of a
    # crossing scan arm) compare different sky, so need many distinct ones
    if np.unique(index[matched]).size < max(10, matched.sum() // 2):
        return None
    return {
        pol: float(
            np.nanmedian(series[pol][matched] / reference_series[pol][index[matched]])
        )
        for pol in series
    }


def _edge_ratio(
    series: dict[str, NDArray[np.float64]],
    previous_series: dict[str, NDArray[np.float64]],
) -> dict[str, float]:
    """Power at the start over that at the end of the previous observation."""
    ratio = {}
    for pol, values in series.items():
        previous = previous_series[pol]
        # RFI only adds power, so a low percentile resists bursts
        start = np.nanpercentile(values[: max(1, values.size // 20)], 25)
        end = np.nanpercentile(previous[-max(1, previous.size // 20) :], 25)
        ratio[pol] = float(start / end)
    return ratio


@dataclass
class _Earlier:
    file: str | None
    series: dict[str, NDArray[np.float64]]
    pointing: SkyCoord
    end: float
    gain: dict[str, float]
    diode: dict[str, float] | None


def measure_system_power(
    observations: Sequence[SDHDF],
    threshold: float = 0.1,
    match_radius: Quantity = 3 * u.deg,
    lookback: int = 20,
) -> pd.DataFrame:
    """Power of each band of each observation, to find gain steps.

    When the noise diode was on, its signal is compared with that of the most
    recent of the previous ``lookback`` observations of the band with the
    diode on. The diode is injected before the amplifiers, so its signal in
    counts follows the gain and not the sky. This is the reliable method.

    Without the diode the total power is used, which also changes with the
    sky and elevation. Each observation is then compared with the most recent
    earlier observation of the band that covers the same sky, such as a
    neighbouring science target scan or a repeated track, pointing by
    pointing. Without any overlap, the start of the observation is compared
    with the end of the previous one, which is only reliable when they are
    close in time, on the sky and in elevation. Steps already counted in
    between are divided out. The power is divided by the band's bandpass in
    its first observation, so files with different flags compare fairly.

    A step means the gain changed (for example the attenuators were reset).
    Its size is the gain ratio, which :func:`transfer_flux_scale` uses to
    carry a flux scale across it. The diode state of every observation is
    measured from the data and reported, to catch set-up errors.

    Args:
        observations (Sequence[SDHDF]): Observations, e.g. one night's files.
        threshold (float, optional): Fractional step in power taken as a gain
            step. Defaults to 0.1.
        match_radius (Quantity, optional): Largest separation of pointings
            compared as the same sky. Defaults to 3 deg.
        lookback (int, optional): How many earlier observations of the band
            to search for overlapping sky. Defaults to 20.

    Returns:
        pd.DataFrame: One row per observation, beam and band, in time order:
        the typical ``AA`` and ``BB`` counts (median over time of the 25th
        percentile over channels); ``diode``, whether the data show the diode
        switching (None without calibrator data); ``AA_step`` and
        ``BB_step``, the gain ratio to the previous observation of the band;
        ``step_method``, ``"diode"``, ``"overlap"`` or ``"edges"``;
        ``reference``, the observation compared with; ``gap_minutes`` since it
        ended; ``gain_step`` where a step exceeds ``threshold``; and
        ``gain_state``, counting steps in the band.
    """
    bands = sorted(
        ((obs, sb) for obs in observations for sb in obs.subbands),
        key=lambda pair: float(pair[1].astronomy_dataset["time"].min()),
    )
    history: dict[tuple[str, str], list[_Earlier]] = {}
    bandpasses: dict[tuple[str, str], xr.DataArray] = {}
    rows = []
    for obs, sb in bands:
        ds = sb.astronomy_dataset
        data = (
            ds["data"]
            .isel(bin=0)
            .sel(polarisation=["AA", "BB"])
            .where(~ds["flags"])
            .compute()
        )
        # Files flag different channels, so each is divided by one bandpass for
        # the band before the percentile, which then no longer depends on them.
        # A low percentile in time keeps RFI and sources out of the bandpass.
        key = (sb.beam_label, sb.label)
        if key not in bandpasses:
            bandpasses[key] = data.quantile(0.25, "time")
        bandpass = bandpasses[key].interp(frequency=ds["frequency"])
        # RFI only adds power, so a low percentile over channels resists
        # unflagged RFI in many channels
        power = data.quantile(0.25, "frequency")
        relative = (data / bandpass).quantile(0.25, "frequency")
        series = {
            pol: relative.sel(polarisation=pol).to_numpy() for pol in ("AA", "BB")
        }
        pointing = _pointing(ds)
        name = obs.filename.name if obs.filename else None
        start = float(ds["time"].min())
        diode_on = None
        diode = None
        if sb.calibrator_dataset is not None and _has_diode_bins(sb.calibrator_dataset):
            signal = measure_diode_signal(sb.calibrator_dataset)
            diode_on = is_diode_on(signal)
            if diode_on:
                # Swapped on and off bins flip the sign, not the size
                counts = np.abs(signal["counts"].to_numpy())
                diode = dict(zip(("AA", "BB"), counts.tolist(), strict=True))
        row: dict[str, object] = {
            "file": name,
            "mjd": start,
            "beam": sb.beam_label,
            "band": sb.label,
            "frequency": float(ds["frequency"].median()),
            "AA": float(power.sel(polarisation="AA").median()),
            "BB": float(power.sel(polarisation="BB").median()),
            "diode": diode_on,
        }
        earlier = history.setdefault(key, [])
        gain = {"AA": 1.0, "BB": 1.0}
        if earlier:
            last = earlier[-1]
            with_diode = [(e, e.diode) for e in earlier[-lookback:] if e.diode]
            if diode is not None and with_diode:
                reference, reference_diode = with_diode[-1]
                method = "diode"
                steps = {
                    pol: diode[pol]
                    / reference_diode[pol]
                    * reference.gain[pol]
                    / last.gain[pol]
                    for pol in ("AA", "BB")
                }
            else:
                reference, method = last, "edges"
                steps = _edge_ratio(series, last.series)
                for candidate in reversed(earlier[-lookback:]):
                    ratio = _overlap_ratio(
                        series,
                        pointing,
                        candidate.series,
                        candidate.pointing,
                        match_radius,
                    )
                    if ratio is not None:
                        reference, method = candidate, "overlap"
                        steps = {
                            pol: ratio[pol] * candidate.gain[pol] / last.gain[pol]
                            for pol in ratio
                        }
                        break
            gain = {pol: last.gain[pol] * steps[pol] for pol in steps}
            row.update(
                AA_step=steps["AA"],
                BB_step=steps["BB"],
                step_method=method,
                reference=reference.file,
                gap_minutes=(start - reference.end) * 24 * 60,
            )
        earlier.append(
            _Earlier(name, series, pointing, float(ds["time"].max()), gain, diode)
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("AA_step", "BB_step", "step_method", "reference", "gap_minutes"):
        if column not in table:
            table[column] = np.nan
    table["gain_step"] = (table["AA_step"] - 1).abs().gt(threshold) | (
        table["BB_step"] - 1
    ).abs().gt(threshold)
    table["gain_state"] = table.groupby(["beam", "band"])["gain_step"].cumsum()
    from_power = table["gain_step"] & table["step_method"].isin(["overlap", "edges"])
    if from_power.any():
        logger.warning(
            f"{int(from_power.sum())} gain steps were found from total power, which "
            "also changes with the sky and elevation. Check them before "
            "transferring a flux scale across them."
        )
    diode_files = sorted(set(table.loc[table["diode"].eq(True), "file"].dropna()))
    if 0 < len(diode_files) < table["file"].nunique():
        logger.info(f"The noise diode was switching in: {', '.join(diode_files)}")
    return table.reset_index(drop=True)
