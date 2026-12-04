"""Flux calibration against a switched noise diode.

A cross scan (two arms through a calibrator with a known flux density) gives
the response to the source in counts. The noise diode's on - off signal on
cold sky gives the diode in the same counts, so the diode can be expressed in
Jy and then used to scale any observation taken with the same system.
"""

from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np
import xarray as xr
from astropy.coordinates import SkyCoord
from astropy.units import Quantity
from numpy.typing import NDArray
from scipy.optimize import curve_fit

from sdhdf import averaging
from sdhdf.logger import logger
from sdhdf.skymodel import Source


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


def _frequency_unit(ds: xr.Dataset) -> u.UnitBase:
    return u.Unit(ds["frequency"].attrs.get("units", "MHz"))


def scan_offsets(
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
    pointing = SkyCoord(
        ds["RIGHT_ASCENSION"].values.astype(str),
        ds["DECLINATION"].values.astype(str),
        unit=(u.hourangle, u.deg),
    )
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
        (weights * shape).transpose(*dims).fillna(0).values, dtype=np.float64
    )


def fit_cross_scan(
    ds: xr.Dataset, position: SkyCoord, n_shape_bins: int = 16
) -> xr.Dataset:
    """Fit a Gaussian beam plus a linear baseline to one arm of a cross scan.

    The beam centre and width are fitted to the total power (AA + BB) in
    ``n_shape_bins`` frequency bins and interpolated across the band. The
    amplitude and baseline of each channel and polarisation are then a
    weighted linear least-squares fit.

    Args:
        ds (xr.Dataset): Astronomy dataset of the scan.
        position (SkyCoord): Calibrator position.
        n_shape_bins (int, optional): Number of frequency bins for the beam
            shape fit. Defaults to 16.

    Returns:
        xr.Dataset: ``amplitude`` and ``amplitude_error`` (polarisation,
        frequency) in the data's units, ``centre`` and ``fwhm`` (frequency)
        in arcmin. The scan geometry is kept in the attributes.
    """
    along, across, direction = scan_offsets(ds, position)
    data = np.asarray(
        ds["data"].isel(bin=0).transpose("polarisation", "frequency", "time").values,
        dtype=np.float64,
    )
    weights = _unflagged_weights(ds, ("frequency", "time"))
    data = np.where(weights > 0, np.nan_to_num(data), 0)
    polarisations = list(ds["polarisation"].values)
    total = data[polarisations.index("AA")] + data[polarisations.index("BB")]

    frequency = np.asarray(ds["frequency"].values, dtype=np.float64)
    # The median over channels keeps narrowband RFI out of the beam shape
    total = np.where(weights > 0, total, np.nan)
    half_length = np.ptp(along) / 2
    bin_centre, bin_fwhm_frequency = [], []
    for channels in np.array_split(np.arange(frequency.size), n_shape_bins):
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
        bin_centre.append(popt[1])
        bin_fwhm_frequency.append(popt[2] * frequency[channels].mean())
    if not bin_centre:
        msg = "Could not fit the beam in any frequency bin"
        raise RuntimeError(msg)
    # The beam scales as 1 / frequency
    centre = np.full(frequency.size, np.median(bin_centre))
    fwhm = np.median(bin_fwhm_frequency) / frequency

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

    dims = ("polarisation", "frequency")
    return xr.Dataset(
        {
            "amplitude": (dims, amplitude, {"units": ds["data"].attrs.get("units")}),
            "amplitude_error": (
                dims,
                amplitude_error,
                {"units": ds["data"].attrs.get("units")},
            ),
            "centre": ("frequency", centre, {"units": "arcmin"}),
            "fwhm": ("frequency", fwhm, {"units": "arcmin"}),
        },
        coords={
            "polarisation": ds["polarisation"].values,
            "frequency": ("frequency", frequency, ds["frequency"].attrs),
        },
        attrs={
            "direction_east": direction[0],
            "direction_north": direction[1],
            "across": float(np.median(across)),
            "mjd": float(ds["time"].mean()),
        },
    )


def cross_scan_peak(first: xr.Dataset, second: xr.Dataset) -> xr.Dataset:
    """Peak beam response from two arms of a cross scan.

    The two arms' beam centres locate the source. Each arm's amplitude is
    corrected for how far the arm passed from it, using the beam width
    measured by the other arm, and the two are averaged.

    Args:
        first (xr.Dataset): :func:`fit_cross_scan` result for one arm.
        second (xr.Dataset): The same for the other arm.

    Returns:
        xr.Dataset: ``peak`` and ``peak_error`` (polarisation, frequency),
        ``beam_solid_angle`` (frequency, sr) and the source's ``offset_east``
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
    centres = np.stack([first["centre"].values, second["centre"].values], axis=-1)
    source_offset = np.linalg.solve(directions, centres[..., None])[..., 0]

    peaks, variances = [], []
    for arm, other in ((first, second), (second, first)):
        normal = np.array([-arm.attrs["direction_north"], arm.attrs["direction_east"]])
        miss = source_offset @ normal - arm.attrs["across"]
        correction = 1 / _gaussian(miss, other["fwhm"].values)
        peaks.append(arm["amplitude"] * correction)
        variances.append((arm["amplitude_error"] * correction) ** 2)
    inverse_variance = 1 / variances[0] + 1 / variances[1]
    peak = (peaks[0] / variances[0] + peaks[1] / variances[1]) / inverse_variance
    peak = peak.fillna(0.5 * (peaks[0] + peaks[1]))

    solid_angle = (
        np.pi / (4 * np.log(2)) * (first["fwhm"] * second["fwhm"]).values * u.arcmin**2
    ).to_value(u.sr)
    return xr.Dataset(
        {
            "peak": peak.assign_attrs(first["amplitude"].attrs),
            "peak_error": ((1 / inverse_variance) ** 0.5).assign_attrs(
                first["amplitude"].attrs
            ),
            "beam_solid_angle": ("frequency", solid_angle, {"units": "sr"}),
            "offset_east": ("frequency", source_offset[:, 0], {"units": "arcmin"}),
            "offset_north": ("frequency", source_offset[:, 1], {"units": "arcmin"}),
        },
        attrs={"mjd": 0.5 * (first.attrs["mjd"] + second.attrs["mjd"])},
    )


def noise_diode_counts(calibrator: xr.Dataset) -> xr.DataArray:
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


def channel_width(ds: xr.Dataset) -> Quantity:
    """Median channel width of a band dataset, in the file's units."""
    width = float(np.median(np.abs(np.diff(ds["frequency"].values))))
    return width * _frequency_unit(ds)


def noise_diode_flux(
    first_scan: xr.Dataset,
    second_scan: xr.Dataset,
    cold_sky: xr.Dataset,
    source: Source,
    mjd: float | None = None,
    n_shape_bins: int = 16,
) -> xr.Dataset:
    """Flux density of the noise diode from a cross scan of a flux calibrator.

    The scans are averaged to the diode's channel width when finer, so the
    solution has the diode's frequency resolution. The calibrator is taken as
    unpolarised, giving half its flux density to each of AA and BB.

    Args:
        first_scan (xr.Dataset): Astronomy dataset of one arm (diode off).
        second_scan (xr.Dataset): Astronomy dataset of the other arm.
        cold_sky (xr.Dataset): Calibrator dataset of a cold-sky pointing with
            the diode on.
        source (Source): The flux calibrator.
        mjd (float, optional): Epoch for the flux model. Defaults to the
            time of the scans.
        n_shape_bins (int, optional): See :func:`fit_cross_scan`.

    Returns:
        xr.Dataset: ``noise_diode`` (polarisation, frequency) in Jy, as the
        flux density each product would see from an unpolarised source of
        twice that value (cross products are scaled by both gains);
        ``beam_solid_angle`` (frequency, sr); and the cross-scan ``peak`` and
        diode ``counts`` it was derived from.
    """
    diode_width = channel_width(cold_sky)
    arms = []
    for scan in (first_scan, second_scan):
        averaged = (
            averaging.average(scan, frequency=diode_width)
            if channel_width(scan) < 0.75 * diode_width
            else scan
        )
        arms.append(
            fit_cross_scan(averaged, source.position, n_shape_bins=n_shape_bins)
        )
    peak = cross_scan_peak(*arms)
    counts = noise_diode_counts(cold_sky)
    peak = peak.interp(frequency=counts["frequency"])

    epoch = peak.attrs["mjd"] if mjd is None else mjd
    model = source.flux_model(epoch)
    frequency = counts["frequency"].values * _frequency_unit(cold_sky)
    flux_density = xr.DataArray(
        model.flux_density(frequency).to_value(u.Jy), dims="frequency"
    )
    # Counts per Jy of each product; cross products scale with both gains
    peak_aa = peak["peak"].sel(polarisation="AA", drop=True)
    peak_bb = peak["peak"].sel(polarisation="BB", drop=True)
    response = xr.concat(
        [
            peak_aa
            if p == "AA"
            else peak_bb
            if p == "BB"
            else (peak_aa * peak_bb) ** 0.5
            for p in counts["polarisation"].values
        ],
        dim=counts["polarisation"],
    )
    noise_diode = counts * (flux_density / 2) / response
    logger.info(
        f"Noise diode from {source.name} ({model.reference}, MJD {model.mjd}): "
        f"median {float(noise_diode.sel(polarisation='AA').median()):.3f} Jy (AA)"
    )
    return xr.Dataset(
        {
            "noise_diode": noise_diode.assign_attrs(units="Jy"),
            "beam_solid_angle": peak["beam_solid_angle"],
            "peak": peak["peak"],
            "counts": counts,
        },
        attrs={
            "calibrator": source.name,
            "flux_reference": model.reference,
            "mjd": epoch,
        },
    )


def _products_scale(auto: xr.DataArray, polarisations: xr.DataArray) -> xr.DataArray:
    """Per-product scale from the AA and BB scales; cross products use both."""
    aa = auto.sel(polarisation="AA", drop=True)
    bb = auto.sel(polarisation="BB", drop=True)
    scales = [
        aa if p == "AA" else bb if p == "BB" else (aa * bb) ** 0.5
        for p in polarisations.values
    ]
    return xr.concat(scales, dim=polarisations)


def _interp_frequency(arr: xr.DataArray, frequency: xr.DataArray) -> xr.DataArray:
    """Interpolate onto ``frequency``, holding the edge values for half a channel."""
    grid = np.asarray(arr["frequency"].values)
    half = 0.5 * float(np.median(np.abs(np.diff(grid))))
    low, high = grid.min(), grid.max()
    target = np.asarray(frequency.values)
    target = np.where((target < low) & (target >= low - half), low, target)
    target = np.where((target > high) & (target <= high + half), high, target)
    return arr.interp(frequency=target).assign_coords(frequency=frequency.values)


def flux_scale(
    solution: xr.Dataset,
    frequency: xr.DataArray,
    diode_counts: xr.DataArray | None = None,
    unit: str = "Jy",
) -> xr.DataArray:
    """Factor converting counts to ``unit`` for each product, at ``frequency``.

    Args:
        solution (xr.Dataset): Result of :func:`noise_diode_flux`.
        frequency (xr.DataArray): Channel frequencies to evaluate at, in the
            same units as the solution's.
        diode_counts (xr.DataArray, optional): The diode signal (on - off) of
            the observation being calibrated. Defaults to the counts from the
            calibration, assuming the gain has not changed since.
        unit (str, optional): ``"Jy"``, or ``"K"`` for main-beam brightness
            temperature using the measured beam solid angle. Defaults to "Jy".

    Returns:
        xr.DataArray: Scale (polarisation, frequency).
    """
    counts = solution["counts"] if diode_counts is None else diode_counts
    counts = counts.interp(frequency=solution["frequency"])
    auto = solution["noise_diode"] / counts
    scale = _interp_frequency(
        _products_scale(auto.sel(polarisation=["AA", "BB"]), solution["polarisation"]),
        frequency,
    )
    if unit == "Jy":
        return scale
    if unit == "K":
        frequency_unit = u.Unit(solution["frequency"].attrs.get("units", "MHz"))
        solid_angle = _interp_frequency(solution["beam_solid_angle"], frequency)
        # Rayleigh-Jeans main-beam brightness temperature
        jy_to_k = (1 * u.Jy).to_value(
            u.K,
            equivalencies=u.brightness_temperature(
                np.asarray(frequency.values) * frequency_unit,
                beam_area=np.asarray(solid_angle.values) * u.sr,
            ),
        )
        return scale * xr.DataArray(
            jy_to_k, dims="frequency", coords={"frequency": frequency.values}
        )
    msg = f"Unknown unit '{unit}', expected 'Jy' or 'K'"
    raise ValueError(msg)


def apply_flux_calibration(
    astronomy: xr.Dataset,
    solution: xr.Dataset,
    calibrator: xr.Dataset | None = None,
    unit: str = "Jy",
    duty_cycle: float = 0.5,
) -> xr.Dataset:
    """Flux calibrate a band's astronomy data.

    Args:
        astronomy (xr.Dataset): Astronomy dataset, in counts.
        solution (xr.Dataset): Result of :func:`noise_diode_flux`.
        calibrator (xr.Dataset, optional): The observation's own calibrator
            data, when the diode was on. Its diode signal tracks the gain,
            and the diode's mean contribution is removed from the astronomy
            data. Without it, or if its diode signal is below 10% of that at
            calibration, the gain is assumed unchanged since calibration.
        unit (str, optional): ``"Jy"`` or ``"K"``. Defaults to "Jy".
        duty_cycle (float, optional): Fraction of time the diode is on.
            Defaults to 0.5.

    Returns:
        xr.Dataset: The calibrated dataset.
    """
    data = astronomy["data"]
    diode_counts = None
    if calibrator is not None:
        diode_counts = noise_diode_counts(calibrator)
        # Some files record calibrator data while the diode was not switching
        own = float(np.nanmedian(diode_counts.sel(polarisation="AA").values))
        expected = float(np.nanmedian(solution["counts"].sel(polarisation="AA").values))
        if not own > 0.1 * expected:
            logger.warning(
                f"Noise diode not detected in the calibrator data ({own:.3g} counts, "
                f"{expected:.3g} at calibration); using the gain from calibration"
            )
            diode_counts = None
    if diode_counts is not None:
        diode_in_data = _interp_frequency(diode_counts, astronomy["frequency"])
        data = data - duty_cycle * diode_in_data.sel(polarisation=data["polarisation"])
    scale = flux_scale(solution, astronomy["frequency"], diode_counts, unit=unit)
    calibrated = (data * scale.sel(polarisation=data["polarisation"])).astype(
        astronomy["data"].dtype
    )
    attrs = {**astronomy["data"].attrs, "units": unit}
    for key in ("UNIT", "unit"):
        if key in attrs:
            attrs[key] = unit
    return astronomy.assign(
        data=calibrated.transpose(*astronomy["data"].dims).assign_attrs(attrs)
    )
