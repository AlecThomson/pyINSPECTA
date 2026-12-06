"""Stokes parameters in the IAU convention from linear feed products.

The UWL records AA, BB, Re(A*B) and Im(A*B) from fixed linear receptors at
45 degrees to the elevation axis (Hobbs et al. 2020). The noise diode is
injected equally into both receptors, so the phase of its cross product is
the instrumental phase between them.

Stokes parameters follow the IAU convention (Hamaker & Bregman 1996): X
points north and Y east on the sky, Q = XX - YY, U = 2 Re(XY*), and position
angles increase from north through east. Data must be flux calibrated first,
so that AA and BB are each half the Stokes I of an unpolarised source.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np
import pandas as pd
import xarray as xr
from astropy.constants import c as speed_of_light  # ty: ignore[missing-module-member]
from astropy.coordinates import AltAz, EarthLocation
from astropy.time import Time
from astropy.units import Quantity
from numpy.typing import NDArray

from sdhdf import calibration
from sdhdf.attributes import angle_in_degrees, parse_unit
from sdhdf.averaging import mean_angle, samples_per_width
from sdhdf.calibration import interpolate_to_frequency
from sdhdf.logger import logger

if TYPE_CHECKING:
    from sdhdf.sdhdf import SDHDF
    from sdhdf.skymodel import SkyModel, Source


def measure_xy_phase(
    diode_counts: xr.DataArray, frequency: xr.DataArray
) -> xr.DataArray:
    """Phase between the receptors from the noise diode's cross product.

    This assumes the diode is linearly polarised. Hobbs et al. (2020) found
    the UWL diode up to about 30% circularly polarised near 4 GHz, which
    adds its own phase and mixes U and V, so a warning is logged for
    channels above 3 GHz.

    The phase winds with frequency at the XY delay, so averaging channels
    first loses some correlated signal: delays of 21 and -14 ns lose 1.2% and
    0.55% across 4 MHz channels of the PEGASUS example. Measure the phase and
    convert to Stokes before averaging in frequency. Flagged diode channels
    are filled by interpolation, with the winding taken out.

    Args:
        diode_counts (xr.DataArray): Diode on - off signal with ``CR`` and
            ``CI`` (polarisation, frequency).
        frequency (xr.DataArray): Channels to evaluate at.

    Returns:
        xr.DataArray: Phase in radians (frequency).
    """
    frequency_mhz = (
        frequency.to_numpy() * parse_unit(frequency.attrs.get("units"), "MHz")
    ).to_value(u.MHz)
    if frequency_mhz.size and frequency_mhz.max() > 3000:
        logger.warning(
            "The noise diode is partly circularly polarised above about 3 GHz "
            f"({frequency_mhz.min():.0f}-{frequency_mhz.max():.0f} MHz here), "
            "which the XY phase does not correct: U and V mix there."
        )
    cross = diode_counts.sel(polarisation="CR", drop=True) + 1j * diode_counts.sel(
        polarisation="CI", drop=True
    )
    cross = cross.copy(data=_fill_cross_product(cross))
    phase: xr.DataArray = xr.apply_ufunc(
        np.angle, interpolate_to_frequency(cross, frequency)
    )
    return phase.assign_attrs(units="rad")


def _fill_cross_product(cross: xr.DataArray) -> NDArray[np.complex128]:
    """Complex cross product with flagged channels interpolated across."""
    values = np.asarray(cross.to_numpy(), dtype=np.complex128)
    good = np.isfinite(values)
    if not good.any() or values.size < 2:
        return values
    frequency_mhz = (
        cross["frequency"].to_numpy()
        * parse_unit(cross["frequency"].attrs.get("units"), "MHz")
    ).to_value(u.MHz)
    # The phase winds at the XY delay, too fast to interpolate across a wide
    # gap. Neighbouring channels give the delay, which is taken out first.
    steps = values[1:] * np.conj(values[:-1])
    steps = steps[np.isfinite(steps)]
    channel_width_mhz = np.median(np.diff(frequency_mhz))
    turns_per_mhz = np.angle(steps.sum()) / (2 * np.pi * channel_width_mhz)
    winding = np.exp(2j * np.pi * turns_per_mhz * frequency_mhz)
    order = np.argsort(frequency_mhz)
    known = order[good[order]]
    unwound = np.interp(frequency_mhz, frequency_mhz[known], (values / winding)[known])
    filled: NDArray[np.complex128] = unwound * winding
    return filled


def convert_to_stokes(
    astronomy: xr.Dataset,
    phase: xr.DataArray,
    feed_angle: Quantity = 45 * u.deg,
    leakage: xr.DataArray | None = None,
) -> xr.Dataset:
    """Convert flux-calibrated AA, BB, CR and CI to IAU Stokes I, Q, U and V.

    Receptor A lies at ``feed_angle`` from the vertical on the sky, and B a
    further 90 degrees clockwise, so the feed frame is a mirror image of the
    IAU frame. This was measured with 3C138 at parallactic angles 23 degrees
    apart, whose angle and rotation measure only agree in that sense.

    The sign of V has not been checked against a source of known circular
    polarisation.

    Args:
        astronomy (xr.Dataset): Flux-calibrated astronomy dataset with a
            ``PARALLACTIC_ANGLE`` coordinate.
        phase (xr.DataArray): Instrumental phase from :func:`measure_xy_phase`.
        feed_angle (Quantity, optional): Position angle of receptor A from
            the vertical, north through east. Defaults to 45 deg.
        leakage (xr.DataArray, optional): Instrumental polarisation from
            :func:`measure_leakage`, removed in the feed frame
            before rotating onto the sky.

    Returns:
        xr.Dataset: The dataset with ``data`` in I, Q, U and V.

    Raises:
        ValueError: If the data are in counts, or have no cross products or
            parallactic angle.
    """
    data = astronomy["data"]
    if data.attrs.get("units") == "counts":
        msg = "Flux calibrate the data before forming Stokes parameters"
        raise ValueError(msg)
    if not {"AA", "BB", "CR", "CI"} <= set(data["polarisation"].to_numpy()):
        msg = "Stokes parameters need AA, BB, CR and CI"
        raise ValueError(msg)
    if "PARALLACTIC_ANGLE" not in astronomy.coords:
        msg = "No PARALLACTIC_ANGLE coordinate"
        raise ValueError(msg)
    aa, bb, cr, ci = (
        data.sel(polarisation=p, drop=True) for p in ("AA", "BB", "CR", "CI")
    )
    cross = (cr + 1j * ci) * np.exp(-1j * phase)
    feed_linear = (aa - bb) + 2j * cross.real
    circular = 2 * cross.imag
    if leakage is not None:
        leak = interpolate_to_frequency(leakage, data["frequency"])
        feed_linear = feed_linear - (
            leak.sel(polarisation="Q", drop=True)
            + 1j * leak.sel(polarisation="U", drop=True)
        ) * (aa + bb)
        circular = circular - leak.sel(polarisation="V", drop=True) * (aa + bb)
    parallactic = angle_in_degrees(astronomy["PARALLACTIC_ANGLE"])
    angle = np.deg2rad(parallactic) + feed_angle.to_value(u.rad)
    # A mirror image of the feed frame, rotated onto the sky
    sky_linear = np.conj(feed_linear) * np.exp(2j * angle)
    stokes = xr.concat(
        [aa + bb, sky_linear.real, sky_linear.imag, circular],
        dim=xr.DataArray(["I", "Q", "U", "V"], dims="polarisation"),
    )
    stokes = stokes.transpose(*data.dims).astype(data.dtype).assign_attrs(data.attrs)
    return astronomy.drop_dims("polarisation").assign(data=stokes)


def compute_ionospheric_rotation_measure(
    astronomy: xr.Dataset,
    location: EarthLocation,
    iono_model_name: str = "ionex",
    **iono_kwargs: Any,
) -> xr.DataArray:
    """Ionospheric rotation measure along each integration's line of sight.

    Uses spinifex (``pip install sdhdf[ionosphere]``) with the dish azimuth
    and elevation at each integration. IONEX maps download from the server
    spinifex is configured for.

    Args:
        astronomy (xr.Dataset): Dataset with ``AZIMUTH_ANGLE`` and
            ``ELEVATION_ANGLE`` coordinates, and time in MJD.
        location (EarthLocation): The telescope.
        iono_model_name (str, optional): spinifex ionospheric model. Defaults
            to "ionex".
        **iono_kwargs: Passed to spinifex, e.g. ``prefix``, or
            ``url_stem="https://chapman.upc.es/tomion/rapid"`` where plain
            HTTP is blocked.

    Returns:
        xr.DataArray: Rotation measure in rad/m2 (time), with its
        ``rotation_measure_error`` in the attributes.
    """
    # TODO: Default to the GNSS model once a spinifex release includes it;
    # it is on spinifex main and should suit Parkes better than global maps.
    try:
        from spinifex.get_rm import get_rm_from_altaz  # noqa: PLC0415 optional
    except ImportError as error:
        msg = "Install spinifex for ionospheric rotation measures: pip install sdhdf[ionosphere]"
        raise ImportError(msg) from error

    times = Time(astronomy["time"].to_numpy(), format="mjd", scale="utc")
    altaz = AltAz(
        az=angle_in_degrees(astronomy["AZIMUTH_ANGLE"]).to_numpy() * u.deg,
        alt=angle_in_degrees(astronomy["ELEVATION_ANGLE"]).to_numpy() * u.deg,
        obstime=times,
        location=location,
    )
    rm = get_rm_from_altaz(
        loc=location, altaz=altaz, iono_model_name=iono_model_name, **iono_kwargs
    )
    return xr.DataArray(
        np.asarray(rm.rm, dtype=np.float64),
        dims="time",
        coords={"time": astronomy["time"].to_numpy()},
        attrs={
            "units": "rad / m2",
            "model": iono_model_name,
            "rotation_measure_error": float(np.median(rm.rm_error)),
        },
    )


def remove_faraday_rotation(
    stokes: xr.Dataset, rotation_measure: xr.DataArray
) -> xr.Dataset:
    """Rotate Q and U back by a rotation measure, e.g. the ionosphere's.

    Args:
        stokes (xr.Dataset): Dataset in Stokes I, Q, U and V.
        rotation_measure (xr.DataArray): Rotation measure in rad/m2, scalar or
            (time).

    Returns:
        xr.Dataset: The derotated dataset.
    """
    data = stokes["data"]
    frequency = data["frequency"].to_numpy() * parse_unit(
        data["frequency"].attrs.get("units"), "MHz"
    )
    wavelength_sq = xr.DataArray(
        (speed_of_light / frequency).to_value(u.m) ** 2,
        dims="frequency",
        coords={"frequency": data["frequency"]},
    )
    q, uu = data.sel(polarisation="Q", drop=True), data.sel(polarisation="U", drop=True)
    linear = (q + 1j * uu) * np.exp(-2j * rotation_measure * wavelength_sq)
    derotated = xr.concat(
        [
            data.sel(polarisation="I", drop=True),
            linear.real,
            linear.imag,
            data.sel(polarisation="V", drop=True),
        ],
        dim=data["polarisation"],
    )
    derotated = derotated.transpose(*data.dims).astype(data.dtype)
    return stokes.assign(data=derotated.assign_attrs(data.attrs))


def measure_source_stokes(
    first: SDHDF,
    second: SDHDF,
    solutions: Mapping[tuple[str, str], xr.Dataset],
    source: Source | None = None,
    sky: SkyModel | None = None,
    feed_angle: Quantity = 45 * u.deg,
    diode: bool | None = None,
    leakage: xr.DataArray | None = None,
) -> xr.Dataset:
    """IAU Stokes spectrum of a source from the two arms of a cross scan.

    Each arm is flux calibrated and its beam width fitted across all bands.
    The beam is fitted to AA, BB, CR and CI, and the peak is converted to
    Stokes parameters at the mean parallactic angle of the two arms.

    Args:
        first (SDHDF): One arm.
        second (SDHDF): The other arm.
        solutions (Mapping): Flux solution for each (beam label, band label),
            with the diode ``counts``.
        source (Source, optional): The source scanned. Defaults to the source
            in ``sky`` nearest the scan.
        sky (SkyModel, optional): Sources to find it in. Defaults to the
            built-in calibrators.
        feed_angle (Quantity, optional): See :func:`convert_to_stokes`.
        diode (bool, optional): Override whether the diode was on.
        leakage (xr.DataArray, optional): See :func:`convert_to_stokes`.

    Returns:
        xr.Dataset: ``stokes`` (polarisation, frequency) in Jy and its
        ``stokes_error`` (polarisation, frequency), for every band of the
        first beam, with the source name, ``telescope``, ``mjd``,
        ``parallactic_angle``, ``azimuth``, ``elevation`` and ``feed_angle``
        (deg) in the attributes.
    """
    if source is None:
        source = calibration.find_scanned_source(first, sky)
    duty_cycle = first.metadata.diode_duty_cycle
    calibrated = []
    for band in first.beams[0].subbands:
        solution = calibration.select_solution(solutions, band)
        arms = [band, second.find_band_covering(band)]
        calibrated.append(
            [
                arm.calibrate(solution, duty_cycle=duty_cycle, diode=diode)
                for arm in arms
            ]
        )
    # One beam width curve across all bands of each arm
    beams = [
        calibration.fit_beam_shape(
            [arms[i].astronomy_dataset for arms in calibrated], source.position
        )
        for i in (0, 1)
    ]
    bands = []
    for band, arms in zip(first.beams[0].subbands, calibrated, strict=True):
        solution = calibration.select_solution(solutions, band)
        fits = [
            calibration.fit_cross_scan(
                arm.astronomy_dataset, source.position, beam=beam
            )
            for arm, beam in zip(arms, beams, strict=True)
        ]
        peak = calibration.measure_cross_scan_peak(*fits)
        counts = calibration.select_diode_counts(
            band.calibrator_dataset, solution, diode
        )
        phase = measure_xy_phase(
            solution["counts"] if counts is None else counts, peak["frequency"]
        )
        datasets = [arm.astronomy_dataset for arm in arms]
        arm_angles = u.Quantity(
            [
                mean_angle(angle_in_degrees(ds["PARALLACTIC_ANGLE"]).to_numpy() * u.deg)
                for ds in datasets
            ]
        )
        parallactic = float(mean_angle(arm_angles).to_value(u.deg))
        peaks = xr.Dataset(
            {
                name: peak[name]
                .expand_dims(time=[0.0], bin=[0])
                .transpose("time", "polarisation", "frequency", "bin")
                .assign_attrs(units="Jy")
                for name in ("peak", "peak_error")
            },
            coords={"PARALLACTIC_ANGLE": ("time", [parallactic])},
        )
        stokes = convert_to_stokes(
            peaks.rename(peak="data"), phase, feed_angle, leakage
        )
        # Each Stokes parameter is a sum of two products, so its error is
        # about sqrt(2) times theirs.
        error = np.sqrt(2) * peaks["peak_error"].median("polarisation")
        bands.append(
            xr.Dataset(
                {
                    "stokes": stokes["data"].isel(time=0, bin=0, drop=True),
                    "stokes_error": error.isel(time=0, bin=0, drop=True).broadcast_like(
                        stokes["data"].isel(time=0, bin=0, drop=True)
                    ),
                }
            )
        )
    first_data = first.beams[0].subbands[0].astronomy_dataset
    return (
        xr.concat(bands, dim="frequency")
        .sortby("frequency")
        .assign_attrs(
            source=source.name,
            telescope=first.metadata.telescope or "Parkes",
            mjd=float(first_data["time"].mean()),
            parallactic_angle=parallactic,
            azimuth=float(
                mean_angle(
                    angle_in_degrees(first_data["AZIMUTH_ANGLE"]).to_numpy() * u.deg
                ).to_value(u.deg)
            ),
            elevation=float(angle_in_degrees(first_data["ELEVATION_ANGLE"]).mean()),
            feed_angle=feed_angle.to_value(u.deg),
        )
    )


def measure_leakage(
    stokes: xr.Dataset, width: int | Quantity | None = 64 * u.MHz, clip: float = 5.0
) -> xr.DataArray:
    """Instrumental polarisation in the feed frame, from an unpolarised source.

    The leakage is fixed to the feed, so it is measured there: the source's
    Stokes parameters are rotated back by the parallactic and feed angles and
    divided by Stokes I, then smoothed in frequency (:func:`smooth_leakage`).
    Pass the result as ``leakage`` to :func:`convert_to_stokes`,
    :func:`measure_source_stokes` or ``to_stokes``. It should come from the
    same session as the data it corrects.

    Args:
        stokes (xr.Dataset): :func:`measure_source_stokes` of an unpolarised source,
            without a leakage correction.
        width (int | Quantity, optional): See :func:`smooth_leakage`. None
            keeps each channel's own value. Defaults to 64 MHz.
        clip (float, optional): See :func:`smooth_leakage`. Defaults to 5.

    Returns:
        xr.DataArray: Fractional Q, U and V in the feed frame (polarisation,
        frequency).
    """
    data = stokes["stokes"]
    total = data.sel(polarisation="I", drop=True)
    angle = np.deg2rad(stokes.attrs["parallactic_angle"] + stokes.attrs["feed_angle"])
    sky_linear = data.sel(polarisation="Q", drop=True) + 1j * data.sel(
        polarisation="U", drop=True
    )
    feed_linear = np.conj(sky_linear * np.exp(-2j * angle)) / total
    leakage: xr.DataArray = xr.concat(
        [
            feed_linear.real,
            feed_linear.imag,
            data.sel(polarisation="V", drop=True) / total,
        ],
        dim=xr.DataArray(["Q", "U", "V"], dims="polarisation"),
    )
    leakage = leakage.transpose("polarisation", "frequency")
    if width is not None:
        leakage = smooth_leakage(leakage, width, clip)
    return leakage.assign_attrs(
        source=stokes.attrs.get("source", ""), mjd=stokes.attrs.get("mjd")
    )


def smooth_leakage(
    leakage: xr.DataArray, width: int | Quantity = 64 * u.MHz, clip: float = 5.0
) -> xr.DataArray:
    """Running median of the leakage in frequency, without outliers or gaps.

    Channels more than ``clip`` robust standard deviations from a first
    running median (e.g. RFI) are dropped, the running median is taken again,
    and channels left without a value are interpolated from their neighbours.

    Args:
        leakage (xr.DataArray): Leakage (polarisation, frequency).
        width (int | Quantity, optional): Width of the running median, as a
            number of channels or a frequency width. Defaults to 64 MHz.
        clip (float, optional): Outlier threshold. Defaults to 5.

    Returns:
        xr.DataArray: The smoothed leakage, with a value in every channel.

    Raises:
        TypeError: If ``width`` is a plain float.
    """
    n = samples_per_width(leakage.to_dataset(name="leakage"), "frequency", width)

    def running_median(values: xr.DataArray) -> xr.DataArray:
        return values.rolling(frequency=n, center=True, min_periods=1).median()

    residual = leakage - running_median(leakage)
    sigma = 1.4826 * abs(residual).median("frequency")
    smoothed = running_median(leakage.where(abs(residual) <= clip * sigma))
    frequency = smoothed["frequency"].to_numpy()
    filled = [
        np.interp(frequency, frequency[np.isfinite(row)], row[np.isfinite(row)])
        if np.isfinite(row).any()
        else row
        for row in smoothed.transpose("polarisation", "frequency").to_numpy()
    ]
    return smoothed.transpose("polarisation", "frequency").copy(data=np.array(filled))


def _rm_synthesis_peak(
    frequency_hz: NDArray[np.float64],
    fractional: NDArray[np.complex128],
    error: NDArray[np.float64],
    reference_sq: float,
    max_rotation_measure: float,
) -> dict[str, float]:
    from rm_lite.tools_1d.rmsynth import run_rmsynth  # noqa: PLC0415 optional

    result = run_rmsynth(
        frequency_hz,
        fractional,
        (error * (1 + 1j)).astype(np.complex128),
        phi_max_radm2=max_rotation_measure,
        lam_sq_0_m2=reference_sq,
        ignore_stokes_i=True,
    )
    row: dict[str, float] = result.fdf_parameters.to_dicts()[0]
    return row


def fit_rotation_measure(
    stokes: xr.Dataset,
    reference_frequency: Quantity,
    max_rotation_measure: float = 1000.0,
    clip: float = 5.0,
) -> dict[str, float]:
    """Rotation measure and angle of a source from the peak of its Faraday spectrum.

    Runs RM synthesis with rm-lite (``pip install sdhdf[polarisation]``) on the
    fractional polarisation, drops channels more than ``clip`` times the
    median absolute residual from the peak (e.g. RFI) and runs it again.

    Args:
        stokes (xr.Dataset): Result of :func:`measure_source_stokes`.
        reference_frequency (Quantity): Frequency to give the angle at.
        max_rotation_measure (float, optional): Largest rotation measure
            searched, in rad/m2. Defaults to 1000.
        clip (float, optional): Outlier threshold. Defaults to 5.

    Returns:
        dict: ``rotation_measure`` and its error (rad/m2), ``angle`` at
        ``reference_frequency`` east of north and its error (deg), and the
        linearly polarised ``fraction`` at the peak.
    """
    try:
        import rm_lite  # noqa: F401, PLC0415 optional
    except ImportError as missing:
        msg = "Install rm-lite for RM synthesis: pip install sdhdf[polarisation]"
        raise ImportError(msg) from missing
    data = stokes["stokes"]
    frequency = data["frequency"].to_numpy() * parse_unit(
        data["frequency"].attrs.get("units"), "MHz"
    )
    wavelength_sq = (speed_of_light / frequency).to_value(u.m) ** 2
    reference_sq = float((speed_of_light / reference_frequency).to_value(u.m) ** 2)
    total = data.sel(polarisation="I").to_numpy()
    fractional = (
        data.sel(polarisation="Q") + 1j * data.sel(polarisation="U")
    ).to_numpy() / total
    error = stokes["stokes_error"].sel(polarisation="Q").to_numpy() / total
    good = np.isfinite(fractional) & (error > 0) & (total > 0)
    frequency_hz = frequency.to_value(u.Hz)[good]
    fractional, error = fractional[good], error[good]
    peak = _rm_synthesis_peak(
        frequency_hz, fractional, error, reference_sq, max_rotation_measure
    )
    model = (peak["peak_q_fit"] + 1j * peak["peak_u_fit"]) * np.exp(
        2j * peak["peak_rm_fit"] * (wavelength_sq[good] - reference_sq)
    )
    residual = np.abs(fractional - model)
    keep = residual < clip * np.median(residual)
    peak = _rm_synthesis_peak(
        frequency_hz[keep],
        fractional[keep],
        error[keep],
        reference_sq,
        max_rotation_measure,
    )
    return {
        "rotation_measure": peak["peak_rm_fit"],
        "rotation_measure_error": peak["peak_rm_fit_error"],
        "angle": peak["peak_pa_fit_deg"],
        "angle_error": peak["peak_pa_fit_deg_error"],
        "fraction": peak["peak_pi_fit"],
    }


def measure_channel_angle_offsets(
    stokes: xr.Dataset, source: Source, ionospheric_rotation_measure: float
) -> xr.Dataset:
    """Polarisation angle error in each channel, against a source's models.

    The ionospheric rotation is taken off the measured angle, which is then
    compared with the model that
    :meth:`~sdhdf.skymodel.Source.choose_polarisation_models` picks for each
    channel.

    Args:
        stokes (xr.Dataset): :func:`measure_source_stokes` result.
        source (Source): The source, with polarisation models.
        ionospheric_rotation_measure (float): Ionospheric rotation measure
            (rad/m2) during the scan.

    Returns:
        xr.Dataset: For each frequency, the ``offset`` (measured - model, deg,
        in [-90, 90)) and its ``offset_error``, the measured and model
        ``fraction`` and ``model_fraction``, and ``model``, the index into
        ``source.polarisation`` (-1 where no model covers the channel).
    """
    data = stokes["stokes"]
    frequency = data["frequency"].to_numpy() * parse_unit(
        data["frequency"].attrs.get("units"), "MHz"
    )
    q, u_stokes, total = (data.sel(polarisation=p).to_numpy() for p in "QUI")
    polarised = np.hypot(q, u_stokes)
    error = stokes["stokes_error"].sel(polarisation="Q").to_numpy()
    wavelength_sq = (speed_of_light / frequency).to_value(u.m) ** 2
    measured = np.degrees(
        0.5 * np.arctan2(u_stokes, q) - ionospheric_rotation_measure * wavelength_sq
    )
    chosen = source.choose_polarisation_models(frequency, stokes.attrs.get("mjd"))
    model_angle = np.full(frequency.shape, np.nan)
    model_fraction = np.full(frequency.shape, np.nan)
    for index in np.unique(chosen[chosen >= 0]):
        here = chosen == index
        model = source.polarisation[index]
        model_angle[here] = model.angle_at(frequency[here]).to_value(u.deg)
        model_fraction[here] = model.fraction_at(frequency[here])
    dims = data.sel(polarisation="I").dims
    return xr.Dataset(
        {
            "offset": (dims, (measured - model_angle + 90) % 180 - 90),
            "offset_error": (dims, np.degrees(0.5 * error / polarised)),
            "fraction": (dims, polarised / total),
            "model_fraction": (dims, model_fraction),
            "model": (dims, chosen),
        },
        coords={"frequency": data["frequency"]},
    )


def summarise_angle_offsets(
    channels: xr.Dataset, clip: float = 5.0
) -> dict[str, float]:
    """Weighted mean of channel angle offsets, and their slope in wavelength squared.

    Channels more than ``clip`` times the median absolute deviation from the
    median offset (e.g. RFI) are left out. A slope means the measured and
    model rotation measures differ, from the ionosphere or the model.

    Args:
        channels (xr.Dataset): Channels of :func:`measure_channel_angle_offsets`.
        clip (float, optional): Outlier threshold. Defaults to 5.

    Returns:
        dict: ``offset`` and ``offset_error`` (deg, the error scaled up by the
        scatter), ``residual_rotation_measure`` (rad/m2), the median
        ``fraction`` and ``model_fraction``, the ``minimum_frequency`` and
        ``maximum_frequency`` used and their number, ``channels``.
    """
    offset = channels["offset"].to_numpy()
    error = channels["offset_error"].to_numpy()
    good = np.isfinite(offset) & np.isfinite(error) & (error > 0)
    if not good.any():
        names = (
            "offset",
            "offset_error",
            "residual_rotation_measure",
            "fraction",
            "model_fraction",
            "minimum_frequency",
            "maximum_frequency",
        )
        return dict.fromkeys(names, np.nan) | {"channels": 0}
    # Centre on the circular mean so that clipping and fitting do not straddle the wrap
    centre = np.degrees(0.5 * np.angle(np.mean(np.exp(2j * np.radians(offset[good])))))
    offset = (offset - centre + 90) % 180 - 90 + centre
    deviation = np.abs(offset - np.median(offset[good]))
    good &= deviation <= clip * np.median(deviation[good])
    weight = 1 / error[good] ** 2
    mean = float(np.sum(weight * offset[good]) / np.sum(weight))
    n = int(good.sum())
    scatter = np.sum(weight * (offset[good] - mean) ** 2) / max(n - 1, 1)
    frequency = channels["frequency"].to_numpy()[good]
    residual_rm = np.nan
    if n > 2:
        wavelength_sq = (
            speed_of_light
            / (frequency * parse_unit(channels["frequency"].attrs.get("units"), "MHz"))
        ).to_value(u.m) ** 2
        slope = np.polyfit(wavelength_sq, offset[good], 1, w=np.sqrt(weight))[0]
        residual_rm = float(np.radians(slope))
    return {
        "offset": (mean + 90) % 180 - 90,
        "offset_error": float(np.sqrt(max(scatter, 1.0) / np.sum(weight))),
        "residual_rotation_measure": residual_rm,
        "fraction": float(np.median(channels["fraction"].to_numpy()[good])),
        "model_fraction": float(np.median(channels["model_fraction"].to_numpy()[good])),
        "minimum_frequency": float(frequency.min()),
        "maximum_frequency": float(frequency.max()),
        "channels": n,
    }


def measure_angle_offsets(
    measurements: Sequence[xr.Dataset],
    sky: SkyModel,
    ionospheric_rotation_measures: Sequence[float] | None = None,
    clip: float = 5.0,
    **iono_kwargs: Any,
) -> pd.DataFrame:
    """Measure the polarisation angle error with sources of known polarisation.

    Each source is compared with its models channel by channel
    (:func:`measure_channel_angle_offsets`) after taking off the ionospheric
    rotation, and the channels of each model are averaged
    (:func:`summarise_angle_offsets`). Pass the median ``offset`` to
    :meth:`sdhdf.sdhdf.SDHDF.to_stokes` as ``angle_offset``, or store it in
    the solutions with :func:`add_polarisation_calibration`.

    Args:
        measurements (Sequence): :func:`measure_source_stokes` results.
        sky (SkyModel): Sky model with polarisation models for each source.
        ionospheric_rotation_measures (Sequence[float], optional): Ionospheric
            rotation measure (rad/m2) for each measurement. Defaults to
            computing them with :func:`compute_ionospheric_rotation_measure`.
        clip (float, optional): See :func:`summarise_angle_offsets`.
        **iono_kwargs: Passed to spinifex, e.g. ``output_directory``.

    Returns:
        pd.DataFrame: One row per measurement and model used, with the
        source, the model's ``reference`` and ``model_rotation_measure``, the ``ionospheric_rotation_measure`` and
        the columns of :func:`summarise_angle_offsets`.
    """
    if ionospheric_rotation_measures is None:
        ionospheric_rotation_measures = [
            _compute_scan_ionosphere(stokes, **iono_kwargs) for stokes in measurements
        ]
    rows = []
    for stokes, rm_ion in zip(measurements, ionospheric_rotation_measures, strict=True):
        source = sky.source(stokes.attrs["source"])
        if not source.polarisation:
            msg = f"No polarisation model for {source.name}"
            raise ValueError(msg)
        channels = measure_channel_angle_offsets(stokes, source, rm_ion)
        used = np.unique(channels["model"].to_numpy())
        if not (used >= 0).any():
            logger.warning(
                f"No polarisation model of {source.name} covers the measured frequencies"
            )
        for index in used[used >= 0]:
            model = source.polarisation[index]
            rm = getattr(model, "rotation_measure", None)
            rows.append(
                {
                    "source": source.name,
                    "reference": model.reference,
                    "mjd": stokes.attrs["mjd"],
                    "parallactic_angle": stokes.attrs["parallactic_angle"],
                    **summarise_angle_offsets(
                        channels.where(channels["model"] == index, drop=True), clip
                    ),
                    "ionospheric_rotation_measure": rm_ion,
                    "model_rotation_measure": None
                    if rm is None
                    else rm.to_value(u.rad / u.m**2),
                }
            )
    return pd.DataFrame(rows)


def _compute_scan_ionosphere(stokes: xr.Dataset, **iono_kwargs: Any) -> float:
    """Ionospheric rotation measure at the middle of a :func:`measure_source_stokes` scan."""
    middle = xr.Dataset(
        coords={
            "time": [stokes.attrs["mjd"]],
            "AZIMUTH_ANGLE": ("time", [stokes.attrs["azimuth"]]),
            "ELEVATION_ANGLE": ("time", [stokes.attrs["elevation"]]),
        }
    )
    location = EarthLocation.of_site(stokes.attrs["telescope"])
    return float(
        compute_ionospheric_rotation_measure(middle, location, **iono_kwargs)[0]
    )


def add_polarisation_calibration(
    solutions: Mapping[tuple[str, str], xr.Dataset],
    leakage: xr.DataArray,
    angle_offset: Quantity,
) -> dict[tuple[str, str], xr.Dataset]:
    """Store the leakage and angle offset in each flux solution.

    :meth:`sdhdf.sdhdf.SDHDF.to_stokes` then applies them by default.

    Args:
        solutions (Mapping): Flux solution for each (beam label, band label).
        leakage (xr.DataArray): From :func:`measure_leakage`.
        angle_offset (Quantity): Polarisation angle error, e.g. the median
            ``offset`` from :func:`measure_angle_offsets`.

    Returns:
        dict: Copies of the solutions with ``leakage`` (stokes, frequency)
        and the ``angle_offset`` (deg) attribute.
    """
    return {
        key: solution.assign(
            leakage=interpolate_to_frequency(leakage, solution["frequency"]).rename(
                polarisation="stokes"
            )
        ).assign_attrs(angle_offset=angle_offset.to_value(u.deg))
        for key, solution in solutions.items()
    }
