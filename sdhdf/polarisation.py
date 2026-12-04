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

from typing import Any

import astropy.units as u
import numpy as np
import xarray as xr
from astropy.constants import c as speed_of_light
from astropy.coordinates import AltAz, EarthLocation
from astropy.time import Time
from astropy.units import Quantity

from sdhdf.calibration import interp_frequency


def xy_phase(diode_counts: xr.DataArray, frequency: xr.DataArray) -> xr.DataArray:
    """Phase between the receptors from the noise diode's cross product.

    Args:
        diode_counts (xr.DataArray): Diode on - off signal with ``CR`` and
            ``CI`` (polarisation, frequency).
        frequency (xr.DataArray): Channels to evaluate at.

    Returns:
        xr.DataArray: Phase in radians (frequency).
    """
    cross = interp_frequency(
        diode_counts.sel(polarisation=["CR", "CI"]), frequency
    ).transpose("polarisation", "frequency")
    phase: xr.DataArray = xr.apply_ufunc(
        np.arctan2,
        cross.sel(polarisation="CI", drop=True),
        cross.sel(polarisation="CR", drop=True),
    )
    return phase.assign_attrs(units="rad")


def stokes_parameters(
    astronomy: xr.Dataset,
    phase: xr.DataArray,
    feed_angle: Quantity = 45 * u.deg,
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
            ``PARALLACTIC_ANGLE`` coordinate in degrees.
        phase (xr.DataArray): Instrumental phase from :func:`xy_phase`.
        feed_angle (Quantity, optional): Position angle of receptor A from
            the vertical, north through east. Defaults to 45 deg.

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
    angle = np.deg2rad(astronomy["PARALLACTIC_ANGLE"]) + feed_angle.to_value(u.rad)
    # A mirror image of the feed frame, rotated onto the sky
    sky_linear = np.conj(feed_linear) * np.exp(2j * angle)
    stokes = xr.concat(
        [aa + bb, sky_linear.real, sky_linear.imag, 2 * cross.imag],
        dim=xr.DataArray(["I", "Q", "U", "V"], dims="polarisation"),
    )
    stokes = stokes.transpose(*data.dims).astype(data.dtype).assign_attrs(data.attrs)
    return astronomy.drop_dims("polarisation").assign(data=stokes)


def ionospheric_rotation_measure(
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
            ``ELEVATION_ANGLE`` coordinates in degrees, and time in MJD.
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
        az=astronomy["AZIMUTH_ANGLE"].to_numpy() * u.deg,
        alt=astronomy["ELEVATION_ANGLE"].to_numpy() * u.deg,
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
    frequency = data["frequency"].to_numpy() * u.Unit(
        data["frequency"].attrs.get("units", "MHz")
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
