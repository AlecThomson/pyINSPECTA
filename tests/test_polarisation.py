from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
import xarray as xr

from sdhdf.polarisation import stokes_parameters, xy_phase
from sdhdf.writer import band_parameters_row

FREQUENCY = np.array([1400.0, 1401.0, 1402.0])


def _feed_data(aa, bb, cross, parallactic_angle, units="Jy"):
    """Feed products for each integration, with the given A-B cross product."""
    aa, bb, cross = (np.broadcast_to(x, FREQUENCY.shape) for x in (aa, bb, cross))
    products = np.stack([aa, bb, cross.real, cross.imag])
    data = np.repeat(products[None, :, :, None], len(parallactic_angle), axis=0)
    return xr.Dataset(
        {
            "data": (
                ("time", "polarisation", "frequency", "bin"),
                data,
                {"units": units},
            )
        },
        coords={
            "polarisation": ["AA", "BB", "CR", "CI"],
            "frequency": FREQUENCY,
            "PARALLACTIC_ANGLE": ("time", np.asarray(parallactic_angle, float)),
        },
    )


def _diode(phase):
    counts = np.stack(
        [np.ones(3), np.ones(3), np.full(3, np.cos(phase)), np.full(3, np.sin(phase))]
    )
    return xr.DataArray(
        counts,
        dims=("polarisation", "frequency"),
        coords={"polarisation": ["AA", "BB", "CR", "CI"], "frequency": FREQUENCY},
    )


def _stokes(ds, phase=0.0, feed_angle=45 * u.deg):
    result = stokes_parameters(ds, xy_phase(_diode(phase), ds["frequency"]), feed_angle)
    return {
        p: result["data"].sel(polarisation=p).isel(bin=0, frequency=0).to_numpy()
        for p in "IQUV"
    }


def test_receptor_a_points_along_feed_angle():
    # Power in A alone is linear polarisation at the receptor's position angle
    stokes = _stokes(_feed_data(1.0, 0.0, 0j, [0.0, 10.0, -30.0]))
    angle = 0.5 * np.degrees(np.arctan2(stokes["U"], stokes["Q"]))
    np.testing.assert_allclose(angle, [45.0, 55.0, 15.0])
    np.testing.assert_allclose(stokes["I"], 1.0)


def test_source_angle_is_fixed_on_the_sky():
    # A source at position angle chi, seen at several parallactic angles
    chi = np.deg2rad(-10.0)
    parallactic = np.deg2rad([-40.0, 0.0, 60.0])
    feed = np.conj(0.1 * np.exp(2j * chi) * np.exp(-2j * (parallactic + np.pi / 4)))
    phase = 0.7
    aa, bb = (1 + feed.real) / 2, (1 - feed.real) / 2
    cross = 0.5 * feed.imag * np.exp(1j * phase)
    stokes = {p: [] for p in "IQUV"}
    for a, b, c, q in zip(aa, bb, cross, np.degrees(parallactic), strict=True):
        for p, value in _stokes(_feed_data(a, b, c, [q]), phase=phase).items():
            stokes[p].append(value[0])
    np.testing.assert_allclose(stokes["Q"], 0.1 * np.cos(2 * chi), atol=1e-12)
    np.testing.assert_allclose(stokes["U"], 0.1 * np.sin(2 * chi), atol=1e-12)
    np.testing.assert_allclose(stokes["V"], 0.0, atol=1e-12)


def test_diode_phase_is_removed():
    phase = 1.2
    stokes = _stokes(_feed_data(0.5, 0.5, 0.25j * np.exp(1j * phase), [0.0]), phase)
    np.testing.assert_allclose(stokes["V"], 0.5)
    np.testing.assert_allclose([stokes["Q"], stokes["U"]], 0.0, atol=1e-12)


def test_needs_calibrated_cross_products():
    with pytest.raises(ValueError, match="Flux calibrate"):
        _stokes(_feed_data(1.0, 1.0, 0j, [0.0], units="counts"))
    no_cross = _feed_data(1.0, 1.0, 0j, [0.0]).sel(polarisation=["AA", "BB"])
    with pytest.raises(ValueError, match="AA, BB, CR and CI"):
        _stokes(no_cross)


def test_written_polarisation_type():
    ds = _feed_data(1.0, 1.0, 0j, [0.0])
    original = {"POLARISATION_TYPE": "AA,BB,CR,CI"}
    assert band_parameters_row("b", ds, original)["POLARISATION_TYPE"] == "AA,BB,CR,CI"
    stokes = stokes_parameters(ds, xy_phase(_diode(0.0), ds["frequency"]))
    assert band_parameters_row("b", stokes, original)["POLARISATION_TYPE"] == "IQUV"
