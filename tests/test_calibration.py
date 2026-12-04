from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from conftest import data_path

from sdhdf import SDHDF, calibration
from sdhdf.skymodel import FluxModel, Source

SOURCE = Source(
    "test",
    SkyCoord("04:08:20.38", "-65:45:09.1", unit=(u.hourangle, u.deg)),
    flux=(FluxModel(1 * u.GHz, (20.0,), log=False),),
)
FREQUENCY = np.arange(1344.25, 1472, 0.5)
# Beam FWHM times frequency, arcmin MHz
BEAM = 20000.0


def _positions(east, north):
    pointing = SOURCE.position.spherical_offsets_by(east * u.arcmin, north * u.arcmin)
    ra = pointing.ra.to_string(unit=u.hourangle, sep=":", precision=3)
    dec = pointing.dec.to_string(sep=":", precision=2, alwayssign=True)
    return ra, dec


def make_scan(direction, true_offset=(0.0, 0.0), across=0.0, gain=100.0, seed=1):
    """A synthetic arm through SOURCE with AA and BB gains in counts per Jy."""
    rng = np.random.default_rng(seed)
    along = np.linspace(-60, 60, 400)
    direction = np.asarray(direction, dtype=float)
    normal = np.array([-direction[1], direction[0]])
    east, north = (along[:, None] * direction + across * normal).T
    ra, dec = _positions(east, north)
    fwhm = BEAM / FREQUENCY
    distance_sq = (east[:, None] - true_offset[0]) ** 2 + (
        north[:, None] - true_offset[1]
    ) ** 2
    beam = np.exp(-4 * np.log(2) * distance_sq / fwhm**2)
    flux = SOURCE.flux_density(FREQUENCY * u.MHz).to_value(u.Jy)
    gains = np.array([gain, 0.8 * gain, 0, 0])[None, :, None]
    data = gains * (flux * beam / 2)[:, None, :] + 1000 + 0.01 * along[:, None, None]
    data = data + rng.normal(0, 0.5, data.shape)
    return xr.Dataset(
        {
            "data": (("time", "polarisation", "frequency", "bin"), data[..., None]),
            "flags": (
                ("time", "frequency"),
                np.zeros((along.size, FREQUENCY.size), bool),
            ),
            "weights": (("time", "frequency"), np.ones((along.size, FREQUENCY.size))),
        },
        coords={
            "time": 61061 + np.arange(along.size) / 86400,
            "polarisation": ["AA", "BB", "CR", "CI"],
            "frequency": ("frequency", FREQUENCY, {"units": "MHz"}),
            "RIGHT_ASCENSION": ("time", ra),
            "DECLINATION": ("time", dec),
        },
    )


def make_cold_sky(diode_jy=1.4, gain=100.0):
    """Calibrator data of a cold-sky pointing, with a 1 MHz diode grid."""
    frequency = np.arange(1344.5, 1472, 1.0)
    n_time = 5
    off = np.full((n_time, 4, frequency.size, 1), 1000.0)
    step = np.array([gain, 0.8 * gain, 0, 0]) * diode_jy
    on = off + step[None, :, None, None]
    shape = (n_time, frequency.size)
    return xr.Dataset(
        {
            "on": (("time", "polarisation", "frequency", "bin"), on),
            "off": (("time", "polarisation", "frequency", "bin"), off),
            "flags": (("time", "frequency"), np.zeros(shape, bool)),
            "weights": (("time", "frequency"), np.ones(shape)),
        },
        coords={
            "time": 61061 + np.arange(n_time) / 86400,
            "polarisation": ["AA", "BB", "CR", "CI"],
            "frequency": ("frequency", frequency, {"units": "MHz"}),
        },
    )


def test_scan_offsets():
    scan = make_scan((0.0, 1.0), across=2.0)
    along, across, direction = calibration.scan_offsets(scan, SOURCE.position)
    assert direction == pytest.approx([0, 1], abs=1e-3)
    assert along[[0, -1]] == pytest.approx([-60, 60], abs=0.01)
    assert np.median(across) == pytest.approx(2.0, abs=0.01)


def test_fit_cross_scan():
    fit = calibration.fit_cross_scan(make_scan((1.0, 0.0)), SOURCE.position)
    flux = 20.0
    assert fit["amplitude"].sel(polarisation="AA").values == pytest.approx(
        100 * flux / 2, rel=2e-3
    )
    assert fit["amplitude"].sel(polarisation="BB").values == pytest.approx(
        80 * flux / 2, rel=2e-3
    )
    assert fit["fwhm"].values == pytest.approx(BEAM / FREQUENCY, rel=2e-3)
    assert fit["centre"].values == pytest.approx(0, abs=0.05)


def test_fit_ignores_flagged_rfi():
    scan = make_scan((1.0, 0.0))
    scan["data"][100:110, :, 20:40] += 1e5
    scan["flags"][100:110, 20:40] = True
    fit = calibration.fit_cross_scan(scan, SOURCE.position)
    assert fit["amplitude"].sel(polarisation="AA").values == pytest.approx(
        1000, rel=2e-3
    )


def test_cross_scan_peak_corrects_pointing():
    offset = (2.0, -1.5)
    first = calibration.fit_cross_scan(make_scan((1.0, 0.0), offset), SOURCE.position)
    second = calibration.fit_cross_scan(
        make_scan((0.0, 1.0), offset, seed=2), SOURCE.position
    )
    # Each arm misses the source, so sees less than the peak
    assert first["amplitude"].sel(polarisation="AA").values.max() < 990
    peak = calibration.cross_scan_peak(first, second)
    assert peak["peak"].sel(polarisation="AA").values == pytest.approx(1000, rel=3e-3)
    assert peak["offset_east"].values == pytest.approx(offset[0], abs=0.05)
    assert peak["offset_north"].values == pytest.approx(offset[1], abs=0.05)
    fwhm = (BEAM / FREQUENCY * u.arcmin).to_value(u.rad)
    expected = np.pi / (4 * np.log(2)) * fwhm**2
    assert peak["beam_solid_angle"].values == pytest.approx(expected, rel=5e-3)


def test_parallel_arms():
    first = calibration.fit_cross_scan(make_scan((1.0, 0.0)), SOURCE.position)
    with pytest.raises(ValueError, match="parallel"):
        calibration.cross_scan_peak(first, first)


def test_noise_diode_counts():
    counts = calibration.noise_diode_counts(make_cold_sky(diode_jy=1.4))
    assert counts.sel(polarisation="AA").values == pytest.approx(140)
    assert counts.sel(polarisation="BB").values == pytest.approx(112)


def test_noise_diode_flux():
    solution = calibration.noise_diode_flux(
        make_scan((1.0, 0.0), (1.0, 1.0)),
        make_scan((0.0, 1.0), (1.0, 1.0), seed=2),
        make_cold_sky(diode_jy=1.4),
        SOURCE,
        assume="gain",
    )
    # The scans are averaged onto the diode's 1 MHz channels
    assert solution.sizes["frequency"] == 128
    diode = solution["noise_diode"].sel(polarisation=["AA", "BB"])
    assert diode.values == pytest.approx(1.4, rel=3e-3)
    assert solution.attrs["calibrator"] == "test"


def _solution():
    return calibration.noise_diode_flux(
        make_scan((1.0, 0.0)),
        make_scan((0.0, 1.0), seed=2),
        make_cold_sky(diode_jy=1.4),
        SOURCE,
        assume="gain",
    )


def _target(gain=100.0, flux=3.0):
    """Off-source sky of 1000 counts plus an unpolarised source of ``flux`` Jy."""
    scan = make_scan((1.0, 0.0), gain=gain)
    gains = np.array([gain, 0.8 * gain, 0, 0])[None, :, None, None]
    data = 1000 * gains / gain + gains * flux / 2
    return scan.assign(
        data=scan["data"].copy(data=np.broadcast_to(data, scan["data"].shape))
    )


def test_apply_flux_calibration_jy():
    calibrated = calibration.apply_flux_calibration(_target(), _solution())
    data = calibrated["data"].isel(bin=0)
    total = (data.sel(polarisation="AA") + data.sel(polarisation="BB")).values
    sky = 1000 / 100 + 1000 / 100  # the 1000 count baseline in Jy
    assert total == pytest.approx(3.0 + sky, rel=5e-3)
    assert calibrated["data"].attrs["units"] == "Jy"


def test_apply_flux_calibration_tracks_gain_with_diode():
    # Gain halved since calibration, and the diode on during the observation
    target = _target(gain=50.0)
    cold = make_cold_sky(diode_jy=1.4, gain=50.0)
    step = cold["on"] - cold["off"]
    target["data"] = target["data"] + 0.5 * step.isel(time=0).interp(
        frequency=target["frequency"], kwargs={"fill_value": "extrapolate"}
    )
    calibrated = calibration.apply_flux_calibration(
        target, _solution(), calibrator=cold
    )
    aa = calibrated["data"].sel(polarisation="AA").values
    # 1000 counts of sky is 20 Jy at the new gain
    assert aa == pytest.approx(1000 / 50 + 1.5, rel=5e-3)


def test_apply_flux_calibration_kelvin():
    solution = _solution()
    jy = calibration.apply_flux_calibration(_target(), solution)["data"]
    kelvin = calibration.apply_flux_calibration(_target(), solution, unit="K")["data"]
    fwhm = (BEAM / FREQUENCY) * u.arcmin
    solid_angle = np.pi / (4 * np.log(2)) * fwhm**2
    expected = (1 * u.Jy).to(
        u.K,
        equivalencies=u.brightness_temperature(
            FREQUENCY * u.MHz, beam_area=solid_angle
        ),
    )
    ratio = (kelvin / jy).sel(polarisation="AA").isel(bin=0, time=0).values
    assert ratio == pytest.approx(expected.value, rel=5e-3)


def test_unknown_unit():
    with pytest.raises(ValueError, match="Unknown unit"):
        calibration.apply_flux_calibration(_target(), _solution(), unit="mJy")


def test_diode_off_despite_calibrator_data():
    # Calibrator data recorded but the diode not switching
    cold = make_cold_sky(diode_jy=0.0)
    calibrated = calibration.apply_flux_calibration(
        _target(), _solution(), calibrator=cold
    )
    aa = calibrated["data"].sel(polarisation="AA").values
    assert aa == pytest.approx(1000 / 100 + 1.5, rel=5e-3)


def test_assume_is_required():
    with pytest.raises(TypeError):
        calibration.noise_diode_flux(  # type: ignore[call-arg]
            make_scan((1.0, 0.0)), make_scan((0.0, 1.0)), make_cold_sky(), SOURCE
        )
    with pytest.raises(ValueError, match="assume"):
        calibration.noise_diode_flux(
            make_scan((1.0, 0.0)),
            make_scan((0.0, 1.0)),
            make_cold_sky(),
            SOURCE,
            assume="tsys",
        )


def test_gain_change_between_calibrator_and_reference(caplog):
    # Calibrator scanned at twice the gain of the diode reference
    scans = (
        make_scan((1.0, 0.0), gain=200.0),
        make_scan((0.0, 1.0), gain=200.0, seed=2),
    )
    # The diode reference at half the gain: 500 counts off-source, 140 for the diode
    cold = make_cold_sky(diode_jy=1.4, gain=100.0)
    cold["off"][:] = 500.0
    cold["on"] = cold["off"] + (make_cold_sky(diode_jy=1.4)["on"] - 1000.0)

    gain = calibration.noise_diode_flux(*scans, cold, SOURCE, assume="gain")
    assert "Off-source power differs" in caplog.text
    assert gain["system_power_ratio"].sel(
        polarisation="AA"
    ).to_numpy() == pytest.approx(2, rel=1e-3)
    assert gain["noise_diode"].sel(polarisation="AA").to_numpy() == pytest.approx(
        0.7, rel=5e-3
    )

    tsys = calibration.noise_diode_flux(
        *scans, cold, SOURCE, assume="system_temperature"
    )
    assert tsys["noise_diode"].sel(polarisation="AA").to_numpy() == pytest.approx(
        1.4, rel=5e-3
    )
    assert tsys.attrs["assume"] == "system_temperature"


def test_diode_override():
    cold = make_cold_sky(diode_jy=1.4, gain=50.0)
    # diode=False ignores the calibrator data and uses the calibration gain
    ignored = calibration.apply_flux_calibration(
        _target(), _solution(), calibrator=cold, diode=False
    )
    aa = ignored["data"].sel(polarisation="AA").to_numpy()
    assert aa == pytest.approx(1000 / 100 + 1.5, rel=5e-3)
    with pytest.raises(ValueError, match="no diode signal"):
        calibration.apply_flux_calibration(
            _target(), _solution(), calibrator=make_cold_sky(diode_jy=0.0), diode=True
        )
    with pytest.raises(ValueError, match="no calibrator data"):
        calibration.apply_flux_calibration(_target(), _solution(), diode=True)


def test_system_power():
    obs = SDHDF.from_file(data_path("sdhdf_v4.0.hdf"))
    table = calibration.system_power([obs, obs])
    n_bands = len(obs.subbands)
    assert len(table) == 2 * n_bands
    assert table["AA_ratio"].isna().sum() == n_bands
    assert table["AA_ratio"].dropna().to_numpy() == pytest.approx(1)
