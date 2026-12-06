from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from conftest import data_path
from test_calibration import make_cold_sky, make_scan, synthetic_source

from sdhdf import SDHDF
from sdhdf.calibration import interpolate_to_frequency, measure_noise_diode_flux
from sdhdf.polarisation import (
    add_polarisation_calibration,
    compute_ionospheric_rotation_measure,
    convert_to_stokes,
    fit_rotation_measure,
    measure_angle_offsets,
    measure_channel_angle_offsets,
    measure_leakage,
    measure_source_stokes,
    measure_xy_phase,
    remove_faraday_rotation,
    smooth_leakage,
)
from sdhdf.sdhdf import Beam, SubBand
from sdhdf.skymodel import (
    PolarisationModel,
    SkyModel,
    Source,
    TabulatedPolarisation,
)
from sdhdf.writer import band_parameters_row


def three_channels():
    """Frequencies of the small synthetic bands, in MHz."""
    return np.array([1400.0, 1401.0, 1402.0])


def _feed_data(aa, bb, cross, parallactic_angle, units="Jy"):
    """Feed products for each integration, with the given A-B cross product."""
    aa, bb, cross = (
        np.broadcast_to(x, three_channels().shape) for x in (aa, bb, cross)
    )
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
            "frequency": three_channels(),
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
        coords={
            "polarisation": ["AA", "BB", "CR", "CI"],
            "frequency": three_channels(),
        },
    )


def test_xy_phase_fills_flagged_diode_channels():
    frequency = np.arange(704.5, 832, 1.0)
    expected = 0.3 + 2 * np.pi * 0.021 * frequency  # a 21 ns XY delay
    ones = np.ones_like(frequency)
    counts = np.stack([ones, ones, np.cos(expected), np.sin(expected)])
    counts[2:, 40:60] = np.nan  # 20 MHz of flagged diode channels
    diode = xr.DataArray(
        counts,
        dims=("polarisation", "frequency"),
        coords={
            "polarisation": ["AA", "BB", "CR", "CI"],
            "frequency": ("frequency", frequency, {"units": "MHz"}),
        },
    )
    phase = measure_xy_phase(diode, diode["frequency"]).to_numpy()
    np.testing.assert_allclose(np.angle(np.exp(1j * (phase - expected))), 0, atol=1e-9)


def test_xy_phase_warns_above_3_ghz(caplog):
    frequency = xr.DataArray([2900.0, 3100.0], dims="frequency", attrs={"units": "MHz"})
    measure_xy_phase(_diode(0.0), frequency.isel(frequency=[0]))
    assert "circularly polarised" not in caplog.text
    measure_xy_phase(_diode(0.0), frequency)
    assert "circularly polarised above about 3 GHz (2900-3100 MHz here)" in caplog.text
    caplog.clear()
    # The unit comes from the coordinate
    measure_xy_phase(_diode(0.0), (frequency / 1000).assign_attrs(units="GHz"))
    assert "(2900-3100 MHz here)" in caplog.text


def _stokes(ds, phase=0.0, feed_angle=45 * u.deg):
    result = convert_to_stokes(
        ds, measure_xy_phase(_diode(phase), ds["frequency"]), feed_angle
    )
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
    # The parallactic angle is read in the unit the file records
    radians = np.deg2rad([0.0, 10.0, -30.0])
    ds = _feed_data(1.0, 0.0, 0j, radians).assign_coords(
        PARALLACTIC_ANGLE=("time", radians, {"units": "rad"})
    )
    np.testing.assert_allclose(_stokes(ds)["U"], stokes["U"])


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
    stokes = convert_to_stokes(ds, measure_xy_phase(_diode(0.0), ds["frequency"]))
    assert band_parameters_row("b", stokes, original)["POLARISATION_TYPE"] == "IQUV"


def _stokes_data(q, u_stokes, time, frequency_mhz):
    shape = (len(time), 4, len(frequency_mhz), 1)
    data = np.zeros(shape)
    data[:, 0] = 1.0
    data[:, 1] = np.reshape(q, (-1, 1))
    data[:, 2] = np.reshape(u_stokes, (-1, 1))
    return xr.Dataset(
        {"data": (("time", "polarisation", "frequency", "bin"), data, {"units": "Jy"})},
        coords={
            "time": np.asarray(time, float),
            "polarisation": ["I", "Q", "U", "V"],
            "frequency": ("frequency", frequency_mhz, {"units": "MHz"}),
            "AZIMUTH_ANGLE": ("time", np.full(len(time), 10.0)),
            "ELEVATION_ANGLE": ("time", np.full(len(time), 40.0)),
        },
    )


def test_remove_faraday_rotation():
    frequency = np.array([1000.0, 2000.0])
    wavelength_sq = (299792458 / (frequency * 1e6)) ** 2
    rm = 3.0
    angle = rm * wavelength_sq
    ds = _stokes_data(np.cos(2 * angle), np.sin(2 * angle), [60000.0], frequency)
    derotated = remove_faraday_rotation(ds, xr.DataArray(rm))["data"].isel(bin=0)
    np.testing.assert_allclose(derotated.sel(polarisation="Q"), 1.0)
    np.testing.assert_allclose(derotated.sel(polarisation="U"), 0.0, atol=1e-12)
    np.testing.assert_allclose(derotated.sel(polarisation="I"), 1.0)


@pytest.fixture
def fake_spinifex(monkeypatch):
    """spinifex with a constant -2 rad/m2 ionosphere, recording its arguments."""
    calls = {}

    def fake_get_rm_from_altaz(loc, altaz, iono_model_name, **kwargs):
        calls.update(loc=loc, altaz=altaz, model=iono_model_name, **kwargs)
        n = len(altaz)
        return SimpleNamespace(rm=np.full(n, -2.0), rm_error=np.full(n, 0.1))

    get_rm = ModuleType("spinifex.get_rm")
    get_rm.__dict__["get_rm_from_altaz"] = fake_get_rm_from_altaz
    monkeypatch.setitem(sys.modules, "spinifex", ModuleType("spinifex"))
    monkeypatch.setitem(sys.modules, "spinifex.get_rm", get_rm)
    return calls


def test_ionospheric_rotation_measure(fake_spinifex, parkes):
    ds = _stokes_data(0.0, 0.0, [60000.0, 60000.01], np.array([1400.0]))
    rm = compute_ionospheric_rotation_measure(ds, parkes, prefix="cod")
    np.testing.assert_allclose(rm, -2.0)
    assert rm.attrs["rotation_measure_error"] == pytest.approx(0.1)
    assert fake_spinifex["model"] == "ionex"
    assert fake_spinifex["prefix"] == "cod"
    np.testing.assert_allclose(fake_spinifex["altaz"].alt.deg, 40.0)


def test_ionospheric_rotation_measure_needs_spinifex(monkeypatch, parkes):
    monkeypatch.setitem(sys.modules, "spinifex.get_rm", None)
    ds = _stokes_data(0.0, 0.0, [60000.0], np.array([1400.0]))
    with pytest.raises(ImportError, match="sdhdf\\[ionosphere\\]"):
        compute_ionospheric_rotation_measure(ds, parkes)


def test_correct_ionosphere_sdhdf(fake_spinifex, parkes):
    frequency = np.array([1000.0, 2000.0])
    wavelength_sq = (299792458 / (frequency * 1e6)) ** 2
    angle = -2.0 * wavelength_sq
    ds = _stokes_data(
        np.cos(2 * angle), np.sin(2 * angle), [60000.0, 60000.01], frequency
    )
    metadata = SDHDF.from_file(data_path("sdhdf_v4.0.hdf")).metadata
    sdhdf = SDHDF(metadata, [Beam("beam_0", [SubBand("band_0", "beam_0", ds)])])
    corrected = sdhdf.correct_ionosphere(parkes)
    data = corrected["beam_0"]["band_0"].astronomy_dataset["data"].isel(bin=0)
    np.testing.assert_allclose(data.sel(polarisation="Q"), 1.0)
    np.testing.assert_allclose(data.sel(polarisation="U"), 0.0, atol=1e-12)
    last = corrected.history.iloc[-1].to_numpy().astype(str)
    assert "sdhdf.correct_ionosphere" in last
    assert fake_spinifex["model"] == "ionex"


def test_leakage_is_removed_in_the_feed_frame():
    # An unpolarised source with 2% leakage into feed Q+iU and 1% into V, seen
    # at several parallactic angles
    leak = 0.02 * np.exp(1j * 0.4)
    stokes = {p: [] for p in "IQUV"}
    for q in (-60.0, 0.0, 45.0):
        aa, bb = (1 + leak.real) / 2, (1 - leak.real) / 2
        cross = 0.5 * (leak.imag + 1j * 0.01)
        leakage = xr.DataArray(
            [[leak.real] * 3, [leak.imag] * 3, [0.01] * 3],
            dims=("polarisation", "frequency"),
            coords={"polarisation": ["Q", "U", "V"], "frequency": three_channels()},
        )
        ds = _feed_data(aa, bb, cross, [q])
        result = convert_to_stokes(
            ds, measure_xy_phase(_diode(0.0), ds["frequency"]), leakage=leakage
        )
        for p in "IQUV":
            stokes[p].append(float(result["data"].sel(polarisation=p)[0, 0, 0]))
    np.testing.assert_allclose(stokes["I"], 1.0)
    np.testing.assert_allclose([stokes[p] for p in "QUV"], 0.0, atol=1e-12)


def _source_stokes(q, u_stokes, v, parallactic_angle, frequency=None):
    if frequency is None:
        frequency = three_channels()
    stokes = np.stack([np.ones_like(frequency), q, u_stokes, v])
    return xr.Dataset(
        {
            "stokes": (("polarisation", "frequency"), stokes),
            "stokes_error": (
                ("polarisation", "frequency"),
                np.full(stokes.shape, 0.01),
            ),
        },
        coords={"polarisation": ["I", "Q", "U", "V"], "frequency": frequency},
        attrs={
            "parallactic_angle": parallactic_angle,
            "feed_angle": 45.0,
            "mjd": 60000.0,
        },
    )


def test_instrumental_polarisation_round_trip():
    # Leakage measured on an unpolarised source removes itself
    leak = 0.02 * np.exp(1j * 0.4)
    q = 30.0
    angle = np.deg2rad(q + 45.0)
    sky = np.conj(leak) * np.exp(2j * angle)
    measured = _source_stokes(
        np.full(3, sky.real), np.full(3, sky.imag), np.full(3, 0.01), q
    )
    leakage = measure_leakage(measured)
    np.testing.assert_allclose(leakage.sel(polarisation="Q"), leak.real)
    np.testing.assert_allclose(leakage.sel(polarisation="U"), leak.imag)
    np.testing.assert_allclose(leakage.sel(polarisation="V"), 0.01)


def _polarised(rm, angle_deg, fraction, reference_mhz, frequency, offset_deg=0.0):
    wavelength_sq = (299792458 / (frequency * 1e6)) ** 2
    reference_sq = (299792458 / (reference_mhz * 1e6)) ** 2
    chi = np.deg2rad(angle_deg + offset_deg) + rm * (wavelength_sq - reference_sq)
    linear = fraction * np.exp(2j * chi)
    return linear.real, linear.imag


def test_fit_rotation_measure():
    pytest.importorskip("rm_lite")
    frequency = np.linspace(704.0, 4032.0, 800)
    q, uu = _polarised(-35.0, 20.0, 0.05, 1400.0, frequency)
    stokes = _source_stokes(q, uu, np.zeros_like(q), 0.0, frequency)
    # RFI in a few channels
    q[100:105] = 0.8
    fit = fit_rotation_measure(
        stokes.assign(
            stokes=stokes["stokes"].copy(
                data=np.stack([np.ones_like(q), q, uu, np.zeros_like(q)])
            )
        ),
        1400 * u.MHz,
    )
    assert fit["rotation_measure"] == pytest.approx(-35.0, abs=0.05)
    assert fit["angle"] == pytest.approx(20.0, abs=0.2)
    assert fit["fraction"] == pytest.approx(0.05, rel=1e-2)


def test_fit_rotation_measure_frequency_in_hz():
    pytest.importorskip("rm_lite")
    frequency = np.linspace(704.0, 4032.0, 800)
    q, uu = _polarised(-35.0, 20.0, 0.05, 1400.0, frequency)
    stokes = _source_stokes(q, uu, np.zeros_like(q), 0.0, frequency * 1e6)
    stokes["frequency"].attrs["units"] = "Hz"
    fit = fit_rotation_measure(stokes, 1400 * u.MHz)
    assert fit["rotation_measure"] == pytest.approx(-35.0, abs=0.05)


def test_interpolate_converts_frequency_units():
    arr = xr.DataArray(
        np.arange(5.0),
        dims="frequency",
        coords={
            "frequency": ("frequency", [800.0, 900, 1000, 1100, 1200], {"units": "MHz"})
        },
    )
    target = xr.DataArray([0.85, 1.15], dims="frequency", attrs={"units": "GHz"})
    np.testing.assert_allclose(interpolate_to_frequency(arr, target), [0.5, 3.5])


def test_fit_rotation_measure_needs_rm_lite(monkeypatch):
    monkeypatch.setitem(sys.modules, "rm_lite", None)
    stokes = _source_stokes(np.zeros(3), np.zeros(3), np.zeros(3), 0.0)
    with pytest.raises(ImportError, match="sdhdf\\[polarisation\\]"):
        fit_rotation_measure(stokes, 1400 * u.MHz)


def test_angle_offsets(fake_spinifex):
    # Two sources with known polarisation, measured with a 4 deg angle error
    # and a -2 rad/m2 ionosphere
    frequency = np.linspace(704.0, 4032.0, 800)
    measurements, sources = [], []
    for name, rm, angle in (("a", 10.0, -30.0), ("b", -50.0, 70.0)):
        source = Source(
            name,
            SkyCoord(0, 0, unit="deg"),
            polarisation=(
                PolarisationModel(
                    943.5 * u.MHz, 0.05, angle * u.deg, rm * u.rad / u.m**2
                ),
            ),
        )
        q, uu = _polarised(rm - 2.0, angle, 0.05, 943.5, frequency, offset_deg=4.0)
        # The ionosphere also rotates the angle at the reference frequency
        reference_sq = (299792458 / 943.5e6) ** 2
        linear = (q + 1j * uu) * np.exp(-2j * 2.0 * reference_sq)
        stokes = _source_stokes(
            linear.real, linear.imag, np.zeros_like(q), 0.0, frequency
        )
        sources.append(source)
        measurements.append(
            stokes.assign_attrs(
                source=name, telescope="Parkes", azimuth=10.0, elevation=40.0
            )
        )
    sky = SkyModel(tuple(sources))
    table = measure_angle_offsets(measurements, sky, [-2.0, -2.0])
    np.testing.assert_allclose(table["offset"], 4.0, atol=1e-6)
    np.testing.assert_allclose(table["residual_rotation_measure"], 0.0, atol=1e-6)
    np.testing.assert_allclose(table["fraction"], 0.05)
    assert (table["channels"] == len(frequency)).all()

    # An ionosphere 0.5 rad/m2 too weak shows as a residual rotation measure
    weak = measure_angle_offsets(measurements, sky, [-1.5, -1.5])
    np.testing.assert_allclose(weak["residual_rotation_measure"], -0.5, atol=1e-6)

    # Without ionospheric rotation measures they come from spinifex
    computed = measure_angle_offsets(measurements, sky, output_directory="maps")
    np.testing.assert_allclose(computed["offset"], table["offset"])
    np.testing.assert_allclose(computed["ionospheric_rotation_measure"], -2.0)
    assert fake_spinifex["output_directory"] == "maps"

    no_model = SkyModel((Source("a", SkyCoord(0, 0, unit="deg")),))
    with pytest.raises(ValueError, match="No polarisation model"):
        measure_angle_offsets(measurements[:1], no_model, [0.0])


def _arm(direction, seed, cross, parallactic_angle=30.0, azimuth=10.0):
    """A synthetic cross-scan arm with ``cross`` of the beam in CR."""
    scan = make_scan(direction, seed=seed)
    beam = (scan["data"].sel(polarisation="AA") - 1000) / 100
    data = scan["data"].copy()
    data.loc[{"polarisation": "CR"}] = cross * beam * np.sqrt(100 * 80)
    n = scan.sizes["time"]
    return scan.assign(data=data).assign_coords(
        PARALLACTIC_ANGLE=("time", np.resize(parallactic_angle, n).astype(float)),
        AZIMUTH_ANGLE=("time", np.resize(azimuth, n).astype(float)),
    )


def test_source_stokes_measures_leakage():
    source = synthetic_source()
    # An unpolarised source with 1% of Stokes I leaking into feed U
    metadata = SDHDF.from_file(data_path("sdhdf_v4.0.hdf")).metadata

    def observation(direction, seed):
        band = SubBand("band_0", "beam_0", _arm(direction, seed, cross=0.01))
        return SDHDF(metadata, [Beam("beam_0", [band])])

    solution = measure_noise_diode_flux(
        make_scan((1.0, 0.0)),
        make_scan((0.0, 1.0), seed=2),
        make_cold_sky(diode_jy=1.4),
        source,
        assume="gain",
    )
    solutions = {("beam_0", "band_0"): solution}
    first, second = observation((1.0, 0.0), 1), observation((0.0, 1.0), 2)
    stokes = measure_source_stokes(first, second, solutions, source)
    # The source is found from the scan position
    found = measure_source_stokes(first, second, solutions, sky=SkyModel((source,)))
    assert found.attrs["source"] == source.name
    flux = source.flux_density(stokes["frequency"].to_numpy() * u.MHz).to_value(u.Jy)
    total = stokes["stokes"].sel(polarisation="I")
    np.testing.assert_allclose(total, flux, rtol=0.01)
    assert stokes.attrs["parallactic_angle"] == pytest.approx(30.0)

    leakage = measure_leakage(stokes)
    np.testing.assert_allclose(leakage.sel(polarisation="U"), 0.01, atol=5e-4)
    np.testing.assert_allclose(leakage.sel(polarisation=["Q", "V"]), 0.0, atol=5e-4)

    corrected = measure_source_stokes(first, second, solutions, source, leakage=leakage)
    linear = corrected["stokes"].sel(polarisation=["Q", "U", "V"])
    np.testing.assert_allclose(linear, 0.0, atol=1e-3 * flux.max())

    # Stored in the solutions, the leakage and angle offset are applied by default
    stored = add_polarisation_calibration(solutions, leakage, 10 * u.deg)
    calibrated = first.calibrate(solutions)
    default = calibrated.to_stokes(stored)
    given = calibrated.to_stokes(solutions, leakage=leakage, angle_offset=10 * u.deg)
    # The stored leakage is on the solution's coarser channels
    np.testing.assert_allclose(
        default["beam_0"]["band_0"].astronomy_dataset["data"],
        given["beam_0"]["band_0"].astronomy_dataset["data"],
        atol=0.02,
    )


@pytest.mark.parametrize("rotation_measure", [0.0, 0.5, 1.0])
def test_fit_small_rotation_measure(rotation_measure):
    pytest.importorskip("rm_lite")
    frequency = np.linspace(704.0, 1728.0, 256)
    q, uu = _polarised(rotation_measure, 30.0, 0.1, 943.5, frequency)
    stokes = _source_stokes(q, uu, np.zeros_like(q), 0.0, frequency)
    fit = fit_rotation_measure(stokes, 943.5 * u.MHz)
    assert fit["rotation_measure"] == pytest.approx(rotation_measure, abs=0.02)
    assert fit["angle"] == pytest.approx(30.0, abs=0.2)


def test_source_stokes_angles_across_the_wrap():
    """A source transiting north of the zenith, where PA and AZ wrap."""
    source = synthetic_source()
    metadata = SDHDF.from_file(data_path("sdhdf_v4.0.hdf")).metadata
    solution = measure_noise_diode_flux(
        make_scan((1.0, 0.0)),
        make_scan((0.0, 1.0), seed=2),
        make_cold_sky(diode_jy=1.4),
        source,
        assume="gain",
    )
    solutions = {("beam_0", "band_0"): solution}

    def stokes(parallactic_angle, azimuth):
        arms = []
        for direction, seed in (((1.0, 0.0), 1), ((0.0, 1.0), 2)):
            arm = _arm(direction, seed, 0.01, parallactic_angle, azimuth)
            band = SubBand("band_0", "beam_0", arm)
            arms.append(SDHDF(metadata, [Beam("beam_0", [band])]))
        first, second = arms
        return measure_source_stokes(first, second, solutions, source)

    # A quarter of each arm before the wrap: a plain mean would be about -90
    wrapped = stokes([179.5, -179.5, -179.5, -179.5], [359.5, 0.5, 0.5, 0.5])
    straight = stokes(180.0, 0.25)
    pa = wrapped.attrs["parallactic_angle"]
    assert abs((pa - 180.0 + 180) % 360 - 180) < 1.0
    assert wrapped.attrs["azimuth"] == pytest.approx(0.25, abs=0.01)
    np.testing.assert_allclose(
        wrapped["stokes"],
        straight["stokes"],
        atol=1e-3 * float(abs(straight["stokes"]).max()),
    )


def test_angle_offsets_per_model_and_channel():
    # A source with a recent L-band model and an older tabulated one at higher
    # frequencies, as for 3C138 (TL24 and PB13)
    lband = PolarisationModel(
        1400 * u.MHz,
        0.077,
        -15.1 * u.deg,
        -2.4 * u.rad / u.m**2,
        "L band",
        fraction_index=-0.83,
        frequency_range=(880 * u.MHz, 1680 * u.MHz),
        mjd=59090,
    )
    table = TabulatedPolarisation(
        [1050.0, 1450.0, 1950.0, 2950.0, 4500.0] * u.MHz,
        (0.056, 0.075, 0.09, 0.107, 0.1),
        [-14.0, -11.0, -10.0, -10.0, -11.0] * u.deg,
        mjd=55545,
        reference="table",
    )
    source = Source("3C138", SkyCoord(0, 0, unit="deg"), polarisation=(lband, table))
    frequency = np.linspace(704.0, 4032.0, 400)
    chosen = source.choose_polarisation_models(frequency * u.MHz, mjd=60000)
    truth = np.full(frequency.shape, np.nan)
    for index, model in enumerate(source.polarisation):
        here = chosen == index
        truth[here] = model.angle_at(frequency[here] * u.MHz).to_value(u.deg)
    chi = np.deg2rad(truth + 4.0)
    rng = np.random.default_rng(1)
    q = 0.08 * np.cos(2 * chi) + rng.normal(0, 1e-4, chi.shape)
    uu = 0.08 * np.sin(2 * chi) + rng.normal(0, 1e-4, chi.shape)
    q[np.argmin(np.abs(frequency - 1400))] = 0.5  # RFI
    stokes = _source_stokes(q, uu, np.zeros_like(q), 0.0, frequency).assign_attrs(
        source="3C138"
    )
    channels = measure_channel_angle_offsets(stokes, source, 0.0)
    assert np.isnan(channels["offset"].where(channels["model"] < 0)).all()
    result = measure_angle_offsets([stokes], SkyModel((source,)), [0.0])
    assert result["reference"].tolist() == ["L band", "table"]
    np.testing.assert_allclose(result["offset"], 4.0, atol=0.05)
    np.testing.assert_allclose(result["minimum_frequency"].iloc[0], 880, atol=10)
    np.testing.assert_allclose(result["minimum_frequency"].iloc[1], 1680, atol=10)
    np.testing.assert_allclose(result["maximum_frequency"].iloc[1], 4032)
    assert result["channels"].iloc[0] == (chosen == 0).sum() - 1  # RFI clipped
    # A model whose channels are all flagged gives NaN, not an error
    flagged = frequency > 1600
    stokes = _source_stokes(
        np.where(flagged, np.nan, q),
        np.where(flagged, np.nan, uu),
        np.zeros_like(q),
        0.0,
        frequency,
    ).assign_attrs(source="3C138")
    result = measure_angle_offsets([stokes], SkyModel((source,)), [0.0])
    np.testing.assert_allclose(result["offset"].iloc[0], 4.0, atol=0.05)
    assert np.isnan(result["offset"].iloc[1])
    assert result["channels"].iloc[1] == 0


def test_angle_offsets_warn_without_coverage(caplog):
    model = PolarisationModel(
        943.5 * u.MHz,
        0.1,
        0 * u.deg,
        0 * u.rad / u.m**2,
        frequency_range=(744 * u.MHz, 1032 * u.MHz),
    )
    source = Source("a", SkyCoord(0, 0, unit="deg"), polarisation=(model,))
    stokes = _source_stokes(
        np.full(3, 0.1), np.zeros(3), np.zeros(3), 0.0, three_channels()
    ).assign_attrs(source="a")
    table = measure_angle_offsets([stokes], SkyModel((source,)), [0.0])
    assert table.empty
    assert "covers the measured frequencies" in caplog.text


def test_smooth_leakage():
    # A slowly varying leakage with noise, RFI and flagged channels
    frequency = np.arange(704.0, 1728.0, 4.0)
    truth = 0.005 + 0.002 * np.sin(frequency / 300)
    rng = np.random.default_rng(2)
    measured = np.tile(truth, (3, 1)) + rng.normal(0, 0.002, (3, frequency.size))
    measured[:, 100] = 0.07  # RFI
    measured[:, 150:170] = np.nan  # flagged
    measured[:, :3] = np.nan  # flagged at the band edge
    leakage = xr.DataArray(
        measured,
        dims=("polarisation", "frequency"),
        coords={"polarisation": ["Q", "U", "V"], "frequency": frequency},
        attrs={"source": "a"},
    )
    smoothed = smooth_leakage(leakage, 64 * u.MHz)
    assert np.isfinite(smoothed).all()
    error = np.abs(smoothed.to_numpy() - truth)
    # Noise of 0.2% per channel, so about 0.06% after a median of 16
    assert np.median(error) < 5e-4
    assert error.max() < 3e-3
    assert error[:, 100].max() < 2e-3  # the RFI is gone
    assert smoothed.attrs == leakage.attrs
    np.testing.assert_allclose(smooth_leakage(leakage, 16), smoothed)
    with pytest.raises(TypeError, match="number of samples"):
        smooth_leakage(leakage, 16.0)  # ty: ignore[invalid-argument-type]
