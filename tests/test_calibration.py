from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from conftest import data_path

from sdhdf import SDHDF, averaging, calibration
from sdhdf.sdhdf import Beam, SubBand
from sdhdf.skymodel import FluxModel, SkyModel, Source


def synthetic_source() -> Source:
    """A flat 20 Jy source at the position of PKS 0407-658."""
    return Source(
        "test",
        SkyCoord("04:08:20.38", "-65:45:09.1", unit=(u.hourangle, u.deg)),
        flux=(FluxModel(1 * u.GHz, (20.0,), log=False),),
    )


def beam_fwhm_arcmin(frequency_mhz):
    """FWHM of the synthetic beam at each frequency."""
    return 20000.0 / np.asarray(frequency_mhz)


def _positions(east, north):
    pointing = synthetic_source().position.spherical_offsets_by(
        east * u.arcmin, north * u.arcmin
    )
    ra = pointing.ra.to_string(unit=u.hourangle, sep=":", precision=3)
    dec = pointing.dec.to_string(sep=":", precision=2, alwayssign=True)
    return ra, dec


def make_scan(
    direction,
    true_offset=(0.0, 0.0),
    across=0.0,
    gain=100.0,
    seed=1,
    elevation=60.0,
    frequency=None,
    fwhm=beam_fwhm_arcmin,
):
    """A synthetic arm through the synthetic source with AA and BB gains in counts per Jy."""
    rng = np.random.default_rng(seed)
    if frequency is None:
        frequency = np.arange(1344.25, 1472, 0.5)
    along = np.linspace(-60, 60, 400)
    direction = np.asarray(direction, dtype=float)
    normal = np.array([-direction[1], direction[0]])
    east, north = (along[:, None] * direction + across * normal).T
    ra, dec = _positions(east, north)
    fwhm = fwhm(frequency)
    distance_sq = (east[:, None] - true_offset[0]) ** 2 + (
        north[:, None] - true_offset[1]
    ) ** 2
    beam = np.exp(-4 * np.log(2) * distance_sq / fwhm**2)
    flux = synthetic_source().flux_density(frequency * u.MHz).to_value(u.Jy)
    gains = np.array([gain, 0.8 * gain, 0, 0])[None, :, None]
    data = gains * (flux * beam / 2)[:, None, :] + 1000 + 0.01 * along[:, None, None]
    data = data + rng.normal(0, 0.5, data.shape)
    return xr.Dataset(
        {
            "data": (("time", "polarisation", "frequency", "bin"), data[..., None]),
            "flags": (
                ("time", "frequency"),
                np.zeros((along.size, frequency.size), bool),
            ),
            "weights": (("time", "frequency"), np.ones((along.size, frequency.size))),
        },
        coords={
            "time": 61061 + np.arange(along.size) / 86400,
            "polarisation": ["AA", "BB", "CR", "CI"],
            "frequency": ("frequency", frequency, {"units": "MHz"}),
            "RIGHT_ASCENSION": ("time", ra),
            "DECLINATION": ("time", dec),
            "ELEVATION_ANGLE": ("time", np.full(along.size, elevation)),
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
    along, across, direction = calibration.compute_scan_offsets(
        scan, synthetic_source().position
    )
    assert direction == pytest.approx([0, 1], abs=1e-3)
    assert along[[0, -1]] == pytest.approx([-60, 60], abs=0.01)
    assert np.median(across) == pytest.approx(2.0, abs=0.01)


def test_fit_cross_scan():
    fit = calibration.fit_cross_scan(make_scan((1.0, 0.0)), synthetic_source().position)
    flux = 20.0
    assert fit["amplitude"].sel(polarisation="AA").to_numpy() == pytest.approx(
        100 * flux / 2, rel=2e-3
    )
    assert fit["amplitude"].sel(polarisation="BB").to_numpy() == pytest.approx(
        80 * flux / 2, rel=2e-3
    )
    assert fit["fwhm"].to_numpy() == pytest.approx(
        beam_fwhm_arcmin(fit["frequency"]), rel=2e-3
    )
    assert fit["centre"].to_numpy() == pytest.approx(0, abs=0.05)


def test_fit_leaves_non_finite_channels_unfitted():
    scan = make_scan((1.0, 0.0))
    scan["data"][:, :, 7] = np.nan  # e.g. a channel with no flux scale
    fit = calibration.fit_cross_scan(scan, synthetic_source().position)
    amplitude = fit["amplitude"].sel(polarisation="AA").to_numpy()
    assert np.isnan(amplitude[7])
    assert np.isfinite(np.delete(amplitude, 7)).all()


def test_beam_width_is_one_curve_across_bands():
    def fwhm(frequency_mhz):
        return (19000 + 2 * (frequency_mhz - 1000)) / frequency_mhz

    position = synthetic_source().position
    bands = [
        make_scan(
            (1.0, 0.0), seed=k, frequency=np.arange(start, start + 128, 0.5), fwhm=fwhm
        )
        for k, start in enumerate((1088.25, 1216.25, 1344.25))
    ]
    beam = calibration.fit_beam_shape(bands, position)
    assert beam.sizes["frequency"] == 48
    # A failed fit at the end of the band does not move the curve
    beam["fwhm"][0] = 0.5 * beam["fwhm"][0]
    for band in bands:
        fit = calibration.fit_cross_scan(band, position, beam=beam)
        # One width per band would be up to 0.7% off at the band edges
        np.testing.assert_allclose(fit["fwhm"], fwhm(fit["frequency"]), rtol=3e-3)


def test_fit_ignores_flagged_rfi():
    scan = make_scan((1.0, 0.0))
    scan["data"][100:110, :, 20:40] += 1e5
    scan["flags"][100:110, 20:40] = True
    fit = calibration.fit_cross_scan(scan, synthetic_source().position)
    assert fit["amplitude"].sel(polarisation="AA").to_numpy() == pytest.approx(
        1000, rel=2e-3
    )


def test_cross_scan_peak_corrects_pointing():
    offset = (2.0, -1.5)
    first = calibration.fit_cross_scan(
        make_scan((1.0, 0.0), offset), synthetic_source().position
    )
    second = calibration.fit_cross_scan(
        make_scan((0.0, 1.0), offset, seed=2), synthetic_source().position
    )
    # Each arm misses the source, so sees less than the peak
    assert first["amplitude"].sel(polarisation="AA").to_numpy().max() < 990
    peak = calibration.measure_cross_scan_peak(first, second)
    assert peak["peak"].sel(polarisation="AA").to_numpy() == pytest.approx(
        1000, rel=3e-3
    )
    assert peak["offset_east"].to_numpy() == pytest.approx(offset[0], abs=0.05)
    assert peak["offset_north"].to_numpy() == pytest.approx(offset[1], abs=0.05)
    fwhm = (beam_fwhm_arcmin(peak["frequency"]) * u.arcmin).to_value(u.rad)
    expected = np.pi / (4 * np.log(2)) * fwhm**2
    assert peak["beam_solid_angle"].to_numpy() == pytest.approx(expected, rel=5e-3)


def test_parallel_arms():
    first = calibration.fit_cross_scan(
        make_scan((1.0, 0.0)), synthetic_source().position
    )
    with pytest.raises(ValueError, match="parallel"):
        calibration.measure_cross_scan_peak(first, first)


def test_noise_diode_counts():
    counts = calibration.measure_noise_diode_counts(make_cold_sky(diode_jy=1.4))
    assert counts.sel(polarisation="AA").to_numpy() == pytest.approx(140)
    assert counts.sel(polarisation="BB").to_numpy() == pytest.approx(112)


def test_noise_diode_flux():
    solution = calibration.measure_noise_diode_flux(
        make_scan((1.0, 0.0), (1.0, 1.0)),
        make_scan((0.0, 1.0), (1.0, 1.0), seed=2),
        make_cold_sky(diode_jy=1.4),
        synthetic_source(),
        assume="gain",
        gain_elevation=False,
    )
    # The scans are averaged onto the diode's 1 MHz channels
    assert solution.sizes["frequency"] == 128
    diode = solution["noise_diode"].sel(polarisation=["AA", "BB"])
    assert diode.to_numpy() == pytest.approx(1.4, rel=3e-3)
    assert solution.attrs["calibrator"] == "test"


def _solution():
    return calibration.measure_noise_diode_flux(
        make_scan((1.0, 0.0)),
        make_scan((0.0, 1.0), seed=2),
        make_cold_sky(diode_jy=1.4),
        synthetic_source(),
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
    total = (data.sel(polarisation="AA") + data.sel(polarisation="BB")).to_numpy()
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
    aa = calibrated["data"].sel(polarisation="AA").to_numpy()
    # 1000 counts of sky is 20 Jy at the new gain
    assert aa == pytest.approx(1000 / 50 + 1.5, rel=5e-3)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("sdhdf_v2.1.hdf", 0.49999443845),
        ("sdhdf_v3.0.hdf", 0.5),
        ("sdhdf_v4.0.hdf", 0.5),
        ("sdhdf_template_v4.0.hdf", 0.5),
    ],
)
def test_diode_duty_cycle_from_file(name, expected):
    metadata = SDHDF.from_file(data_path(name)).metadata
    assert metadata.diode_duty_cycle == pytest.approx(expected)


def test_calibrate_uses_file_duty_cycle():
    # The diode is on a quarter of the time, as the file records
    cold = make_cold_sky(diode_jy=1.4)
    target = _target()
    step = (cold["on"] - cold["off"]).isel(time=0)
    target["data"] = target["data"] + 0.25 * step.interp(
        frequency=target["frequency"], kwargs={"fill_value": "extrapolate"}
    )
    metadata = SDHDF.from_file(data_path("sdhdf_v4.0.hdf")).metadata
    configuration = metadata.tables["instrument_configuration"]
    configuration.table = configuration.table.assign(CAL_DUTY_CYCLE=0.25)
    sdhdf = SDHDF(
        metadata, [Beam("beam_0", [SubBand("band_0", "beam_0", target, cold)])]
    )
    calibrated = sdhdf.calibrate({("beam_0", "band_0"): _solution()})
    aa = calibrated["beam_0"]["band_0"].astronomy_dataset["data"].sel(polarisation="AA")
    assert aa.to_numpy() == pytest.approx(1000 / 100 + 1.5, rel=5e-3)
    assert '"duty_cycle": "0.25"' in " ".join(
        calibrated.history.iloc[-1].to_numpy().astype(str)
    )


def _sky_like(cold, scale, duty_cycle=0.5):
    """Astronomy data on 0.5 MHz channels, ``scale`` times the calibrator level."""
    level = (cold["off"] + duty_cycle * (cold["on"] - cold["off"])).isel(bin=0)
    frequency = np.arange(1344.25, 1472, 0.5)
    data = scale * level.interp(
        frequency=frequency, kwargs={"fill_value": "extrapolate"}
    )
    shape = (cold.sizes["time"], frequency.size)
    return xr.Dataset(
        {
            "data": (
                ("time", "polarisation", "frequency", "bin"),
                data.to_numpy()[..., None],
            ),
            "flags": (("time", "frequency"), np.zeros(shape, bool)),
            "weights": (("time", "frequency"), np.ones(shape)),
        },
        coords={
            "time": cold["time"].to_numpy(),
            "polarisation": cold["polarisation"].to_numpy(),
            "frequency": ("frequency", frequency, {"units": "MHz"}),
            "ELEVATION_ANGLE": ("time", np.full(cold.sizes["time"], 60.0)),
        },
    )


@pytest.mark.parametrize("scale", [1.0, 3.0, 0.002])
def test_measure_count_scale(scale):
    cold = make_cold_sky()
    sky = _sky_like(cold, scale)
    # Flagged RFI in the astronomy data is left out
    sky["data"][:, :, 20:30] += 1e6
    sky["flags"][:, 20:30] = True
    # The calibrator's frequencies in GHz are compared in the same unit
    cold_ghz = cold.assign_coords(
        frequency=("frequency", cold["frequency"].to_numpy() / 1e3, {"units": "GHz"})
    )
    assert calibration.measure_count_scale(sky, cold_ghz) == pytest.approx(scale)


def test_count_scale_of_v2_file():
    # The bundled 2.0 file's calibrator counts are hundreds of times its astronomy counts
    assert SDHDF.from_file(data_path("sdhdf_v2.0.hdf")).measure_count_scale() < 0.01


@pytest.mark.parametrize(("scale", "warns"), [(1.0, False), (0.01, True)])
def test_calibrate_warns_when_count_scales_differ(scale, warns, caplog):
    cold = make_cold_sky()
    sky = _sky_like(cold, scale)
    metadata = SDHDF.from_file(data_path("sdhdf_v4.0.hdf")).metadata
    sdhdf = SDHDF(metadata, [Beam("beam_0", [SubBand("band_0", "beam_0", sky, cold)])])
    calibrated = sdhdf.calibrate({("beam_0", "band_0"): _solution()})
    assert ("calibrator counts" in caplog.text) == warns
    assert f'"count_scale": "{scale:.4g}"' in " ".join(
        calibrated.history.iloc[-1].to_numpy().astype(str)
    )


def test_pointing_errors_of_real_file(parkes):
    ds = SDHDF.from_file(data_path("sdhdf_v3.0.hdf")).beams[0].subbands[0]
    errors = calibration.measure_pointing_errors(ds.astronomy_dataset, parkes)
    assert set(errors) == {"PARALLACTIC_ANGLE", "AZIMUTH_ANGLE", "ELEVATION_ANGLE"}
    assert float(np.abs(errors.to_dataarray()).max()) < 0.1
    # An azimuth error is the offset on the sky
    shifted = ds.astronomy_dataset.assign_coords(
        AZIMUTH_ANGLE=ds.astronomy_dataset["AZIMUTH_ANGLE"] + 10
    )
    on_sky = 10 * np.cos(np.deg2rad(ds.astronomy_dataset["ELEVATION_ANGLE"]))
    np.testing.assert_allclose(
        calibration.measure_pointing_errors(shifted, parkes)["AZIMUTH_ANGLE"],
        on_sky,
        atol=0.1,
    )


def test_recorded_pointing_of_real_files(test_file, parkes):
    worst = SDHDF.from_file(test_file).check_pointing(parkes)
    assert set(worst) == {"PARALLACTIC_ANGLE", "AZIMUTH_ANGLE", "ELEVATION_ANGLE"}
    assert max(worst.values()) < 0.5


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "name",
    [
        "uwl_230407_091401.join.hdf",
        "uwl_230407_091401.zoom.hdf",
        "uwl_250104_134956.join.hdf",
    ],
)
def test_count_scale_of_processed_pegasus_files(name):
    # C INSPECTA flagged and averaged these, keeping the two count scales equal
    assert SDHDF.from_file(data_path(name)).measure_count_scale() == pytest.approx(
        1, abs=0.01
    )


def test_count_scale_with_astronomy_coarser_than_calibrator():
    obs = SDHDF.from_file(data_path("uwl_250104_134956.join.hdf"))
    for band in obs.beams[0].subbands:
        # 2.5 MHz astronomy channels against 1 MHz calibrator channels
        assert band.calibrator_dataset is not None
        astronomy = averaging.average(band.astronomy_dataset, frequency=5)
        scale = calibration.measure_count_scale(astronomy, band.calibrator_dataset)
        assert scale == pytest.approx(1, abs=0.02)


def test_flux_scale_agrees_between_calibrators():
    # PKS 0407-658 (ATCA model) and PKS 1934-638 (Reynolds 1994), 10.5 h apart,
    # must give the same noise diode flux density
    examples = Path(__file__).parents[1] / "docs" / "examples" / "data"
    sky = SkyModel.builtin().with_sources(
        *SkyModel.from_file(examples / "calibrators.toml").sources
    )
    diode = []
    for names in (
        ("230728_211255", "230728_211548", "230728_211848"),
        ("230729_075042", "230729_075332", "230729_074800"),
    ):
        first, second, track = (
            SDHDF.from_file(data_path(f"uwl_{name}.join.hdf")) for name in names
        )
        solutions = calibration.solve_flux_scales(
            first, second, cold_sky=track, sky=sky
        )
        flux = solutions[("beam_0", "band_006")]["noise_diode"]
        diode.append(flux.sel(polarisation=["AA", "BB"]).sum("polarisation"))
    assert float((diode[0] / diode[1]).median()) == pytest.approx(1, abs=0.02)


@pytest.mark.filterwarnings("error::astropy.coordinates.IllegalSecondWarning")
def test_scan_offsets_read_60_seconds():
    # Integration 92 of this scan records its declination as -63:02:60.00
    scan = SDHDF.from_file(data_path("uwl_230729_075042.join.hdf"))
    source = calibration.find_scanned_source(scan)
    ds = scan["beam_0"]["band_006"].astronomy_dataset
    along, _, _ = calibration.compute_scan_offsets(ds, source.position)
    assert np.all(np.diff(along[90:95]) > 0)


def test_zoom_band_matched_across_files():
    joined = SDHDF.from_file(data_path("uwl_230407_091401.join.hdf"))
    zoom = SDHDF.from_file(data_path("uwl_230407_091401.zoom.hdf"))
    assert joined.find_band_covering(zoom["beam_0"]["band_000"]).label == "band_006"


@pytest.mark.parametrize(("shift", "error"), [(0.0, 0.0), (2.0, 2.0), (358.0, 2.0)])
def test_check_pointing_warns(shift, error, caplog):
    obs = SDHDF.from_file(data_path("sdhdf_v3.0.hdf"))
    shifted = obs.map_subbands(
        lambda sb: replace(
            sb,
            astronomy_dataset=sb.astronomy_dataset.assign_coords(
                PARALLACTIC_ANGLE=sb.astronomy_dataset["PARALLACTIC_ANGLE"] + shift
            ),
        )
    )
    worst = shifted.check_pointing()
    assert worst["PARALLACTIC_ANGLE"] == pytest.approx(error, abs=0.1)
    assert ("PARALLACTIC_ANGLE by up to" in caplog.text) == (error > 0)


def test_calibrate_records_pointing_check(caplog):
    calibrated = _sdhdf(_target()).calibrate({("beam_0", "band_0"): _solution()})
    # The synthetic scan holds a fixed elevation of 60 deg
    assert "ELEVATION_ANGLE by up to" in caplog.text
    assert '"pointing_error_deg": "ELEVATION_ANGLE: ' in " ".join(
        calibrated.history.iloc[-1].to_numpy().astype(str)
    )


def test_calibrate_continues_without_pointing_check(monkeypatch, caplog):
    def unknown_site(name):
        msg = f"Site '{name}' not in database"
        raise KeyError(msg)

    monkeypatch.setattr(EarthLocation, "of_site", unknown_site)
    calibrated = _sdhdf(_target()).calibrate({("beam_0", "band_0"): _solution()})
    assert "Skipped the pointing check" in caplog.text
    assert '"pointing_error_deg": "not checked"' in " ".join(
        calibrated.history.iloc[-1].to_numpy().astype(str)
    )


def test_apply_flux_calibration_kelvin():
    solution = _solution()
    jy = calibration.apply_flux_calibration(_target(), solution)["data"]
    kelvin = calibration.apply_flux_calibration(_target(), solution, unit="K")["data"]
    frequency = jy["frequency"].to_numpy()
    fwhm = beam_fwhm_arcmin(frequency) * u.arcmin
    solid_angle = np.pi / (4 * np.log(2)) * fwhm**2
    expected = (1 * u.Jy).to(
        u.K,
        equivalencies=u.brightness_temperature(
            frequency * u.MHz, beam_area=solid_angle
        ),
    )
    ratio = (kelvin / jy).sel(polarisation="AA").isel(bin=0, time=0).to_numpy()
    assert ratio == pytest.approx(expected.value, rel=5e-3)
    assert kelvin.attrs["TEMPERATURE_SCALE"] == "main beam"
    assert "TEMPERATURE_SCALE" not in jy.attrs


def test_kelvin_scale_is_named_in_the_file(tmp_path):
    solutions = {("beam_0", "band_0"): _solution()}
    calibrated = _sdhdf(_target()).calibrate(solutions, unit="K")
    assert "main-beam brightness temperature" in " ".join(
        calibrated.history.iloc[-1].to_numpy().astype(str)
    )
    calibrated.write(tmp_path / "kelvin.hdf")
    data = SDHDF.from_file(tmp_path / "kelvin.hdf")["beam_0"]["band_0"]
    attrs = data.astronomy_dataset["data"].attrs
    assert attrs["TEMPERATURE_SCALE"] == "main beam"
    assert attrs["units"] == "K"


def test_unknown_unit():
    with pytest.raises(ValueError, match="Unknown unit"):
        calibration.apply_flux_calibration(_target(), _solution(), unit="mJy")


def test_diode_off_despite_calibrator_data():
    # Calibrator data recorded but the diode not switching
    cold = make_cold_sky(diode_jy=0.0)
    calibrated = calibration.apply_flux_calibration(
        _target(), _solution(), calibrator=cold
    )
    aa = calibrated["data"].sel(polarisation="AA").to_numpy()
    assert aa == pytest.approx(1000 / 100 + 1.5, rel=5e-3)


def test_assume_is_required():
    with pytest.raises(TypeError):
        calibration.measure_noise_diode_flux(  # type: ignore[call-arg] # ty: ignore[missing-argument]
            make_scan((1.0, 0.0)),
            make_scan((0.0, 1.0)),
            make_cold_sky(),
            synthetic_source(),
        )
    with pytest.raises(ValueError, match="assume"):
        calibration.measure_noise_diode_flux(
            make_scan((1.0, 0.0)),
            make_scan((0.0, 1.0)),
            make_cold_sky(),
            synthetic_source(),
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

    gain = calibration.measure_noise_diode_flux(
        *scans, cold, synthetic_source(), assume="gain", gain_elevation=False
    )
    assert "Off-source power differs" in caplog.text
    assert gain["system_power_ratio"].sel(
        polarisation="AA"
    ).to_numpy() == pytest.approx(2, rel=1e-3)
    assert gain["noise_diode"].sel(polarisation="AA").to_numpy() == pytest.approx(
        0.7, rel=5e-3
    )

    tsys = calibration.measure_noise_diode_flux(
        *scans,
        cold,
        synthetic_source(),
        assume="system_temperature",
        gain_elevation=False,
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


@pytest.mark.parametrize("change", ["linear_names", "no_bins"])
def test_diode_off_without_aa_bb_bins(change):
    cold = make_cold_sky(diode_jy=1.4, gain=50.0)
    if change == "linear_names":
        cold = cold.assign_coords(polarisation=["XX", "YY", "XY", "YX"])
    else:
        cold = cold.drop_vars(["on", "off"])
    calibrated = calibration.apply_flux_calibration(
        _target(), _solution(), calibrator=cold, diode=False
    )
    aa = calibrated["data"].sel(polarisation="AA").to_numpy()
    assert aa == pytest.approx(1000 / 100 + 1.5, rel=5e-3)


def _observation(
    name,
    start,
    gain,
    direction=(1.0, 0.0),
    gradient=0.0,
    across=0.0,
    diode=False,
    sky=0.0,
):
    """A scan with ``sky`` counts per unit gain added, and the diode if ``diode``."""
    ds = make_scan(direction, across=across)
    along = np.linspace(-60, 60, ds.sizes["time"])[:, None, None, None]
    data = (ds["data"] + gradient * (along + 60) + sky) * gain / 100
    ds = ds.assign(data=data).assign_coords(
        time=start + np.arange(ds.sizes["time"]) / 86400
    )
    calibrator = None
    if diode is not None:
        # The diode signal follows the gain; the off power also follows the sky
        cold = make_cold_sky(diode_jy=1.4 if diode else 0.0, gain=gain)
        off = (cold["off"] + sky) * gain / 100
        calibrator = cold.assign(off=off, on=off + cold["on"] - cold["off"])
    band = SimpleNamespace(
        astronomy_dataset=ds,
        calibrator_dataset=calibrator,
        beam_label="beam_0",
        label="band_0",
    )
    return SimpleNamespace(filename=Path(name), subbands=[band])


def test_system_power():
    observations = [
        _observation("a", 61061.0, 100.0),
        _observation("b", 61061.01, 100.0),
        _observation("c", 61061.02, 50.0),
    ]
    table = calibration.measure_system_power(observations)
    assert table["file"].tolist() == ["a", "b", "c"]
    assert table["AA_step"].isna().tolist() == [True, False, False]
    assert table["AA_step"].iloc[2] == pytest.approx(0.5, rel=1e-2)
    assert table["gain_step"].tolist() == [False, False, True]
    assert table["gain_state"].tolist() == [0, 0, 1]
    assert table["gap_minutes"].iloc[1] == pytest.approx(14.4 - 399 / 60, abs=0.01)
    assert table["step_method"].tolist()[1:] == ["overlap", "overlap"]


def test_system_power_ignores_sky_along_repeated_sweeps():
    # Sweeps in the same direction with brighter sky at the end: their edges
    # differ but the same sky matches
    observations = [
        _observation("a", 61061.0, 100.0, gradient=5.0),
        _observation("b", 61061.01, 100.0, gradient=5.0),
    ]
    table = calibration.measure_system_power(observations)
    assert table["AA_step"].iloc[1] == pytest.approx(1, abs=0.01)
    assert not table["gain_step"].any()


def test_system_power_looks_back_for_overlap():
    # b is elsewhere on brighter sky; c is back over a's sky at half the gain
    observations = [
        _observation("a", 61061.0, 100.0),
        _observation("b", 61061.01, 130.0, across=600.0),
        _observation("c", 61061.02, 50.0),
    ]
    table = calibration.measure_system_power(observations)
    assert table["step_method"].tolist()[1:] == ["edges", "overlap"]
    assert table["reference"].iloc[2] == "a"
    total = table["AA_step"].iloc[1] * table["AA_step"].iloc[2]
    assert total == pytest.approx(0.5, rel=1e-2)


def test_system_power_crossing_arms_use_edges():
    observations = [
        _observation("a", 61061.0, 100.0),
        _observation("b", 61061.01, 50.0, direction=(0.0, 1.0)),
    ]
    table = calibration.measure_system_power(observations)
    assert table["step_method"].iloc[1] == "edges"
    assert table["AA_step"].iloc[1] == pytest.approx(0.5, rel=1e-2)


def test_system_power_from_the_diode():
    # b looks at much brighter sky with the same gain; c has half the gain
    observations = [
        _observation("a", 61061.0, 100.0, diode=True),
        _observation("b", 61061.01, 100.0, diode=True, sky=300.0, across=600.0),
        _observation("c", 61061.02, 50.0, diode=True, sky=300.0, across=600.0),
    ]
    table = calibration.measure_system_power(observations)
    assert table["diode"].tolist() == [True, True, True]
    assert table["step_method"].tolist()[1:] == ["diode", "diode"]
    assert table["AA_step"].iloc[1] == pytest.approx(1.0, rel=1e-6)
    assert table["AA_step"].iloc[2] == pytest.approx(0.5, rel=1e-6)
    assert table["gain_step"].tolist() == [False, False, True]

    # Swapped on and off bins in one observation are not a gain step
    swapped = _observation("b", 61061.01, 100.0, diode=True)
    cal = swapped.subbands[0].calibrator_dataset
    swapped.subbands[0].calibrator_dataset = cal.assign(on=cal["off"], off=cal["on"])
    table = calibration.measure_system_power([observations[0], swapped])
    assert table["AA_step"].iloc[1] == pytest.approx(1.0, rel=1e-2)
    assert not table["gain_step"].iloc[1]

    # Total power alone takes the brighter sky for a gain step
    without = [
        _observation("a", 61061.0, 100.0),
        _observation("b", 61061.01, 100.0, sky=300.0, across=600.0),
    ]
    table = calibration.measure_system_power(without)
    assert table["diode"].tolist() == [False, False]
    assert table["step_method"].iloc[1] == "edges"
    assert table["gain_step"].iloc[1]


def test_system_power_with_different_flags():
    # Same gain over a sloped bandpass, with the low channels flagged in b only
    observations = [
        _observation("a", 61061.0, 100.0, direction=(1.0, 0.0)),
        _observation("b", 61061.01, 100.0, direction=(0.0, 1.0)),
    ]
    for obs in observations:
        band = obs.subbands[0]
        ds = band.astronomy_dataset
        slope = xr.DataArray(
            np.linspace(0.5, 1.5, ds.sizes["frequency"]), dims="frequency"
        )
        band.astronomy_dataset = ds.assign(data=ds["data"] * slope)
    ds = observations[1].subbands[0].astronomy_dataset
    flags = ds["flags"].copy(data=np.zeros(ds["flags"].shape, bool))
    flags[:, : ds.sizes["frequency"] * 2 // 5] = True
    observations[1].subbands[0].astronomy_dataset = ds.assign(flags=flags)
    table = calibration.measure_system_power(observations)
    assert table["AA_step"].iloc[1] == pytest.approx(1, abs=0.01)
    assert not table["gain_step"].any()


def test_diode_left_on_is_reported(caplog):
    on = _observation("science", 61061.0, 100.0, diode=True).subbands[0]
    off = _observation("science", 61061.0, 100.0, diode=False).subbands[0]
    assert calibration.is_diode_on(
        calibration.measure_diode_signal(on.calibrator_dataset)
    )
    assert not calibration.is_diode_on(
        calibration.measure_diode_signal(off.calibrator_dataset)
    )
    calibration.apply_flux_calibration(
        _target(), _solution(), calibrator=on.calibrator_dataset, diode=False
    )
    assert "show the noise diode switching" in caplog.text
    caplog.clear()
    calibration.apply_flux_calibration(
        _target(), _solution(), calibrator=off.calibrator_dataset, diode=False
    )
    assert "noise diode" not in caplog.text


def test_system_power_real_file():
    obs = SDHDF.from_file(data_path("sdhdf_v4.0.hdf"))
    table = calibration.measure_system_power([obs])
    assert len(table) == len(obs.subbands)
    assert not table["gain_step"].any()


def test_gain_elevation_curves():
    curves = calibration.load_gain_elevation_curves()
    assert set(curves["frequency"]) == {1408, 3100, 3200, 3968}
    # The October 2023 1408 MHz curve peaks near 65 deg
    gain = calibration.compute_relative_gain(
        np.array([20.0, 40.0, 65.0]), [1000, 1408] * u.MHz, 60219, curves
    )
    assert gain[2] == pytest.approx(1.0, abs=1e-3)
    # Extrapolated below the fitted 40 deg, and flat below 1408 MHz
    assert gain[0, 1] == pytest.approx(0.8967 + 0.003175 * 20 - 2.439e-5 * 20**2)
    assert gain[0, 1] < gain[1, 1]
    assert gain[:, 0] == pytest.approx(gain[:, 1])


def test_gain_curves_without_a_complete_set(caplog):
    curves = calibration.load_gain_elevation_curves()
    march, october = Time("2023-03-01").mjd, Time("2023-10-01").mjd
    # March without its 3968 MHz curve, October with only that one
    partial = curves[
        ((curves["mjd"] == march) & (curves["frequency"] < 3968))
        | ((curves["mjd"] == october) & (curves["frequency"] == 3968))
    ]
    chosen = calibration.select_curve_set(partial, october)
    assert set(chosen["mjd"]) == {march}
    assert "No gain-elevation curve set spans" in caplog.text


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("2021-06-01", "2023-03-01"),
        ("2023-06-01", "2023-03-01"),
        ("2024-01-03", "2023-10-01"),
        ("2026-11-01", "2023-10-01"),
    ],
)
def test_gain_curves_come_from_one_complete_set(date, expected):
    curves = calibration.load_gain_elevation_curves()
    chosen = calibration.select_curve_set(curves, Time(date).mjd)
    assert set(chosen["mjd"]) == {Time(expected).mjd}
    assert list(chosen["frequency"]) == [1408, 3200, 3968]
    # Between 1408 and 3200 MHz the gain follows that set alone
    gain = calibration.compute_relative_gain(
        np.array([31.0]), [3100] * u.MHz, Time(date).mjd, curves
    )
    by_set = calibration.compute_relative_gain(
        np.array([31.0]), [3100] * u.MHz, Time(date).mjd, chosen
    )
    assert gain == pytest.approx(by_set)


def test_gain_elevation_warns_outside_fit(tmp_path, caplog):
    path = tmp_path / "curve.toml"
    path.write_text(
        '[[curve]]\nfrequency = "1400 MHz"\ndate = "2025-01-01"\n'
        "elevation_range = [45, 85]\ncoefficients = [0.4, 0.01]\n"
    )
    solution = calibration.solve_flux_scale(
        make_scan((1.0, 0.0), elevation=40.0),
        make_scan((0.0, 1.0), seed=2, elevation=40.0),
        synthetic_source(),
        gain_elevation=path,
    )
    assert "outside the 45-85 deg" in caplog.text
    assert solution["relative_gain"].sel(elevation=40.0).to_numpy() == pytest.approx(
        0.8
    )


def _linear_curve(tmp_path):
    path = tmp_path / "curve.toml"
    path.write_text(
        '[[curve]]\nfrequency = "1400 MHz"\ndate = "2025-01-01"\n'
        "elevation_range = [0, 90]\ncoefficients = [0.4, 0.01]\n"
    )
    return path


def test_scan_flux_scale():
    solution = calibration.solve_flux_scale(
        make_scan((1.0, 0.0)),
        make_scan((0.0, 1.0), seed=2),
        synthetic_source(),
        gain_elevation=False,
    )
    scale = solution["jy_per_count"]
    assert scale.sel(polarisation="AA").to_numpy() == pytest.approx(0.01, rel=3e-3)
    assert scale.sel(polarisation="BB").to_numpy() == pytest.approx(0.0125, rel=3e-3)
    assert scale.sel(polarisation="CR").to_numpy() == pytest.approx(
        np.sqrt(0.01 * 0.0125), rel=3e-3
    )
    assert "relative_gain" not in solution


def test_gain_elevation_correction(tmp_path):
    # Dish gain 0.8 at the calibrator's 40 deg and 1.0 at the target's 60 deg
    curve = _linear_curve(tmp_path)
    solution = calibration.solve_flux_scale(
        make_scan((1.0, 0.0), gain=80.0, elevation=40.0),
        make_scan((0.0, 1.0), gain=80.0, seed=2, elevation=40.0),
        synthetic_source(),
        gain_elevation=curve,
    )
    assert solution.attrs["elevation"] == pytest.approx(40)
    calibrated = calibration.apply_flux_calibration(_target(gain=100.0), solution)
    aa = calibrated["data"].sel(polarisation="AA").to_numpy()
    assert aa == pytest.approx(1000 / 100 + 1.5, rel=5e-3)


def test_missing_elevation():
    with pytest.raises(ValueError, match="ELEVATION_ANGLE"):
        calibration.solve_flux_scale(
            make_scan((1.0, 0.0)).drop_vars("ELEVATION_ANGLE"),
            make_scan((0.0, 1.0), seed=2),
            synthetic_source(),
        )


def _power_table():
    return pd.DataFrame(
        {
            "mjd": [1.0, 2.0, 3.0],
            "beam": "beam_0",
            "band": "band_0",
            "AA_step": [np.nan, 0.5, 1.02],
            "BB_step": [np.nan, 0.25, 0.99],
            "gap_minutes": [np.nan, 1.0, 1.0],
            "gain_step": [False, True, False],
        }
    )


def test_transfer_flux_scale():
    solution = xr.Dataset(
        {
            "jy_per_count": ("polarisation", [0.01, 0.01, 0.01, 0.01]),
            "counts": ("polarisation", [140.0, 112.0, 0.0, 0.0]),
        },
        coords={"polarisation": ["AA", "BB", "CR", "CI"]},
        attrs={"scan_mjd": 1.5},
    )
    later = calibration.transfer_flux_scale(solution, _power_table(), "band_0", 3.5)
    assert later["jy_per_count"].to_numpy() == pytest.approx(
        [0.02, 0.04, 0.02**0.5 * 0.04**0.5, 0.02**0.5 * 0.04**0.5]
    )
    assert later["counts"].sel(polarisation="AA") == pytest.approx(70)
    # Backwards in time from after the step
    earlier = calibration.transfer_flux_scale(
        solution.assign_attrs(scan_mjd=2.5), _power_table(), "band_0", 1.2
    )
    assert earlier["jy_per_count"].sel(polarisation="AA") == pytest.approx(0.005)
    # No step in between
    same = calibration.transfer_flux_scale(solution, _power_table(), "band_0", 1.9)
    assert same["jy_per_count"].to_numpy() == pytest.approx(0.01)


def test_transfer_warns_on_long_gap(caplog):
    table = _power_table()
    table.loc[1, "gap_minutes"] = 480
    solution = xr.Dataset(
        {"jy_per_count": ("polarisation", [0.01, 0.01])},
        coords={"polarisation": ["AA", "BB"]},
        attrs={"scan_mjd": 1.5},
    )
    calibration.transfer_flux_scale(solution, table, "band_0", 3.5)
    assert "480 min gap" in caplog.text


def test_find_cross_scans():
    arms = [
        _observation("ra1", 61061.0, 100.0),
        _observation("dec1", 61061.01, 100.0, direction=(0.0, 1.0)),
        _observation("elsewhere", 61061.02, 100.0, across=600.0),
        _observation("ra2", 61061.03, 100.0),
        _observation("ra3", 61061.04, 100.0),
        _observation("dec2", 61061.05, 100.0, direction=(0.0, 1.0)),
    ]
    pairs = calibration.find_cross_scans(arms, synthetic_source().position)
    names = [
        (str(a.filename).split("/")[-1], str(b.filename).split("/")[-1])
        for a, b in pairs
    ]
    assert names == [("ra1", "dec1"), ("ra3", "dec2")]


def _sdhdf(ds, label="band_0"):
    metadata = SDHDF.from_file(data_path("sdhdf_v4.0.hdf")).metadata
    band = SubBand(label, "beam_0", ds)
    return SDHDF(metadata, [Beam("beam_0", [band])])


def test_calibrate_sdhdf():
    solutions = calibration.solve_flux_scales(
        _sdhdf(make_scan((1.0, 0.0))),
        _sdhdf(make_scan((0.0, 1.0), seed=2)),
        synthetic_source(),
        cold_sky=None,
    )
    assert list(solutions) == [("beam_0", "band_0")]
    calibrated = _sdhdf(_target()).calibrate(solutions)
    data = calibrated["beam_0"]["band_0"].astronomy_dataset["data"]
    assert data.sel(polarisation="AA").to_numpy() == pytest.approx(11.5, rel=5e-3)
    last = calibrated.history.iloc[-1]
    assert "sdhdf.calibrate" in last.to_numpy().astype(str)
    with pytest.raises(KeyError, match="No band in the solutions covers"):
        _sdhdf(_target()).calibrate({})


def test_solutions_are_matched_by_frequency(caplog):
    solution = _solution()
    expected = _sdhdf(_target()).calibrate({("beam_0", "band_0"): solution})
    # ATOA products renumber bands, so a label can name other frequencies
    elsewhere = solution.assign_coords(frequency=solution["frequency"] + 1000)
    relabelled = {("beam_0", "band_0"): elsewhere, ("beam_0", "band_006"): solution}
    calibrated = _sdhdf(_target()).calibrate(relabelled)
    xr.testing.assert_identical(
        calibrated["beam_0"]["band_0"].astronomy_dataset,
        expected["beam_0"]["band_0"].astronomy_dataset,
    )
    assert "not covered" not in caplog.text
    in_ghz = solution.assign_coords(
        frequency=(
            "frequency",
            solution["frequency"].to_numpy() / 1e3,
            {"units": "GHz"},
        )
    )
    assert (
        calibration.select_solution(
            {("beam_0", "band_1"): in_ghz}, _sdhdf(_target())["beam_0"]["band_0"]
        )
        is in_ghz
    )
    with pytest.raises(KeyError, match="No band in the solutions covers beam_0/band_0"):
        _sdhdf(_target()).calibrate({("beam_0", "band_0"): elsewhere})


def test_partly_covered_band_is_reported(caplog):
    solution = _solution().sel(frequency=slice(None, 1400))
    calibrated = _sdhdf(_target()).calibrate({("beam_0", "band_0"): solution})
    assert "of 256 channels of beam_0/band_0 are not covered by the solutions" in (
        caplog.text
    )
    data = calibrated["beam_0"]["band_0"].astronomy_dataset["data"]
    assert np.isnan(data.sel(frequency=slice(1401, None))).all()
    assert np.isfinite(data.sel(frequency=slice(None, 1399))).all()


def test_scan_arms_are_matched_by_frequency():
    first = _sdhdf(make_scan((1.0, 0.0)))
    second = make_scan((0.0, 1.0), seed=2)
    other = second.assign_coords(frequency=second["frequency"] + 1000)

    def two_bands(band_0, band_1):
        bands = [
            SubBand("band_0", "beam_0", band_0),
            SubBand("band_1", "beam_0", band_1),
        ]
        return SDHDF(first.metadata, [Beam("beam_0", bands)])

    relabelled = two_bands(other, second)
    solutions = calibration.solve_flux_scales(
        first, relabelled, synthetic_source(), cold_sky=None
    )
    expected = calibration.solve_flux_scales(
        first, two_bands(second, other), synthetic_source(), cold_sky=None
    )
    xr.testing.assert_identical(
        solutions[("beam_0", "band_0")], expected[("beam_0", "band_0")]
    )
    assert relabelled.find_band_covering(first["beam_0"]["band_0"]).label == "band_1"
    with pytest.raises(KeyError, match="No band in 'x.hdf' covers beam_0/band_0"):
        replace(_sdhdf(other), filename=Path("x.hdf")).find_band_covering(
            first["beam_0"]["band_0"]
        )


def test_solution_netcdf_roundtrip(tmp_path):
    solution = _solution()
    path = tmp_path / "solution.nc"
    solution.to_netcdf(path)
    with xr.open_dataset(path) as read:
        assert read["jy_per_count"].to_numpy() == pytest.approx(
            solution["jy_per_count"].to_numpy()
        )
        assert read.attrs["calibrator"] == "test"
        assert "relative_gain" in read


def test_to_stokes_sdhdf():
    first = _sdhdf(make_scan((1.0, 0.0)))
    second = _sdhdf(make_scan((0.0, 1.0), seed=2))
    cold_sky = SDHDF(
        first.metadata,
        [Beam("beam_0", [SubBand("band_0", "beam_0", _target(), make_cold_sky())])],
    )
    solutions = calibration.solve_flux_scales(
        first, second, synthetic_source(), cold_sky=cold_sky
    )
    target = _target().assign_coords(
        PARALLACTIC_ANGLE=("time", np.zeros(_target().sizes["time"]))
    )
    stokes = _sdhdf(target).calibrate(solutions).to_stokes(solutions)
    data = stokes["beam_0"]["band_0"].astronomy_dataset["data"]
    assert list(data["polarisation"].to_numpy()) == ["I", "Q", "U", "V"]
    assert data.sel(polarisation="I").to_numpy() == pytest.approx(23.0, rel=5e-3)
    assert np.abs(data.sel(polarisation=["Q", "U", "V"]).to_numpy()).max() < 0.05
    assert "sdhdf.to_stokes" in stokes.history.iloc[-1].to_numpy().astype(str)
    calibrated = _sdhdf(target).calibrate(solutions)
    offset = calibrated.to_stokes(solutions, angle_offset=10 * u.deg)
    rotated = calibrated.to_stokes(solutions, feed_angle=35 * u.deg)
    xr.testing.assert_allclose(
        offset["beam_0"]["band_0"].astronomy_dataset["data"],
        rotated["beam_0"]["band_0"].astronomy_dataset["data"],
    )
