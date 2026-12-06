from __future__ import annotations

import sys

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import data_path

from sdhdf import SDHDF, flagging


def _rfi(f0, f1, rcvr="all", mjd0=0, mjd1=999999, obs="Parkes"):
    return pd.DataFrame(
        [[1, obs, rcvr, f0, f1, mjd0, mjd1, "test"]],
        columns=flagging.get_persistent_rfi().columns,
    )


@pytest.fixture
def band():
    # Its first band covers 829-830 MHz
    return SDHDF.from_file(data_path("sdhdf_v3.0.hdf")).subbands[0].astronomy_dataset


def test_bundled_table_does_not_flag_clean_band(band):
    """Regression: previously every channel outside any RFI range was flagged."""
    rfi = flagging.get_persistent_rfi("Parkes")
    out = flagging.flag_persistent_rfi(band, rfi, telescope="Parkes")
    assert not bool(out["flags"].any())


def test_flags_only_overlapping_channels(band):
    out = flagging.flag_persistent_rfi(band, _rfi(829.5, 831.0))
    freq = out["frequency"].to_numpy()
    flags = out["flags"].to_numpy()
    assert flags[:, freq >= 829.5].all()
    assert not flags[:, freq < 829.5].any()


def test_frequency_in_hz(band):
    in_hz = band.assign_coords(
        frequency=("frequency", band["frequency"].to_numpy() * 1e6, {"units": "Hz"})
    )
    expected = flagging.flag_persistent_rfi(band, _rfi(829.5, 831.0))["flags"]
    out = flagging.flag_persistent_rfi(in_hz, _rfi(829.5, 831.0))["flags"]
    assert bool(out.any())
    np.testing.assert_array_equal(out.to_numpy(), expected.to_numpy())


def test_receiver_and_telescope_selection(band):
    assert not flagging.flag_persistent_rfi(
        band, _rfi(829, 831, rcvr="MB"), receiver="UWL"
    )["flags"].any()
    assert flagging.flag_persistent_rfi(
        band, _rfi(829, 831, rcvr="UWL"), receiver="uwl"
    )["flags"].all()
    assert flagging.flag_persistent_rfi(band, _rfi(829, 831), telescope="Murriyang")[
        "flags"
    ].all()
    assert not flagging.flag_persistent_rfi(
        band, _rfi(829, 831, obs="ATCA"), telescope="Parkes"
    )["flags"].any()


def test_mjd_range(band):
    mjd = band["time"].to_numpy()
    out = flagging.flag_persistent_rfi(
        band, _rfi(829, 831, mjd0=mjd[1] - 1e-7, mjd1=mjd[1] + 1)
    )
    assert not out["flags"].isel(time=0).any()
    assert out["flags"].isel(time=1).all()


def test_flags_are_never_cleared(band):
    first = flagging.flag_persistent_rfi(band, _rfi(829.0, 829.2))
    second = flagging.flag_persistent_rfi(first, _rfi(829.8, 830.0))
    assert int(second["flags"].sum()) == int(first["flags"].sum()) + int(
        flagging.flag_persistent_rfi(band, _rfi(829.8, 830.0))["flags"].sum()
    )


def test_box_filter_covers_all_channels():
    spectrum = np.ones(1050)
    spectrum[-3] = 1e6  # in the remainder that used to be skipped
    mask = flagging.apply_box_filter(spectrum, sigma=3, window=10)
    assert mask[-3]
    assert mask.sum() == 1


def test_box_filter_window_wider_than_spectrum():
    spectrum = np.ones(10)
    spectrum[5] = 100
    mask = flagging.apply_box_filter(spectrum, window=100)
    assert mask.shape == (10,)
    assert mask[5]


def test_sigma_clip_finds_spike(band):
    data = band["data"].load()
    data[:, :2, 100, :] = 1e9
    out = flagging.flag_sigma_clip(band.assign(data=data), sigma=5, width=32)
    assert out["flags"].dims == ("time", "frequency")
    assert out["flags"].isel(frequency=100).all()
    # The band's 3.9 kHz channels: 0.125 MHz is 32 channels
    in_mhz = flagging.flag_sigma_clip(
        band.assign(data=data), sigma=5, width=0.125 * u.MHz
    )
    xr.testing.assert_identical(in_mhz["flags"], out["flags"])


def test_sigma_clip_skips_windows_of_too_few_channels(band, caplog):
    data = band["data"].load()
    data[:, :2, 100, :] = 1e9
    spiked = band.assign(data=data)
    out = flagging.flag_sigma_clip(spiked, width=0.02 * u.MHz)
    assert "hold 5 channels, too few" in caplog.text
    xr.testing.assert_identical(out["flags"], band["flags"])
    with pytest.raises(TypeError, match="number of samples"):
        flagging.flag_sigma_clip(spiked, width=0.125)  # ty: ignore[invalid-argument-type]


def test_auto_flag_records_skipped_clipping():
    obs = SDHDF.from_file(data_path("uwl_250104_134956.join.hdf"))
    # 0.5 MHz channels: 8 MHz windows hold 16 channels and 2 MHz windows 4
    clipped = obs.auto_flag_rfi(flag_persistent=False)
    assert clipped.history["PROCESS_DESCRIPTION"].iloc[-1] == (
        "Flagged outliers by windowed sigma clipping"
    )
    skipped = obs.auto_flag_rfi(width=2 * u.MHz, flag_persistent=False)
    assert skipped.history["PROCESS_DESCRIPTION"].iloc[-1] == (
        "Skipped sigma clipping: too few channels per window"
    )
    # 62.5 kHz channels in band_005 and 0.49 kHz in the zoom band_006
    mixed = SDHDF.from_file(data_path("uwl_230407_091401.join.hdf")).auto_flag_rfi(
        width=0.5 * u.MHz, flag_persistent=False
    )
    assert mixed.history["PROCESS_DESCRIPTION"].iloc[-1] == (
        "Flagged outliers by windowed sigma clipping, except in "
        "beam_0/band_005 (too few channels per window)"
    )


def test_sdhdf_auto_flag_records_history():
    sdhdf = SDHDF.from_file(data_path("sdhdf_v3.0.hdf"))
    sdhdf = sdhdf.auto_flag_rfi()
    assert list(sdhdf.history["PROCESS"].iloc[-2:]) == [
        "sdhdf.flag_persistent_rfi",
        "sdhdf.auto_flag_rfi",
    ]


def _scan(n_time=200, n_chan=256, seed=0, width=3.4):
    """A scan over a source as bright as the system, crossing the beam in the middle.

    A ``width`` of 3.4 integrations is a fast PEGASUS science scan, 25 a
    calibrator cross scan. The beam narrows with frequency.
    """
    rng = np.random.default_rng(seed)
    time = 60000 + np.arange(n_time) * 0.26 / 86400
    frequency = np.linspace(1000, 1128, n_chan)
    bandpass = 1 + 0.5 * np.sin(frequency / 7)
    sigma = width * frequency.mean() / frequency
    offset = np.arange(n_time)[:, None] - n_time / 2
    source = np.exp(-0.5 * (offset / sigma) ** 2)
    ripple = 1 + 0.05 * np.sin(2 * np.pi * frequency / 5.7)
    power = bandpass * (1 + source * (frequency / 1000) ** -0.7 * ripple)
    power = power * (1 + 0.002 * rng.standard_normal(power.shape))
    power[::3, 50] *= 1.2
    power[40:46, 120:124] *= 1.5
    data = np.stack([100 * power, 80 * power], axis=1)[..., None]
    flags = np.zeros((n_time, n_chan), dtype=bool)
    flags[:, 200] = True
    return xr.Dataset(
        {
            "data": (("time", "polarisation", "frequency", "bin"), data),
            "flags": (("time", "frequency"), flags),
        },
        coords={
            "time": time,
            "polarisation": ["AA", "BB"],
            "frequency": frequency,
            "bin": [0],
        },
    )


def test_remove_sky_power_keeps_rfi_only():
    ds = _scan()
    aa = ds["data"].sel(polarisation="AA", bin=0).to_numpy()
    flags = ds["flags"].to_numpy()
    residual = flagging.remove_sky_power(aa / np.median(aa, axis=0), flags)
    assert residual.shape == aa.shape
    clean = np.ones(aa.shape[1], dtype=bool)
    clean[[50, 120, 121, 122, 123, 200]] = False
    # The source, its changing width and the ripple are gone; the noise is 0.2%
    assert np.std(residual[95:106, clean]) < 0.003
    assert np.median(residual[40:46, 120:124]) > 1.3


@pytest.mark.parametrize(("n_time", "width"), [(200, 3.4), (400, 25)])
def test_flag_aoflagger_flags_rfi_and_keeps_source(n_time, width):
    pytest.importorskip("aoflagger")
    ds = _scan(n_time=n_time, width=width)
    out = flagging.flag_aoflagger(ds)
    flags = out["flags"].to_numpy()
    assert out["flags"].dims == ("time", "frequency")
    assert flags[::3, 50].all()
    assert flags[40:46, 120:124].all()
    assert flags[:, 200].all()
    assert not ds["flags"].to_numpy()[:, 50].any()
    clean = np.ones(flags.shape[1], dtype=bool)
    clean[45:56] = clean[115:129] = clean[195:206] = False
    source = slice(n_time // 2 - int(1.5 * width), n_time // 2 + int(1.5 * width) + 1)
    assert flags[source, clean].mean() < 0.01


def test_flag_aoflagger_records_history():
    pytest.importorskip("aoflagger")
    obs = SDHDF.from_file(data_path("uwl_250104_134956.join.hdf")).flag_aoflagger()
    assert list(obs.history["PROCESS"].iloc[-2:]) == [
        "sdhdf.flag_persistent_rfi",
        "sdhdf.flag_aoflagger",
    ]
    assert obs.history["PROCESS_ARGUMENTS"].iloc[-1] == '{"strategy": "bundled"}'


def test_flag_aoflagger_needs_aoflagger(monkeypatch):
    monkeypatch.setitem(sys.modules, "aoflagger", None)
    with pytest.raises(ImportError, match=r"sdhdf\[aoflagger\]"):
        flagging.flag_aoflagger(_scan())


def _grid(n_time, n_chan, seconds, channel_width, frequency_units="MHz"):
    time = 60000 + (np.arange(n_time) + 0.5) * seconds / 86400
    frequency = 1000 + (np.arange(n_chan) + 0.5) * channel_width
    if frequency_units == "Hz":
        frequency = frequency * 1e6
    return xr.Dataset(
        {"flags": (("time", "frequency"), np.zeros((n_time, n_chan), dtype=bool))},
        coords={
            "time": ("time", time, {"units": "d"}),
            "frequency": ("frequency", frequency, {"units": frequency_units}),
        },
    )


def test_transfer_flags_to_coarser_samples():
    fine = _grid(40, 16, 0.25, 0.5, frequency_units="Hz")["flags"]
    fine[5, 9] = True  # 1.375 s, 1004.75 MHz
    fine[35, 0] = True  # 8.875 s, after the coarse data end
    coarse = _grid(3, 4, 2.5, 2)
    out = flagging.transfer_flags(fine, coarse)["flags"].to_numpy()
    expected = np.zeros((3, 4), dtype=bool)
    expected[0, 2] = True
    np.testing.assert_array_equal(out, expected)


def test_flag_aoflagger_flags_diode_data(monkeypatch):
    def flag_first_integration(ds, **_):
        return ds.assign(flags=ds["flags"] | (ds["time"] == ds["time"].to_numpy()[0]))

    monkeypatch.setattr(flagging, "flag_aoflagger", flag_first_integration)
    sb = SDHDF.from_file(data_path("uwl_250104_134956.join.hdf")).subbands[0]
    sb = sb.apply(lambda ds: ds.assign(flags=ds["flags"] & False))
    after = sb.flag_aoflagger().calibrator_dataset
    assert after is not None
    # 10 s diode integrations: the first holds the first astronomy integration
    np.testing.assert_array_equal(after["flags"].any("frequency"), [True, False])
    assert bool(after["flags"].isel(time=0).all())


def _diode(n_time=20, n_chan=64, seed=1):
    rng = np.random.default_rng(seed)
    shape = (n_time, 4, n_chan, 1)
    off = 100 + 0.1 * rng.standard_normal(shape)
    on = 110 + 0.1 * rng.standard_normal(shape)
    ds = _grid(n_time, n_chan, 5, 1)
    dims = ("time", "polarisation", "frequency", "bin")
    return ds.assign(on=(dims, on), off=(dims, off)).assign_coords(
        polarisation=["AA", "BB", "CR", "CI"], bin=[0]
    )


def test_flag_noisy_diode_channels():
    ds = _diode()
    rng = np.random.default_rng(2)
    ds["on"][:, 1, 10, 0] += 5 * rng.standard_normal(20)  # steady RFI in BB
    ds["on"][:, 2, 20, 0] += 5 * rng.standard_normal(20)  # cross products are ignored
    ds["on"][3, 0, 30, 0] += 1000  # already flagged
    ds["flags"][3, 30] = True
    ds["on"][0, 0, 40, 0] += 1000  # the one sample left in a mostly flagged channel
    ds["flags"][1:, 40] = True
    flags = flagging.flag_noisy_diode_channels(ds)["flags"]
    assert flags.dims == ("time", "frequency")
    assert flags[:, 10].all()
    assert flags[:, 40].all()
    assert int(flags.sum()) == 20 + 1 + 20
