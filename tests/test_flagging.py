from __future__ import annotations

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
