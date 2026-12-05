from __future__ import annotations

import astropy.units as u
import h5py
import numpy as np
import pandas as pd
import pytest
from conftest import data_path

from sdhdf import SDHDF
from sdhdf.attributes import parse_unit
from sdhdf.definition import definition
from sdhdf.reader import mjd_from_columns
from sdhdf.tables import SDHDFTable, column_units


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("sdhdf_v1.9.3.hdf", "1.9.3"),
        ("sdhdf_v2.0.hdf", "2.0"),
        ("sdhdf_v2.1.hdf", "2.1"),
        ("sdhdf_v2.2.hdf", "2.2"),
        ("sdhdf_v3.0.hdf", "3.0"),
        ("sdhdf_v4.0.hdf", "4.0"),
        ("sdhdf_template_v2.9.hdf", "2.9"),
        ("sdhdf_template_v3.0.hdf", "3.0"),
        ("sdhdf_template_v4.0.hdf", "4.0"),
    ],
)
def test_version_detected(name, version):
    assert SDHDF.from_file(data_path(name)).metadata.version == version


def test_common_representation(any_file):
    """Every version is read into the same canonical structure."""
    sdhdf = SDHDF.from_file(any_file)
    assert sdhdf.beams
    for sb in sdhdf.subbands:
        ds = sb.astronomy_dataset
        assert ds["data"].dims == definition().data_dims
        assert set(ds["flags"].dims) <= set(definition().data_dims)
        assert set(ds["weights"].dims) <= set(definition().data_dims)
        assert ds["flags"].dtype == bool
        assert ds.sizes["frequency"] == ds["frequency"].size
        assert all(isinstance(d, str) and type(d) is str for d in ds["data"].dims)
        assert ds["frequency"].attrs["units"] == "MHz"
        if ds.sizes["polarisation"] == 4:
            assert list(ds["polarisation"].to_numpy()) == ["AA", "BB", "CR", "CI"]
        assert np.all(np.asarray(ds["weights"]) >= 0)


def test_metadata_tables_use_v4_names(test_file):
    sdhdf = SDHDF.from_file(test_file)
    ph = sdhdf.metadata.primary_header
    for col in (
        "HEADER_DEFINITION_VERSION",
        "TELESCOPE",
        "RECEIVER",
        "CALIBRATION_MODE",
    ):
        assert col in ph
    ds = sdhdf.subbands[0].astronomy_dataset
    for coord in (
        "MJD",
        "FRACTIONAL_MJD",
        "PARALLACTIC_ANGLE",
        "AZIMUTH_ANGLE",
        "ELEVATION_ANGLE",
    ):
        assert coord in ds.coords, coord
    mjd = ds["MJD"].to_numpy() + ds["FRACTIONAL_MJD"].to_numpy()
    np.testing.assert_allclose(ds["time"].to_numpy(), mjd)
    assert np.all(ds["time"].to_numpy() > 50000)


@pytest.mark.parametrize(
    ("name", "n_cal_chan"),
    [("sdhdf_v2.0.hdf", 128), ("sdhdf_v3.0.hdf", 256), ("sdhdf_v4.0.hdf", 256)],
)
def test_calibrator_data(name, n_cal_chan):
    cal = SDHDF.from_file(data_path(name)).subbands[0].calibrator_dataset
    assert cal is not None
    assert {"on", "off", "binned"} <= set(cal.data_vars)
    assert cal.sizes["frequency"] == n_cal_chan
    assert cal.sizes["cal_bin"] == 32


def test_lazy_and_in_memory_agree(test_file):
    lazy = SDHDF.from_file(test_file).subbands[0].astronomy_dataset
    eager = SDHDF.from_file(test_file, in_memory=True).subbands[0].astronomy_dataset
    assert lazy["data"].chunks is not None
    assert eager["data"].chunks is None
    np.testing.assert_array_equal(lazy["data"].to_numpy(), eager["data"].to_numpy())


def test_lazy_arrays_pickle(test_file):
    import pickle  # noqa: PLC0415

    ds = SDHDF.from_file(test_file).subbands[0].astronomy_dataset
    restored = pickle.loads(pickle.dumps(ds))
    np.testing.assert_array_equal(restored["data"].to_numpy(), ds["data"].to_numpy())


def test_fractional_mjd_in_seconds():
    table = SDHDFTable(
        pd.DataFrame({"MJD": [60312, 60312], "FRACTIONAL_MJD": [31242.0, 31252.0]}),
        units={"MJD": "days", "FRACTIONAL_MJD": "seconds"},
    )
    np.testing.assert_allclose(
        mjd_from_columns(table, "test"), 60312 + np.array([31242.0, 31252.0]) / 86400
    )


def test_fractional_mjd_beyond_a_day_needs_a_unit():
    table = SDHDFTable(
        pd.DataFrame({"MJD": [60312], "FRACTIONAL_MJD": [31242.0]}),
    )
    with pytest.raises(ValueError, match="seconds"):
        mjd_from_columns(table, "test")


def test_written_mjd_has_units(tmp_path):
    out = tmp_path / "out.hdf"
    SDHDF.from_file(data_path("sdhdf_v3.0.hdf")).write(out)
    with h5py.File(out) as h5:
        units = column_units(h5["beam_0/band_SB0/metadata/observation_parameters"], {})
    assert parse_unit(units["MJD"], "") == u.d
    assert parse_unit(units["FRACTIONAL_MJD"], "") == u.d


@pytest.mark.parametrize(("factor", "warns"), [(2.0, True), (1.0, False), (0.0, False)])
def test_normalisation_factor_other_than_one_warns(copy_of, caplog, factor, warns):
    path = copy_of("sdhdf_v3.0.hdf")
    with h5py.File(path, "r+") as h5:
        h5["beam_0/band_SB0/astronomy_data/data"].attrs["NORMALISATION_FACTOR"] = factor
    sdhdf = SDHDF.from_file(path)
    assert ("NORMALISATION_FACTOR" in caplog.text) == warns
    data = sdhdf.subbands[0].astronomy_dataset["data"]
    assert float(data.attrs["NORMALISATION_FACTOR"]) == factor
