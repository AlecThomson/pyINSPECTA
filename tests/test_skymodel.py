from __future__ import annotations

import importlib.util
import io
import json
from importlib import resources
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord, SkyOffsetFrame

from sdhdf import skymodel
from sdhdf.skymodel import (
    FluxModel,
    PolarisationModel,
    SkyModel,
    Source,
    TabulatedPolarisation,
    integrate_beam_polarisation,
    rotate_to_local_north,
)


def test_builtin_1934_reynolds():
    source = SkyModel.builtin().source("PKS 1934-638")
    # Reynolds (1994) gives about 14.9 Jy at 1.4 GHz
    assert source.flux_density(1400 * u.MHz).to_value(u.Jy) == pytest.approx(
        14.91, abs=0.01
    )


@pytest.mark.parametrize(
    "name", ["PKS 1934-638", "1934-638", "pks1934-638", "J1939-6342"]
)
def test_lookup_by_alias(name):
    assert SkyModel.builtin().source(name).name == "PKS 1934-638"


def test_unknown_source():
    with pytest.raises(KeyError):
        SkyModel.builtin().source("0000-000")


def test_linear_flux_model():
    model = FluxModel(1 * u.GHz, (2.0, 3.0), log=False)
    assert model.flux_density(2 * u.GHz).to_value(u.Jy) == pytest.approx(8.0)


def test_nearest_epoch():
    position = SkyCoord(0, 0, unit="deg")
    source = Source(
        "a",
        position,
        flux=(
            FluxModel(1 * u.GHz, (0.0,), mjd=100),
            FluxModel(1 * u.GHz, (1.0,), mjd=200),
        ),
    )
    assert source.flux_density(1 * u.GHz, mjd=120).to_value(u.Jy) == pytest.approx(1)
    assert source.flux_density(1 * u.GHz, mjd=190).to_value(u.Jy) == pytest.approx(10)
    # The latest epoch without an mjd
    assert source.flux_density(1 * u.GHz).to_value(u.Jy) == pytest.approx(10)


def test_angle_needs_rotation_measure():
    pol = PolarisationModel(1 * u.GHz, 0.1, 10 * u.deg)
    with pytest.raises(ValueError, match="rotation measure"):
        pol.angle_at(2 * u.GHz)


def test_angle_at():
    pol = PolarisationModel(
        1 * u.GHz, 0.1, 10 * u.deg, rotation_measure=10 * u.rad / u.m**2
    )
    wavelength_sq = (0.299792458**2) * (1 / 0.5**2 - 1)  # m^2, 0.5 GHz vs 1 GHz
    expected = 10 + np.degrees(10 * wavelength_sq)
    assert pol.angle_at(0.5 * u.GHz).to_value(u.deg) == pytest.approx(expected)
    assert pol.angle_at(1 * u.GHz).to_value(u.deg) == pytest.approx(10)


def test_fraction_power_law():
    # TL24 define p as proportional to lambda ** beta
    pol = PolarisationModel(1400 * u.MHz, 0.077, 0 * u.deg, fraction_index=-0.83)
    assert pol.fraction_at(1400 * u.MHz) == pytest.approx(0.077)
    assert pol.fraction_at(2800 * u.MHz) == pytest.approx(0.077 * 0.5**-0.83)
    assert pol.covers([100, 1e6] * u.MHz).all()


def test_tabulated_interpolates_in_wavelength_squared():
    table = TabulatedPolarisation(
        [2.0, 1.0] * u.GHz, (0.2, 0.1), [-170.0, 170.0] * u.deg
    )
    # Halfway in wavelength squared between 1 and 2 GHz
    middle = 1 / np.sqrt((1 / 1.0**2 + 1 / 2.0**2) / 2) * u.GHz
    assert table.fraction_at(middle) == pytest.approx(0.15)
    # 170 and -170 deg are 20 deg apart across the wrap
    angle = table.angle_at(middle).to_value(u.deg)
    assert (angle + 90) % 180 - 90 == pytest.approx(0, abs=1e-9)
    outside = table.fraction_at([0.5, 1.0, 3.0] * u.GHz)
    assert np.isnan(outside[[0, 2]]).all()
    assert outside[1] == pytest.approx(0.1)


def test_choose_polarisation_models():
    def model(mjd, low=1.0, high=2.0):
        return PolarisationModel(
            1 * u.GHz,
            0.1,
            0 * u.deg,
            frequency_range=(low * u.GHz, high * u.GHz),
            mjd=mjd,
        )

    source = Source(
        "a",
        SkyCoord(0, 0, unit="deg"),
        polarisation=(
            model(100),
            model(200, low=1.5, high=3.0),
            model(300, low=0.5),
        ),
    )
    frequency = [0.7, 1.2, 1.7, 2.5, 4.0] * u.GHz
    np.testing.assert_array_equal(
        source.choose_polarisation_models(frequency, mjd=120), [2, 0, 0, 1, -1]
    )
    np.testing.assert_array_equal(
        source.choose_polarisation_models(frequency, mjd=190), [2, 0, 1, 1, -1]
    )
    # The latest without an mjd
    np.testing.assert_array_equal(
        source.choose_polarisation_models(frequency), [2, 2, 2, 1, -1]
    )


def test_one_polarisation_table_reads():
    sky = SkyModel.from_toml(
        '[[source]]\nname = "a"\nra = "0:0:0"\ndec = "0:0:0"\n'
        "[source.polarisation]\n"
        'reference_frequency = "1 GHz"\nfraction = 0.1\nangle = "10 deg"\n'
    )
    (model,) = sky.source("a").polarisation
    assert isinstance(model, PolarisationModel)
    assert model.frequency_range is None


def test_builtin_polarisation_calibrators():
    sky = SkyModel.builtin()
    # TL24 (J/AJ/167/273) at 1.4 GHz
    (tl24,) = sky.source("J0108+0134").polarisation
    assert isinstance(tl24, PolarisationModel)
    assert tl24.fraction_at(1400 * u.MHz) == pytest.approx(0.0388)
    assert tl24.angle_at(1400 * u.MHz).to_value(u.deg) == pytest.approx(-86.5)
    assert tl24.rotation_measure is not None
    assert tl24.rotation_measure.to_value(u.rad / u.m**2) == pytest.approx(-8.1)
    # 3C138 from TL24 at L band and PB13 above it
    source = sky.source("3C 138")
    frequency = [1000, 2000, 5000] * u.MHz
    chosen = source.choose_polarisation_models(frequency, mjd=60000)
    names = [source.polarisation[i].reference.split(",")[0] for i in chosen]
    assert names == [
        "Taylor & Legodi 2024",
        "Perley & Butler 2013",
        "Perley & Butler 2013",
    ]
    assert source.polarisation[chosen[2]].angle_at(5000 * u.MHz).to_value(
        u.deg
    ) == pytest.approx(-11)


def test_toml_roundtrip(tmp_path):
    source = Source(
        "PKS 0043-424",
        SkyCoord("00:46:17.75", "-42:07:51.5", unit=(u.hourangle, u.deg)),
        flux=(FluxModel(1 * u.GHz, (1.0, -0.5), mjd=61000.5, reference="test"),),
        polarisation=(
            PolarisationModel(
                943.5 * u.MHz,
                0.15,
                151.4 * u.deg,
                3.3 * u.rad / u.m**2,
                "test",
                fraction_index=-0.5,
                frequency_range=(744 * u.MHz, 1032 * u.MHz),
                mjd=60000.0,
            ),
            TabulatedPolarisation(
                [1.05, 1.45] * u.GHz, (0.056, 0.075), [-14.0, -11.0] * u.deg, mjd=1.0
            ),
        ),
        aliases=("0043-424",),
    )
    path = tmp_path / "sky.toml"
    SkyModel.builtin().with_sources(source).to_file(path)
    read = SkyModel.from_file(path)
    assert len(read.sources) == len(SkyModel.builtin().sources) + 1
    back = read.source("0043-424")
    assert back.position.separation(source.position).to_value(u.arcsec) < 0.1
    assert back.flux == source.flux
    assert back.polarisation[0] == source.polarisation[0]
    table = back.polarisation[1]
    assert isinstance(table, TabulatedPolarisation)
    np.testing.assert_allclose(table.frequency.to_value(u.GHz), [1.05, 1.45])
    np.testing.assert_allclose(table.angle.to_value(u.deg), [-14.0, -11.0])
    assert table.fraction == (0.056, 0.075)
    assert table.mjd == 1.0
    assert read.source("1934-638").flux_density(
        1.4 * u.GHz
    ) == SkyModel.builtin().source("1934-638").flux_density(1.4 * u.GHz)


def test_with_sources_replaces():
    position = SkyCoord(0, 0, unit="deg")
    model = SkyModel((Source("a", position),)).with_sources(
        Source("A", position, aliases=("b",))
    )
    assert [s.name for s in model.sources] == ["A"]


def test_nearest():
    model = SkyModel.builtin()
    near = SkyCoord("19:39:30", "-63:40:00", unit=(u.hourangle, u.deg))
    nearest = model.nearest(near, 10 * u.arcmin)
    assert nearest is not None
    assert nearest.name == "PKS 1934-638"
    assert model.nearest(near, 1 * u.arcmin) is None


def _components() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": ["a", "a", "b", "c", "d"],
            "FTotI": [2.0, 2.0, 1.0, 5.0, 1.0],
            "FracPol": [0.5, 0.4, 0.5, 0.001, 0.9],
            "PolPA": [30.0, 0.0, 30.0, 80.0, 80.0],
            "RM": [0.0, 0.0, 0.0, 0.0, 0.0],
            "refFreqPol": [1e9, 1e9, 1e9, 1e9, 1e9],
            "SNRpolint": [50.0, 20.0, 30.0, 1.0, 50.0],
            "_r": [0.0, 0.0, 0.0, 0.0, 1e3],
        }
    )


def test_beam_polarisation():
    pol = integrate_beam_polarisation(_components(), 10 * u.arcmin, 1 * u.GHz)
    # a (best duplicate) and b at 30 deg; c too faint in polarisation; d outside the beam
    assert pol.angle.to_value(u.deg) == pytest.approx(30)
    assert pol.fraction == pytest.approx((1.0 + 0.5) / 8.0)
    assert pol.rotation_measure is not None
    assert pol.rotation_measure.to_value(u.rad / u.m**2) == pytest.approx(0)


def _component_near_field(field, d_ra, d_dec, **columns):
    with resources.as_file(
        resources.files("sdhdf.data") / "spice_racs_fields.csv"
    ) as path:
        fields = pd.read_csv(path, comment="#", index_col="FIELD_NAME")
    ra0, dec0 = fields.loc[field, ["RA_DEG", "DEC_DEG"]]
    row = {
        "TileID": field,
        "RAJ2000": ra0 + d_ra,
        "DEJ2000": dec0 + d_dec,
        "PolPA": 10.0,
    }
    return pd.DataFrame([row | columns]), (ra0, dec0)


@pytest.mark.parametrize("field", ["RACS_0041-41", "RACS_1413-70", "RACS_0000+37"])
def test_rotate_to_local_north_uses_the_boresight_frame(field):
    components, (ra0, dec0) = _component_near_field(field, 3.0, -2.0)
    # Boresight north is the latitude direction of a frame centred on the boresight
    frame = SkyOffsetFrame(origin=SkyCoord(ra0, dec0, unit="deg"))
    position = SkyCoord(components["RAJ2000"], components["DEJ2000"], unit="deg")[0]
    offset = position.transform_to(frame)
    up = SkyCoord(offset.lon, offset.lat + 1 * u.arcsec, frame=frame).icrs
    expected = position.position_angle(up).to_value(u.deg)
    rotated = rotate_to_local_north(components)["PolPA"].iloc[0]
    assert (rotated - 10.0 - expected + 180) % 360 - 180 == pytest.approx(0, abs=1e-4)


def test_rotate_to_local_north_checks_the_boresight():
    components, _ = _component_near_field("RACS_0041-41", 1.0, 0.0, Sep=2.0)
    with pytest.raises(ValueError, match="boresight"):
        rotate_to_local_north(components)
    with pytest.raises(KeyError):
        rotate_to_local_north(components.assign(TileID="RACS_9999-99"))


def test_beam_polarisation_rotates_to_reference():
    components = _components().iloc[[0]].assign(RM=20.0, refFreqPol=1.2e9)
    pol = integrate_beam_polarisation(components, 10 * u.arcmin, 1 * u.GHz)
    expected = PolarisationModel(
        1.2 * u.GHz, 0.5, 30 * u.deg, 20 * u.rad / u.m**2
    ).angle_at(1 * u.GHz)
    assert pol.angle.to_value(u.deg) == pytest.approx(expected.to_value(u.deg) % 180)


class _Response(io.BytesIO):
    """A fake HTTP response."""


def test_fetch_atca_source(monkeypatch):
    replies = {
        "info": {
            "name": "0407-658",
            "rightascension": "04:08:20.380",
            "declination": "-65:45:09.08",
        },
        "band_timeseries": {
            "time_series": [
                {
                    "observation_mjd": "55613.3",
                    "fluxdensity_coefficients": [
                        "1.361E+00",
                        "-1.195E+00",
                        "7.434E-02",
                        "log",
                    ],
                },
                {
                    "observation_mjd": "49521.8",
                    "fluxdensity_coefficients": ["10.0", "1.0"],
                },
            ]
        },
    }

    def urlopen(_url, data, **_kwargs):
        action = dict(p.split("=") for p in data.decode().split("&"))["action"]
        return _Response(json.dumps(replies[action]).encode())

    monkeypatch.setattr(skymodel.urllib.request, "urlopen", urlopen)
    source = skymodel.fetch_atca_source("0407-658")
    assert [m.mjd for m in source.flux] == [49521.8, 55613.3]
    assert source.flux[0].log is False
    # The 2011 model gives about 15.4 Jy at 1.4 GHz
    assert source.flux_density(1.4 * u.GHz, mjd=61061).to_value(u.Jy) == pytest.approx(
        15.42, abs=0.01
    )


def test_fetch_atca_unknown(monkeypatch):
    monkeypatch.setattr(
        skymodel.urllib.request, "urlopen", lambda *_args, **_kwargs: _Response(b"{}")
    )
    with pytest.raises(KeyError):
        skymodel.fetch_atca_source("nothing")


def test_position_resolved_with_sesame(monkeypatch: pytest.MonkeyPatch) -> None:
    position = SkyCoord(11.574 * u.deg, -42.131 * u.deg)
    names = []

    def from_name(name: str) -> SkyCoord:
        names.append(name)
        return position

    monkeypatch.setattr(SkyCoord, "from_name", from_name)
    sky = SkyModel.from_toml('[[source]]\nname = "Test source"\n')
    assert names == ["Test source"]
    assert sky.source("Test source").position.separation(position).arcsec < 1e-6


@pytest.mark.network
def test_builtin_calibrators_match_sources():
    script = Path(__file__).parents[1] / "scripts" / "build_calibrators.py"
    spec = importlib.util.spec_from_file_location("build_calibrators", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shipped = (resources.files("sdhdf.data") / "calibrators.toml").read_text(
        encoding="utf-8"
    )
    assert module.build_calibrators("vizier.cfa.harvard.edu") == shipped


@pytest.mark.network
def test_example_spice_racs_model_matches_source():
    data = Path(__file__).parents[1] / "docs" / "examples" / "data"
    spec = importlib.util.spec_from_file_location(
        "spice_racs_model", data / "spice_racs_model.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shipped = (data / "calibrators.toml").read_text(encoding="utf-8")
    assert module.pks_0043_424().to_toml() in shipped
