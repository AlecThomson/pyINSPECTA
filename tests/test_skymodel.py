from __future__ import annotations

import io
import json

import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord

from sdhdf import skymodel
from sdhdf.skymodel import (
    FluxModel,
    PolarisationModel,
    SkyModel,
    Source,
    integrate_beam_polarisation,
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


def test_toml_roundtrip(tmp_path):
    source = Source(
        "PKS 0043-424",
        SkyCoord("00:46:17.75", "-42:07:51.5", unit=(u.hourangle, u.deg)),
        flux=(FluxModel(1 * u.GHz, (1.0, -0.5), mjd=61000.5, reference="test"),),
        polarisation=PolarisationModel(
            943.5 * u.MHz, 0.15, 151.4 * u.deg, 3.3 * u.rad / u.m**2, "test"
        ),
        aliases=("0043-424",),
    )
    path = tmp_path / "sky.toml"
    SkyModel.builtin().with_sources(source).to_file(path)
    read = SkyModel.from_file(path)
    assert len(read.sources) == 2
    back = read.source("0043-424")
    assert back.position.separation(source.position).to_value(u.arcsec) < 0.1
    assert back.flux == source.flux
    assert back.polarisation == source.polarisation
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


def test_query_vizier_parses_tsv(monkeypatch):
    tsv = (
        "#RESOURCE=x\n#Column\tName\n\n"
        "Name\tFTotI\t_r\n \tJy\tarcmin\n----\t----\t----\n"
        "RACS_1 \t 1.5\t 0.2\nRACS_2 \t 2.5\t 0.4\n"
    )
    monkeypatch.setattr(
        skymodel.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(tsv.encode()),
    )
    rows = skymodel.query_vizier(
        "t", SkyCoord(0, 0, unit="deg"), 1 * u.arcmin, ["Name", "FTotI"]
    )
    assert rows["Name"].tolist() == ["RACS_1", "RACS_2"]
    assert rows["FTotI"].tolist() == [1.5, 2.5]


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
