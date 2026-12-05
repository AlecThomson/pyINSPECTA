from __future__ import annotations

import shutil
from importlib import resources
from pathlib import Path

import pytest


def template_dir() -> Path:
    return Path(__file__).parent / "data" / "templates"


def bundled_test_files() -> list[str]:
    """Names of the bundled test files (real observations)."""
    return sorted(
        p.name
        for p in resources.files("sdhdf.data.tests").iterdir()
        if p.name.endswith(".hdf")
    )


def data_path(name: str) -> Path:
    if name.startswith("sdhdf_template"):
        return template_dir() / name
    with resources.as_file(resources.files("sdhdf.data.tests") / name) as path:
        return Path(path)


@pytest.fixture(
    params=bundled_test_files() + sorted(p.name for p in template_dir().glob("*.hdf"))
)
def any_file(request) -> Path:
    """Every bundled test file and SDHDF template."""
    return data_path(request.param)


@pytest.fixture(params=bundled_test_files())
def test_file(request) -> Path:
    """Every bundled test file (real observations)."""
    return data_path(request.param)


@pytest.fixture
def copy_of(tmp_path):
    """Copy a bundled file to a temporary location for modification."""

    def _copy(name: str) -> Path:
        dst = tmp_path / name
        shutil.copy(data_path(name), dst)
        return dst

    return _copy
