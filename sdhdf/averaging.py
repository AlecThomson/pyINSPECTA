"""Weighted averaging of SDHDF bands in time and frequency.

Flags are treated as in CASA's ``mstransform``: flagged samples are left out
of the weighted mean ``sum(w (1 - f) x) / sum(w (1 - f))`` unless every sample
in a block is flagged. The output is then the weighted mean of all of them,
with weight ``sum(w)``, and is flagged. Samples left over when the axis length
is not a multiple of the block size are dropped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
import xarray as xr
from astropy.units import Quantity

from sdhdf.attributes import parse_unit
from sdhdf.logger import logger

if TYPE_CHECKING:
    from xarray.computation.rolling import DataArrayCoarsen


def samples_per_width(ds: xr.Dataset, dim: str, width: int | Quantity) -> int:
    """Number of samples along ``dim`` spanning ``width``.

    The sample spacing is taken in the units recorded in the file: the
    frequency axis for ``frequency``, and ``INTEGRATION_TIME`` (or the MJD
    spacing) for ``time``.

    Args:
        ds (xr.Dataset): Dataset with the ``dim`` axis.
        dim (str): ``"frequency"`` or ``"time"``.
        width (int | Quantity): A number of samples, or a width with units.

    Returns:
        int: The number of samples, at least 1.

    Raises:
        TypeError: If ``width`` is a plain float, which would be ambiguous
            between a count and a width.
    """
    if isinstance(width, int | np.integer):
        return int(width)
    if not isinstance(width, Quantity):
        msg = (
            f"'{dim}' width must be a number of samples (int) or a width with "
            f"units (e.g. astropy Quantity), got {width!r}"
        )
        raise TypeError(msg)
    if dim == "time" and "INTEGRATION_TIME" in ds.coords:
        integration_time = ds["INTEGRATION_TIME"]
        step = float(np.median(integration_time)) * parse_unit(
            integration_time.attrs.get("units"), "s"
        )
    else:
        values = np.asarray(ds[dim], dtype=float)
        if values.size < 2:
            return 1
        step = float(np.median(np.abs(np.diff(values)))) * parse_unit(
            ds[dim].attrs.get("units"), "MHz" if dim == "frequency" else "d"
        )
    n_samples = max(1, round(float((width / step).decompose())))
    logger.info(f"A width of {width} is {n_samples} samples along '{dim}'")
    return n_samples


def mean_angle(angles: Quantity, axis: int | None = None) -> Quantity:
    """Circular mean of angles.

    The result keeps the convention of the input: in [0, 360) degrees (or a
    full turn in other units) when every angle is non-negative, otherwise in
    (-180, 180].

    Args:
        angles (Quantity): Angles.
        axis (int, optional): Axis to average over. Defaults to all of them.

    Returns:
        Quantity: The mean angle, in the unit of ``angles``.
    """
    radians = np.asarray(angles.to_value(u.rad), dtype=float)
    mean = (np.angle(np.mean(np.exp(1j * radians), axis=axis)) * u.rad).to_value(
        angles.unit
    )
    if np.all(radians[np.isfinite(radians)] >= 0):
        # Wrapped in the input unit, as converting after can round up to a full
        # turn. A cycle converts to exactly 24 h; 2 pi rad gives 24.000000000000004.
        full_turn = u.cycle.to(angles.unit)
        mean = np.mod(mean, full_turn)
        # mod of a tiny negative number rounds to exactly a full turn
        mean = np.where(mean >= full_turn, 0.0, mean)
    return mean * angles.unit


def average_coordinate(coord: xr.DataArray, dim: str, n: int) -> xr.DataArray:
    """Average one coordinate along ``dim``."""
    coord = xr.DataArray(coord.variable, name=coord.name)  # without other coords
    if coord.name == "INTEGRATION_TIME" and dim == "time":  # summed, not averaged
        return coord.coarsen({dim: n}, boundary="trim").sum()
    # Observation parameters that wrap at a full turn, in degrees when the
    # file records no unit
    wrapping_angles = (
        "AZIMUTH_ANGLE",
        "PARALLACTIC_ANGLE",
        "HOUR_ANGLE",
        "GALACTIC_LONGITUDE",
        "RA_DEG",
        "WIND_DIRECTION",
    )
    if coord.name in wrapping_angles:
        unit = parse_unit(coord.attrs.get("units"), "deg")
        if unit == u.h:  # an hour angle in hours
            unit = u.hourangle
        if unit.physical_type == "angle":
            blocks = coord.coarsen({dim: n}, boundary="trim").construct(
                {dim: (dim, "sample")}
            )
            mean = mean_angle(
                blocks.to_numpy() * unit, axis=blocks.get_axis_num("sample")
            ).to_value(unit)
            return xr.DataArray(
                mean.astype(coord.dtype), dims=coord.dims, name=coord.name
            )
    if np.issubdtype(coord.dtype, np.number) and not np.issubdtype(
        coord.dtype, np.integer
    ):
        return coord.coarsen({dim: n}, boundary="trim").mean()
    # Integers, strings and objects: take the middle sample of each block
    n_out = coord.sizes[dim] // n
    idx = np.arange(n_out) * n + n // 2
    return coord.isel({dim: idx})


def average_coordinates(
    ds: xr.Dataset, out: xr.Dataset, dim: str, n: int
) -> xr.Dataset:
    """Assign the block-averaged coordinates along ``dim`` of ``ds`` to ``out``."""
    coords = {}
    for name, coord in ds.coords.items():
        if dim not in coord.dims:
            continue
        new = average_coordinate(coord, dim, n)
        coords[name] = (coord.dims, new.data, coord.attrs)
    out = out.assign_coords(coords)
    if dim == "time" and {"MJD", "FRACTIONAL_MJD"} <= set(out.coords):
        mjd = np.asarray(out["time"], dtype=float)
        attrs = out["FRACTIONAL_MJD"].attrs
        fraction = ((mjd - np.floor(mjd)) * u.d).to_value(
            parse_unit(attrs.get("units"), default="d")
        )
        out = out.assign_coords(
            MJD=("time", np.floor(mjd).astype(np.int64), out["MJD"].attrs),
            FRACTIONAL_MJD=("time", fraction, attrs),
        )
    return out


def average_dimension(ds: xr.Dataset, dim: str, n: int, method: str) -> xr.Dataset:
    """Weighted average of ``n`` consecutive samples along ``dim``.

    See the module docstring for the treatment of flags and weights.
    """
    if n <= 1:
        return ds
    if ds.sizes[dim] < n:
        msg = f"Cannot average {n} samples along '{dim}' of length {ds.sizes[dim]}"
        raise ValueError(msg)

    flags = ds["flags"]
    weights = (ds["weights"] * xr.ones_like(flags, dtype=np.float64)).astype(np.float64)
    if dim not in weights.dims:
        weights = weights.expand_dims({dim: ds.sizes[dim]}, axis=0)
        flags = flags.expand_dims({dim: ds.sizes[dim]}, axis=0)
    flags = flags.broadcast_like(weights)
    unflagged_weights = weights.where(~flags, 0)

    def blocks(arr: xr.DataArray) -> DataArrayCoarsen:
        arr = arr.drop_vars([c for c in arr.coords if c not in arr.dims])
        return arr.coarsen({dim: n}, boundary="trim")

    all_flagged = blocks(flags).all()
    w_good = blocks(unflagged_weights).sum()
    w_all = blocks(weights).sum()
    new_vars = {}
    for var in ("data", "on", "off", "binned"):  # flags and weights handled below
        if var not in ds:
            continue
        x = ds[var]
        if method == "median":
            good = blocks(x.where(~flags)).median()
            every = blocks(x).median()
        else:
            good = blocks(
                (x * unflagged_weights).astype(np.float64)
            ).sum() / w_good.where(w_good > 0)
            every = blocks((x * weights).astype(np.float64)).sum() / w_all.where(
                w_all > 0
            )
        value = every.where(all_flagged, good)
        # Zero weights: fall back to the unweighted mean of the same samples
        value = value.fillna(
            blocks(x).mean().where(all_flagged, blocks(x.where(~flags)).mean())
        )
        new_vars[var] = value.astype(x.dtype).transpose(*x.dims).assign_attrs(x.attrs)

    out = xr.Dataset(
        {
            **new_vars,
            "flags": all_flagged.assign_attrs(ds["flags"].attrs),
            "weights": w_all.where(all_flagged, w_good)
            .astype(np.float32)
            .assign_attrs(ds["weights"].attrs),
        },
        attrs=ds.attrs,
    )
    out = out.drop_vars([c for c in out.coords if c not in out.dims], errors="ignore")
    keep = {c: ds.coords[c] for c in ds.coords if dim not in ds.coords[c].dims}
    out = out.assign_coords(keep)
    return average_coordinates(ds, out, dim, n)


def warn_rotation_within_blocks(
    ds: xr.Dataset, n: int, limit: Quantity = 5 * u.deg
) -> None:
    """Warn when the parallactic angle strays more than ``limit`` within a block.

    Cross products in the feed frame rotate with the parallactic angle, so
    averaging them over a large change depolarises the sky signal.

    Args:
        ds (xr.Dataset): Band dataset with a ``PARALLACTIC_ANGLE`` coordinate.
        n (int): Integrations per block.
        limit (Quantity, optional): Largest allowed distance from the block's
            mean angle. Defaults to 5 deg.
    """
    if n <= 1 or "PARALLACTIC_ANGLE" not in ds.coords:
        return
    if "polarisation" not in ds.coords or "CR" not in ds["polarisation"].to_numpy():
        return
    angle = ds["PARALLACTIC_ANGLE"].to_numpy().astype(float) * parse_unit(
        ds["PARALLACTIC_ANGLE"].attrs.get("units"), "deg"
    )
    n_blocks = angle.size // n
    if n_blocks == 0:
        return
    blocks = angle[: n_blocks * n].reshape(n_blocks, n)
    mean = mean_angle(blocks, axis=1)
    deviation = np.abs(
        (blocks - mean[:, None] + 180 * u.deg) % (360 * u.deg) - 180 * u.deg
    )
    spread = float(np.nanmax(deviation).to_value(u.deg))
    if spread > limit.to_value(u.deg):
        logger.warning(
            f"The parallactic angle strays up to {spread:.1f} deg from its mean "
            "within an averaging block, which depolarises AA, BB, CR and CI. "
            "Convert to Stokes (to_stokes) before averaging in time."
        )


def average(
    ds: xr.Dataset,
    time: int | Quantity | None = None,
    frequency: int | Quantity | None = None,
    method: str = "mean",
) -> xr.Dataset:
    """Average a band dataset in time and/or frequency.

    Args:
        ds (xr.Dataset): Band dataset (astronomy or calibrator).
        time (int | Quantity, optional): Number of integrations to average, or
            the integration time to average to (e.g. ``10 * u.s``).
        frequency (int | Quantity, optional): Number of channels to average,
            or the channel width to average to (e.g. ``0.5 * u.MHz``).
        method (str, optional): ``"mean"`` (weighted) or ``"median"`` (of
            unflagged samples). Defaults to ``"mean"``.

    Returns:
        xr.Dataset: The averaged dataset.

    Raises:
        TypeError: If ``time`` or ``frequency`` is a plain float, which would
            be ambiguous between a count and a width.
    """
    if method not in ("mean", "median"):
        msg = f"Unknown averaging method '{method}'"
        raise ValueError(msg)
    for dim, value in (("frequency", frequency), ("time", time)):
        if value is None:
            continue
        n = samples_per_width(ds, dim, value)
        if dim == "frequency" and "frequency_per_time" in ds.coords:
            ds = ds.drop_vars("frequency_per_time")
            logger.warning(
                "Dropping time-dependent frequencies when averaging channels."
            )
        if dim == "time":
            warn_rotation_within_blocks(ds, n)
        ds = average_dimension(ds, dim, n, method)
    return ds
