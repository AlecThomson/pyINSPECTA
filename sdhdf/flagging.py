"""SDHDF flagging utilities. Existing flags are never cleared."""

from __future__ import annotations

import warnings
from importlib import resources
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import xarray as xr
from astropy.stats import mad_std, sigma_clip
from astropy.units import Quantity

from sdhdf.attributes import parse_unit
from sdhdf.averaging import samples_per_width
from sdhdf.definition import definition
from sdhdf.logger import logger


class AutoFlagError(Exception):
    def __init__(self, msg: str) -> None:
        super().__init__(msg)
        self.msg = msg


def _telescope_key(telescope: str) -> str:
    """Name of the bundled RFI table for a telescope."""
    key = str(telescope).strip().lower()
    return definition().telescope_aliases.get(key, key)


def get_persistent_rfi(telescope: str = "Parkes") -> pd.DataFrame:
    """Read the bundled persistent RFI table for a telescope.

    Args:
        telescope (str, optional): Telescope name. Defaults to "Parkes".

    Returns:
        pd.DataFrame: Persistent RFI table.
    """
    rfi_file = (
        resources.files("sdhdf.data.rfi") / f"{_telescope_key(telescope)}_rfi.csv"
    )
    if not rfi_file.is_file():
        msg = f"No persistent RFI table for telescope '{telescope}'."
        raise NotImplementedError(msg)
    with resources.as_file(rfi_file) as path:
        return pd.read_csv(path, sep=",", comment="#")


def _or_flags(ds: xr.Dataset, new: xr.DataArray) -> xr.Dataset:
    flags = ds["flags"] | new
    flags.attrs = ds["flags"].attrs
    return ds.assign(
        flags=flags.transpose(*[d for d in definition().data_dims if d in flags.dims])
    )


def select_rfi(
    rfi: pd.DataFrame, telescope: str | None = None, receiver: str | None = None
) -> pd.DataFrame:
    """Select the entries of an RFI table relevant to a telescope and receiver."""
    keep = np.ones(len(rfi), dtype=bool)
    if telescope is not None:
        obs = rfi["observatory label"].astype(str).str.strip().str.lower()
        keep &= obs.map(_telescope_key).to_numpy() == _telescope_key(telescope)
    if receiver is not None:
        rcvr = rfi["receiver label"].astype(str).str.strip().str.lower()
        keep &= ((rcvr == "all") | (rcvr == str(receiver).strip().lower())).to_numpy()
    return rfi[keep]


def flag_persistent_rfi(
    ds: xr.Dataset,
    rfi: pd.DataFrame,
    telescope: str | None = None,
    receiver: str | None = None,
) -> xr.Dataset:
    """Flag channels affected by persistent RFI.

    A channel is flagged in an integration if its centre frequency lies within
    an RFI entry's frequency range and the integration's MJD lies within the
    entry's MJD range.

    Args:
        ds (xr.Dataset): Band dataset.
        rfi (pd.DataFrame): RFI table (see :func:`get_persistent_rfi`).
        telescope (str, optional): Only use entries for this observatory.
        receiver (str, optional): Only use entries for this receiver (or "all").

    Returns:
        xr.Dataset: Dataset with updated flags.
    """
    rfi = select_rfi(rfi, telescope=telescope, receiver=receiver)
    freq_mhz = ds["frequency"] * parse_unit(
        ds["frequency"].attrs.get("units"), "MHz"
    ).to(u.MHz)
    mjd = ds["time"]
    have_mjd = bool(np.all(np.asarray(mjd) > 1000))  # real MJDs, not indices
    new = xr.zeros_like(freq_mhz * mjd, dtype=bool)
    for low, high, start, end in zip(
        rfi["freq0 MHz"], rfi["freq1 MHz"], rfi["MJD0"], rfi["MJD1"], strict=True
    ):
        in_band = (freq_mhz >= low) & (freq_mhz <= high)
        if not bool(in_band.any()):
            continue
        in_time = (mjd >= start) & (mjd <= end) if have_mjd else True
        new = new | (in_band & in_time)
    logger.info(f"Persistent RFI: flagged {float(new.mean()):.1%} of samples")
    return _or_flags(ds, new.transpose("time", "frequency"))


def apply_box_filter(
    spectrum: np.ndarray, sigma: float = 3, window: int = 32
) -> np.ndarray:
    """Flag outliers in a 1-D spectrum by sigma-clipping in windows.

    The spectrum is split into contiguous windows of at least ``window``
    channels (all channels are covered), and each window is iteratively
    sigma-clipped about its median using the MAD-estimated standard
    deviation. NaNs are flagged.

    Args:
        spectrum (np.ndarray): 1-D spectrum.
        sigma (float, optional): Clipping threshold. Defaults to 3.
        window (int, optional): Channels per window. Defaults to 32.

    Returns:
        np.ndarray: Boolean mask, True where flagged.
    """
    spectrum = np.asarray(spectrum)
    mask = np.zeros(spectrum.shape, dtype=bool)
    n_windows = max(1, spectrum.size // max(1, int(window)))
    for idx in np.array_split(np.arange(spectrum.size), n_windows):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clipped = sigma_clip(
                spectrum[idx], sigma=sigma, maxiters=None, stdfunc=mad_std, masked=True
            )
        mask[idx] = np.ma.getmaskarray(clipped)
    return mask


def sigma_clip_window(ds: xr.Dataset, width: int | Quantity) -> int | None:
    """Channels in each sigma-clip window, or None when too few to find outliers.

    Args:
        ds (xr.Dataset): Band dataset.
        width (int | Quantity): Window width, as a number of channels or a
            frequency width.

    Returns:
        int | None: Channels per window, or None below 10.
    """
    window = samples_per_width(ds, "frequency", width)
    return window if window >= 10 else None


def direct_polarisations(ds: xr.Dataset) -> list[str]:
    """The direct products (AA, BB, ...) where identifiable, else all polarisations."""
    labels = [str(p) for p in ds["polarisation"].to_numpy()]
    direct = [
        p for p in labels if p in ("AA", "BB", "AA+BB", "XX", "YY", "RR", "LL", "I")
    ]
    return direct or labels


def flag_sigma_clip(
    ds: xr.Dataset,
    sigma: float = 3,
    width: int | Quantity = 8 * u.MHz,
    polarisations: list[str] | None = None,
) -> xr.Dataset:
    """Flag outliers in each spectrum by windowed sigma-clipping.

    Each integration and polarisation is clipped separately (already-flagged
    samples are excluded); a channel is flagged in an integration if it is an
    outlier in any of the chosen polarisations. The bandpass is not removed,
    so windows must be narrow enough for it to be nearly flat, and hold
    enough channels for the statistics: with fewer than 10 channels per
    window the band is left unchanged, with a warning.

    Args:
        ds (xr.Dataset): Band dataset.
        sigma (float, optional): Clipping threshold. Defaults to 3.
        width (int | Quantity, optional): Window width, as a number of
            channels or a frequency width. Defaults to 8 MHz.
        polarisations (list[str], optional): Polarisation products to examine.
            Defaults to the direct products (AA, BB, ...) where identifiable,
            else all.

    Returns:
        xr.Dataset: Dataset with updated flags.
    """
    window = sigma_clip_window(ds, width)
    if window is None:
        logger.warning(
            f"Sigma-clip windows of {width} hold "
            f"{samples_per_width(ds, 'frequency', width)} channels, too few to "
            "find outliers, so no channels are flagged. Clip before averaging, "
            "or pass a wider width."
        )
        return ds
    data = ds["data"].sel(polarisation=polarisations or direct_polarisations(ds))
    data = data.where(~ds["flags"])
    data = data.chunk({"frequency": -1}) if data.chunks else data
    mask = xr.apply_ufunc(
        apply_box_filter,
        data,
        input_core_dims=[["frequency"]],
        output_core_dims=[["frequency"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[bool],
        kwargs={"sigma": sigma, "window": window},
    )
    mask = mask.any(dim=[d for d in mask.dims if d not in ("time", "frequency")])
    return _or_flags(ds, mask.transpose("time", "frequency"))


def remove_sky_power(power: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """Remove the sky and the bandpass from a total-power image, leaving RFI.

    Each integration is divided by its median over frequency. Then each channel
    is fitted with a constant plus the fraction of power from the sky in the
    lower and in the upper half of the band, and the fit is subtracted. This
    removes whatever scales with the power entering the feed, such as a source
    crossing the beam or a standing wave, which a flagger would otherwise take
    for RFI. The two halves follow the beam narrowing with frequency as a
    bright source crosses it.

    Args:
        power (np.ndarray): Power divided by its median spectrum over time,
            shaped (time, frequency).
        flags (np.ndarray): True where flagged. Flagged samples are left out of
            the sky power and fits.

    Returns:
        np.ndarray: The residual about 1, shaped (time, frequency).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        masked = np.where(flags, np.nan, power)
        sky = np.nanmedian(masked, axis=1, keepdims=True)
        # An integration flagged in every channel still needs a scale
        sky = np.where(
            np.isfinite(sky), sky, np.nanmedian(power, axis=1, keepdims=True)
        )
        ratio = power / sky
        columns = [np.ones(power.shape[0])]
        for half in np.array_split(masked, 2, axis=1):
            # RFI only adds power, so a low percentile over channels follows the sky
            level = np.nanpercentile(half, 25, axis=1)
            level = np.where(np.isfinite(level), level, sky[:, 0])
            columns.append(1 - 1 / level)
        design = np.stack(columns, axis=1)
        flat = np.zeros(design.shape[1])
        flat[0] = 1
        fit = np.where(flags, np.nan, ratio)
        for _ in range(3):
            valid = np.isfinite(fit)
            normal = np.einsum("tf,ti,tj->fij", valid.astype(float), design, design)
            rhs = np.einsum("tf,ti->fi", np.where(valid, fit, 0.0), design)
            # Directions the sky barely changes along are left out of the fit
            inverse = np.linalg.pinv(normal, rcond=1e-8, hermitian=True)
            coefficients = np.einsum("fij,fj->fi", inverse, rhs)
            coefficients[valid.sum(axis=0) <= 10] = flat
            model = design @ coefficients.T
            sigma = mad_std(fit - model, axis=0, ignore_nan=True)
            fit = np.where(np.abs(fit - model) > 5 * sigma, np.nan, fit)
    return np.asarray(ratio - model + 1)


def flag_aoflagger(ds: xr.Dataset, strategy: str | Path | None = None) -> xr.Dataset:
    """Flag RFI with AOFlagger after removing the sky and the bandpass.

    The direct polarisations are each divided by their median spectrum over
    time and averaged. The sky is removed with :func:`remove_sky_power` and
    AOFlagger flags what is left. This runs twice, so the second sky fit
    leaves out the RFI found in the first. RFI that is steady through the scan
    looks like the bandpass and is left to :func:`flag_persistent_rfi`. While a
    bright source crosses the beam, channels next to strong RFI may also be
    flagged. Flag at native resolution, before averaging: the bundled strategy
    needs many channels to model the background.

    Needs AOFlagger (``pip install sdhdf[aoflagger]``, Linux x86_64 only).

    Args:
        ds (xr.Dataset): Band dataset.
        strategy (str | Path, optional): AOFlagger Lua strategy file. Defaults
            to the bundled strategy, tested on Parkes UWL PEGASUS scans.

    Returns:
        xr.Dataset: Dataset with updated flags.
    """
    try:
        import aoflagger  # noqa: PLC0415 optional
    except ImportError as missing:
        msg = "Install AOFlagger to flag with it: pip install sdhdf[aoflagger]"
        raise ImportError(msg) from missing
    flags = ds["flags"]
    existing = flags.any([d for d in flags.dims if d not in ("time", "frequency")])
    existing = (
        existing | xr.zeros_like(ds["time"] * ds["frequency"], dtype=bool)
    ).transpose("time", "frequency")
    start = existing.to_numpy()
    data = ds["data"].sel(polarisation=direct_polarisations(ds)).where(~flags)
    images = data.transpose(..., "time", "frequency").to_numpy().astype(float)
    images = images.reshape(-1, *start.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN channels
        power = np.nanmean(images / np.nanmedian(images, axis=1, keepdims=True), 0)

    flagger = aoflagger.AOFlagger()
    n_time, n_chan = start.shape
    if strategy is None:
        with resources.as_file(
            resources.files("sdhdf.data.rfi") / "murriyang_uwl_strategy.lua"
        ) as path:
            loaded = flagger.load_strategy_file(str(path))
    else:
        loaded = flagger.load_strategy_file(str(strategy))
    image_set = flagger.make_image_set(n_time, n_chan, 1)
    mask = flagger.make_flag_mask(n_time, n_chan, False)
    mask.set_buffer(start.T.copy())
    found = start
    for _ in range(2):
        residual = np.nan_to_num(remove_sky_power(power, found), nan=1.0)
        image_set.set_image_buffer(0, residual.T.copy())
        result = np.asarray(loaded.run(image_set, mask).get_buffer(), dtype=bool)
        found = result.T | start
    new = existing.copy(data=found & ~start)
    logger.info(f"AOFlagger: flagged {float(new.mean()):.1%} of samples")
    return _or_flags(ds, new)


def _nearest_sample(
    coord: xr.DataArray, values: xr.DataArray, default: str
) -> np.ndarray:
    """Index of the sample of coord each value falls in, or -1 outside all samples."""
    centres = coord.to_numpy()
    unit = parse_unit(values.attrs.get("units"), default)
    values_in_coord_units = (values.to_numpy() * unit).to_value(
        parse_unit(coord.attrs.get("units"), default)
    )
    half_step = np.median(np.abs(np.diff(centres))) / 2 if centres.size > 1 else np.inf
    return np.asarray(
        pd.Index(centres).get_indexer(
            values_in_coord_units, method="nearest", tolerance=half_step
        )
    )


def transfer_flags(flags: xr.DataArray, ds: xr.Dataset) -> xr.Dataset:
    """Flag every sample of a dataset that overlaps a flagged sample of other data.

    Carries flags found at high resolution to coarser data, such as the noise
    diode data of the same band. A flagged sample falls in the sample of ``ds``
    nearest to it in time and frequency, if within half a step of it.

    Args:
        flags (xr.DataArray): Flags with time and frequency dimensions.
        ds (xr.Dataset): Dataset to flag.

    Returns:
        xr.Dataset: Dataset with updated flags.
    """
    flags = flags.any([d for d in flags.dims if d not in ("time", "frequency")])
    flags = flags.transpose("time", "frequency")
    rows = _nearest_sample(ds["time"], flags["time"], "d")
    columns = _nearest_sample(ds["frequency"], flags["frequency"], "MHz")
    time_index, frequency_index = np.nonzero(flags.to_numpy())
    inside = (rows[time_index] >= 0) & (columns[frequency_index] >= 0)
    new = xr.zeros_like(ds["time"] * ds["frequency"], dtype=bool)
    hit = new.transpose("time", "frequency").to_numpy().copy()
    hit[rows[time_index[inside]], columns[frequency_index[inside]]] = True
    return _or_flags(ds, new.copy(data=hit))


def flag_noisy_diode_channels(
    calibrator: xr.Dataset, threshold: float = 5
) -> xr.Dataset:
    """Flag noise diode channels whose signal varies far more than the rest of the band.

    Steady RFI changes too slowly for AOFlagger to find, but it changes the
    diode signal (on - off) from one diode integration to the next. In clean
    channels the scatter of on - off over time, as a fraction of the off power,
    is the radiometer noise, about the same across the band. Channels with more
    than half their samples flagged are flagged too, as their scatter is poorly
    measured.

    Args:
        calibrator (xr.Dataset): Calibrator dataset with ``on`` and ``off``.
        threshold (float, optional): Flag channels whose scatter in AA or BB is
            more than this many times the band's median. Defaults to 5.

    Returns:
        xr.Dataset: Copy with those channels flagged at all times.
    """
    on = calibrator["on"].isel(bin=0).sel(polarisation=["AA", "BB"])
    off = calibrator["off"].isel(bin=0).sel(polarisation=["AA", "BB"])
    good = ~calibrator["flags"]
    scatter = (on - off).where(good).std("time") / off.where(good).median("time")
    noisy = (scatter > threshold * scatter.median("frequency")).any("polarisation")
    noisy = noisy | (good.mean("time") < 0.5)
    return _or_flags(calibrator, noisy.broadcast_like(calibrator["flags"]))
