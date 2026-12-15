"""Correlations of DAS channels: with an external signal, and autocorrelations.

External signal (a hydrophone, seismometer, tide gauge, ... record):

The two records are put on a common time axis first: over the time they overlap, at
the lower of the two sampling rates. The faster record is low-pass filtered (zero
phase, at 0.4 x the lower rate) and interpolated onto the sample times of the slower
one, so sub-sample offsets between the start times are honoured. Both are then
detrended and, optionally, band-pass filtered.

The correlation of a channel is the normalised cross-correlation

    cc(lag) = sum_t das(t + lag) ext(t) / sqrt(sum das^2 sum ext^2)

within +-``max_lag_s``: 1 for identical shapes, -1 for opposite polarity. A positive
lag means the DAS channel records the signal later than the external sensor.

Times are seconds since 1970-01-01 UTC (POSIX); naive datetimes are taken as UTC.

Autocorrelation of each channel, normalised to 1 at lag 0, for lags 0 to
``max_lag_s``: of the whole record, or the average over segments of ``segment_s``
(more stable for noise). Tables are CSV files with ``#`` metadata lines.
"""
from __future__ import annotations

import datetime
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.signal as sps
from scipy.fft import next_fast_len
from scipy.interpolate import interp1d


def to_seconds(value) -> float:
    """POSIX seconds from a number, an ObsPy UTCDateTime, a datetime, a pandas
    Timestamp or an ISO string (naive values are UTC)."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    stamp = getattr(value, "timestamp", None)
    if stamp is not None and not callable(stamp):          # obspy UTCDateTime
        return float(stamp)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.timestamp()


def index_seconds(index) -> np.ndarray:
    """POSIX seconds of a DatetimeIndex (naive = UTC)."""
    index = pd.DatetimeIndex(index)
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return ((index - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)


def external_series(signal, fs: float | None = None, starttime=None) -> tuple[np.ndarray, np.ndarray, float]:
    """(times in POSIX seconds, samples, sampling rate) of an external signal.

    ``signal`` is an ObsPy Trace, a pandas Series with a DatetimeIndex (regularly
    sampled), or a 1-D array together with ``fs`` (Hz) and ``starttime``.
    """
    if hasattr(signal, "stats") and hasattr(signal, "data"):          # obspy Trace
        data = np.asarray(signal.data, dtype=np.float64)
        fs = float(signal.stats.sampling_rate)
        t0 = to_seconds(signal.stats.starttime)
        return t0 + np.arange(data.size) / fs, data, fs
    if isinstance(signal, pd.Series):
        if not isinstance(signal.index, pd.DatetimeIndex):
            raise ValueError("a Series needs a DatetimeIndex")
        times = index_seconds(signal.index)
        if times.size < 2:
            raise ValueError("the external signal has fewer than 2 samples")
        steps = np.diff(times)
        if not np.allclose(steps, steps[0], rtol=1e-3, atol=0):
            raise ValueError("the external Series is not regularly sampled")
        return times, signal.to_numpy(dtype=np.float64), 1.0 / float(steps[0])
    data = np.asarray(signal, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("the external signal must be 1-D")
    if fs is None or starttime is None:
        raise ValueError("an array needs fs and starttime")
    return to_seconds(starttime) + np.arange(data.size) / float(fs), data, float(fs)


def _lowpass(data, fs, cutoff, axis=0):
    sos = sps.butter(8, cutoff, btype="low", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, data, axis=axis)


def align(t_das, das, fs_das, t_ext, ext, fs_ext):
    """Put DAS (samples x channels) and the external signal on a common time axis.

    Returns (times, das, ext, fs) over the overlap, at the lower sampling rate.
    Raises ValueError when the records overlap by fewer than 4 samples.
    """
    start = max(t_das[0], t_ext[0])
    end = min(t_das[-1], t_ext[-1])
    fs = min(fs_das, fs_ext)
    if end - start < 3 / fs:
        raise ValueError("the DAS data and the external signal do not overlap in time "
                         f"(DAS {_iso(t_das[0])} to {_iso(t_das[-1])}, "
                         f"external {_iso(t_ext[0])} to {_iso(t_ext[-1])})")
    if not np.isfinite(ext).all():
        raise ValueError("the external signal has NaN or inf samples")

    # Base axis: the samples of the slower record inside the overlap (DAS on a tie).
    base = t_das if fs_das <= fs_ext else t_ext
    tol = 1e-6 / fs
    times = base[(base >= start - tol) & (base <= end + tol)]

    def resample(t, x, fs_x):
        if fs_x > fs * 1.001:
            x = _lowpass(x, fs_x, 0.4 * fs)
        return interp1d(t, x, axis=0, assume_sorted=True, bounds_error=False,
                        fill_value="extrapolate")(times)

    das_out = das[(t_das >= start - tol) & (t_das <= end + tol)] if base is t_das else resample(t_das, das, fs_das)
    ext_out = ext[(t_ext >= start - tol) & (t_ext <= end + tol)] if base is t_ext else resample(t_ext, ext, fs_ext)
    return times, np.asarray(das_out, dtype=np.float64), np.asarray(ext_out, dtype=np.float64), fs


def _iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec="milliseconds")


def condition(x, fs, freqmin=None, freqmax=None, axis=0):
    """Linear detrend, Hann taper of 5 % at each end, optional zero-phase band-pass
    (or low/high-pass when only one corner is given)."""
    x = sps.detrend(x, axis=axis, type="linear")
    n = x.shape[axis]
    taper = sps.windows.tukey(n, alpha=0.1)
    shape = [1] * x.ndim
    shape[axis] = n
    x = x * taper.reshape(shape)
    if freqmin or freqmax:
        nyq = fs / 2
        if freqmax and freqmax >= nyq:
            freqmax = None
        if freqmin and freqmax:
            sos = sps.butter(4, [freqmin, freqmax], btype="band", fs=fs, output="sos")
        elif freqmin:
            sos = sps.butter(4, freqmin, btype="high", fs=fs, output="sos")
        elif freqmax:
            sos = sps.butter(4, freqmax, btype="low", fs=fs, output="sos")
        else:
            return x
        x = sps.sosfiltfilt(sos, x, axis=axis)
    return x


def xcorr(das: np.ndarray, ext: np.ndarray, fs: float, max_lag_s: float):
    """Normalised cross-correlation of each DAS column with ``ext``.

    Returns (lags in s, cc with shape (n_lags, n_channels)). Channels without energy
    give NaN.
    """
    das = np.atleast_2d(das.T).T
    n = ext.size
    max_lag = int(min(round(max_lag_s * fs), n - 1))
    lags = np.arange(-max_lag, max_lag + 1)
    nfft = next_fast_len(2 * n - 1)
    fe = np.fft.rfft(ext, nfft)
    fd = np.fft.rfft(das, nfft, axis=0)
    full = np.fft.irfft(fd * np.conj(fe)[:, None], nfft, axis=0)   # sum das(t+k) ext(t)
    cc = full[lags % nfft]
    norm = np.sqrt(np.sum(das ** 2, axis=0) * np.sum(ext ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = np.where(norm > 0, cc / norm, np.nan)
    return lags / fs, cc


@dataclass
class ExternalCorrelation:
    """Result of ``DASProcessor.correlate_external``.

    ``table``: one row per channel (index ``channel``) with ``distance_m``,
    ``correlation`` (the peak within +-max_lag_s, signed), ``lag_s`` (of the peak;
    positive = DAS later) and ``zero_lag`` (the correlation at lag 0).
    ``best_channel``, ``correlation`` and ``lag_s`` describe the channel with the
    highest correlation (by absolute value when ``absolute``). ``times``,
    ``external`` and ``das`` hold the conditioned records of that channel (for
    plotting), ``lags`` and ``xcorr`` its cross-correlation function.
    """
    best_channel: object
    correlation: float
    lag_s: float
    table: pd.DataFrame
    times: np.ndarray = field(repr=False)
    external: np.ndarray = field(repr=False)
    das: np.ndarray = field(repr=False)
    lags: np.ndarray = field(repr=False)
    xcorr: np.ndarray = field(repr=False)
    meta: dict = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------- autocorrelation

def autocorrelation(data: np.ndarray, fs: float, max_lag_s: float,
                    segment_s: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Normalised autocorrelation of each column of ``data`` (samples, channels).

    Args:
        data: Conditioned samples (detrended, filtered as wanted).
        fs: Sampling rate in Hz.
        max_lag_s: Longest lag in seconds (cut to the record or segment length).
        segment_s: Average the autocorrelations of consecutive, non-overlapping segments
            of this length (each normalised to 1 at lag 0); None uses the whole record.

    Returns (lags in s from 0 to max_lag_s, acf (n_lags, n_channels)). Channels
    without energy give NaN.
    """
    data = np.atleast_2d(np.asarray(data, dtype=np.float64).T).T
    n = data.shape[0]
    seg = n if not segment_s else max(2, min(int(round(segment_s * fs)), n))
    n_seg = n // seg
    max_lag = int(min(round(max_lag_s * fs), seg - 1))
    if max_lag < 1:
        raise ValueError(f"max_lag_s = {max_lag_s} s is shorter than one sample")
    nfft = next_fast_len(2 * seg - 1)
    total = np.zeros((max_lag + 1, data.shape[1]))
    counted = np.zeros(data.shape[1])
    for k in range(n_seg):
        x = data[k * seg:(k + 1) * seg]
        x = x - x.mean(axis=0)
        f = np.fft.rfft(x, nfft, axis=0)
        ac = np.fft.irfft(np.abs(f) ** 2, nfft, axis=0)[:max_lag + 1]
        ok = ac[0] > 0
        total[:, ok] += ac[:, ok] / ac[0, ok]
        counted += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        acf = np.where(counted > 0, total / counted, np.nan)
    return np.arange(max_lag + 1) / fs, acf


def write_table(path, table: pd.DataFrame, meta: Mapping[str, object] | None = None,
                kind: str = "table") -> str:
    """Write a table and its metadata (default: ``table.attrs``) as CSV with ``#``
    comment lines. The folder is created if needed. Returns the path."""
    meta = table.attrs if meta is None else meta
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# das-processor {kind}\n")
        for key, value in meta.items():
            f.write(f"# {key}: {str(value).replace(chr(10), ' ')}\n")
        table.to_csv(f, float_format="%.6g")
    return os.fspath(path)


def read_table(path) -> pd.DataFrame:
    """Read a table written by ``write_table`` (autocorrelations, external correlation
    results). The metadata (strings) are in ``.attrs``; numeric column labels (channels)
    are converted back to numbers."""
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].strip().partition(": ")
            if sep:
                meta[key] = value
    table = pd.read_csv(path, comment="#", index_col=0)
    try:
        table.columns = pd.Index([int(c) for c in table.columns])
    except ValueError:
        pass
    table.attrs.update(meta)
    return table


def _axis_formatter(channels, dx):
    def label(pos, _):
        i = int(round(pos))
        if not 0 <= i < len(channels):
            return ""
        return f"{channels[i] * dx / 1000:.2f}" if dx else f"{channels[i]}"
    return label


def _dx(meta, distance):
    if not distance:
        return None
    try:
        return float(meta["dx"]) or None
    except (KeyError, TypeError, ValueError):
        return None


def _save(fig, filename, formats, show):
    import matplotlib.pyplot as plt
    if filename:
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        for fmt in formats:
            fig.savefig(f"{filename}.{fmt}", dpi=300, bbox_inches="tight")
    if show:
        plt.show()


def plot_autocorrelation(acf, filename: str | None = None, title: str | None = None,
                         distance: bool = True, cmap: str = "RdBu_r",
                         formats=("png", "pdf"), show: bool = True):
    """Plot autocorrelations: an image of lag against channel, and above it the mean
    over the channels.

    Args:
        acf: DataFrame from ``DASProcessor.calculate_autocorrelation`` (index ``lag_s``,
            one column per channel) or the path of its file.
        filename: Save as ``<filename>.<format>`` for each of ``formats``.
        title: Default: the event and the band from the metadata.
        distance: Cable distance in km (channel x ``dx``) instead of channel numbers.
        cmap: Colour map, from -1 to 1.
        show: Call ``plt.show()``.

    Channels are drawn one column each, so gaps between channel ranges are not to scale.
    Returns the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if not isinstance(acf, pd.DataFrame):
        acf = read_table(acf)
    meta = acf.attrs
    lags = acf.index.to_numpy(dtype=float)
    channels = np.asarray(acf.columns)
    dx = _dx(meta, distance)

    fig, (ax_mean, ax) = plt.subplots(2, 1, figsize=(9, 8), sharex=False,
                                      gridspec_kw={"height_ratios": [1, 3]})
    half = (lags[1] - lags[0]) / 2 if lags.size > 1 else 0.5
    im = ax.imshow(acf.to_numpy(dtype=float), aspect="auto", origin="upper", cmap=cmap,
                   vmin=-1, vmax=1, interpolation="nearest",
                   extent=(-0.5, channels.size - 0.5, lags[-1] + half, lags[0] - half))
    ax.xaxis.set_major_locator(MaxNLocator(8, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(_axis_formatter(channels, dx)))
    ax.set_xlabel("Cable distance (km)" if dx else "Channel")
    ax.set_ylabel("Lag (s)")
    fig.colorbar(im, ax=ax, label="Autocorrelation", pad=0.02)

    mean = np.nanmean(acf.to_numpy(dtype=float), axis=1) if channels.size else np.array([])
    ax_mean.plot(lags, mean, color="k", lw=1)
    ax_mean.axhline(0, color="0.6", lw=0.6)
    ax_mean.set_xlim(lags[0], lags[-1])
    ax_mean.set_xlabel("Lag (s)")
    ax_mean.set_ylabel(f"Mean of {channels.size}\nchannels")
    ax_mean.grid(alpha=0.3)
    if title is None:
        parts = [str(meta.get("event", "")).strip(), str(meta.get("band", "")).strip()]
        title = "  ".join(p for p in parts if p)
    if title:
        ax_mean.set_title(title)
    fig.tight_layout()
    _save(fig, filename, formats, show)
    return fig


def plot_external_correlation(result: ExternalCorrelation, filename: str | None = None,
                              title: str | None = None, distance: bool = True,
                              formats=("png", "pdf"), show: bool = True):
    """Three panels: peak correlation against channel, the cross-correlation of the best
    channel against lag, and the two records (normalised) over time.

    Args:
        result: From ``DASProcessor.correlate_external``.
        filename: Save as ``<filename>.<format>`` for each of ``formats``.
        title: Default: the event, the best channel and its correlation and lag.
        distance: Cable distance in m instead of channel numbers on the first panel.
        show: Call ``plt.show()``.

    Returns the figure.
    """
    import matplotlib.pyplot as plt

    table, meta = result.table, result.meta
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 10))
    use_distance = distance and table["distance_m"].notna().all()
    x = table["distance_m"].to_numpy() if use_distance else np.asarray(table.index)
    ax1.plot(x, table["correlation"], "o-", color="C0", ms=3, lw=1, label="peak within max lag")
    ax1.plot(x, table["zero_lag"], "-", color="0.6", lw=1, label="at lag 0")
    best = table.loc[result.best_channel]
    bx = best["distance_m"] if use_distance else result.best_channel
    ax1.plot([bx], [best["correlation"]], "*", color="C3", ms=14, label=f"best: {result.best_channel}")
    ax1.axhline(0, color="0.8", lw=0.6)
    ax1.set_xlabel("Cable distance (m)" if use_distance else "Channel")
    ax1.set_ylabel("Correlation")
    ax1.legend(fontsize="small")
    ax1.grid(alpha=0.3)

    ax2.plot(result.lags, result.xcorr, color="C0", lw=1)
    ax2.axvline(result.lag_s, color="C3", lw=1, ls="--", label=f"lag {result.lag_s:+.3f} s")
    ax2.axhline(0, color="0.8", lw=0.6)
    ax2.set_xlabel("Lag (s), positive: DAS later")
    ax2.set_ylabel(f"Correlation, channel {result.best_channel}")
    ax2.legend(fontsize="small")
    ax2.grid(alpha=0.3)

    def unit(v):
        peak = np.max(np.abs(v)) if v.size else 0
        return v / peak if peak > 0 else v

    t = result.times - result.times[0]
    sign = -1.0 if result.correlation < 0 else 1.0
    ax3.plot(t, unit(result.external), color="k", lw=0.8, label=meta.get("external", "external"))
    ax3.plot(t - result.lag_s, sign * unit(result.das), color="C0", lw=0.8, alpha=0.8,
             label=f"channel {result.best_channel}, shifted by {-result.lag_s:+.3f} s"
             + (", inverted" if sign < 0 else ""))
    start = _iso(result.times[0]) if result.times.size else ""
    ax3.set_xlabel(f"Time (s) from {start}")
    ax3.set_ylabel("Normalised amplitude")
    ax3.legend(fontsize="small", loc="upper right")
    ax3.grid(alpha=0.3)

    if title is None:
        title = (f"{meta.get('event', '')}  best channel {result.best_channel}: "
                 f"r = {result.correlation:.2f} at {result.lag_s:+.3f} s").strip()
        if meta.get("band"):
            title += f"  ({meta['band']})"
    fig.suptitle(title)
    fig.tight_layout()
    _save(fig, filename, formats, show)
    return fig
