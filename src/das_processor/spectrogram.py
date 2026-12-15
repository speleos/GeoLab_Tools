"""Spectrograms of DAS channels: one channel under its waveform (``plot_spectrogram``)
or several channels in one figure (``plot_spectrograms``).

The power spectral density of overlapping, windowed segments (``scipy.signal.spectrogram``
with density scaling), shown in decibels, 10 log10(PSD), relative to 1 (data unit)^2/Hz,
under the waveform of the channel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.signal as sps


def default_segment(n_samples: int, fs: float) -> float:
    """Segment length (s) giving about 200 segments: a power of two of at least 64
    samples, at most the record."""
    target = max(64, n_samples // 200)
    nperseg = 1 << int(np.round(np.log2(target)))
    return min(nperseg, n_samples) / fs


def compute_spectrogram(x: np.ndarray, fs: float, segment_s: float | None = None,
                        overlap: float = 0.5, window: str = "hann"):
    """Spectrogram of one record.

    Args:
        x: Samples, without NaN.
        fs: Sampling rate in Hz.
        segment_s: Segment length in seconds (frequency resolution 1/segment_s); default
            ``default_segment``.
        overlap: Segment overlap, fraction in [0, 1).
        window: Segment window (a ``scipy.signal.get_window`` name).

    Returns (frequencies in Hz, segment centre times in s from the first sample,
    PSD with shape (n_frequencies, n_times)).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 4:
        raise ValueError("x must be a 1-D record of at least 4 samples")
    if not np.isfinite(x).all():
        raise ValueError("the record has NaN or inf samples")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if segment_s is None:
        segment_s = default_segment(x.size, fs)
    nperseg = max(4, min(int(round(segment_s * fs)), x.size))
    noverlap = min(int(round(overlap * nperseg)), nperseg - 1)
    freqs, times, psd = sps.spectrogram(x, fs=fs, window=window, nperseg=nperseg,
                                        noverlap=noverlap, detrend="constant",
                                        scaling="density", mode="psd")
    return freqs, times, psd


def _frequency_limits(freqs, fs, fmin, fmax):
    nyq = fs / 2
    lo = fmin if fmin is not None else (freqs[1] if freqs.size > 1 else 0.0)
    hi = min(fmax, nyq) if fmax is not None else nyq
    if not lo < hi:
        raise ValueError(f"empty frequency range {lo:g}-{hi:g} Hz")
    return lo, hi


def _decibels(psd):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(psd)


def _colour_limits(blocks, clip_percentiles, vmin, vmax):
    """Colour limits from the percentiles of the finite dB values in ``blocks``."""
    values = np.concatenate([b[np.isfinite(b)].ravel() for b in blocks]) if blocks else np.array([])
    auto_lo, auto_hi = np.percentile(values, clip_percentiles) if values.size else (-1.0, 1.0)
    return (auto_lo if vmin is None else vmin), (auto_hi if vmax is None else vmax)


def _time_axis(start):
    """Seconds from the record start -> x-axis values (matplotlib dates when ``start``)."""
    import matplotlib.dates as mdates
    if start is None:
        return lambda s: np.asarray(s)
    t0 = pd.Timestamp(start)
    if t0.tzinfo is not None:
        t0 = t0.tz_convert("UTC").tz_localize(None)
    base = mdates.date2num(t0.to_pydatetime())
    return lambda s: base + np.asarray(s) / 86400.0


def _mesh(ax, freqs, times, db, fs, n_samples, to_axis, lo, hi, log_frequency, cmap, vmin, vmax):
    """Draw one spectrogram on ``ax``; cell edges are the segment centres +- half a step
    and the frequencies +- half a bin."""
    nyq = fs / 2
    dt_seg = times[1] - times[0] if times.size > 1 else (n_samples / fs)
    t_edges = np.r_[times - dt_seg / 2, times[-1] + dt_seg / 2]
    df = freqs[1] - freqs[0] if freqs.size > 1 else nyq
    f_edges = np.r_[freqs - df / 2, freqs[-1] + df / 2]
    f_edges[0] = max(f_edges[0], 0.0)
    if log_frequency:
        f_edges[0] = max(f_edges[0], freqs[1] / 2 if freqs.size > 1 else 1e-3)
    mesh = ax.pcolormesh(to_axis(t_edges), f_edges, db, cmap=cmap, vmin=vmin, vmax=vmax,
                         shading="flat", rasterized=True)
    if log_frequency:
        ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    return mesh


def _time_labels(ax, dates):
    import matplotlib.dates as mdates
    if dates:
        loc = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.set_xlabel("Time (UTC)")
    else:
        ax.set_xlabel("Time (s)")


def _psd_label(unit):
    return f"PSD (dB re 1 ({unit})²/Hz)" if unit else "PSD (dB re 1 unit²/Hz)"


def plot_spectrogram(x, fs: float, start=None, segment_s: float | None = None,
                     overlap: float = 0.5, window: str = "hann", fmin: float | None = None,
                     fmax: float | None = None, log_frequency: bool = False,
                     clip_percentiles=(2, 99.8), vmin=None, vmax=None, cmap: str = "viridis",
                     unit: str = "", title: str | None = None, filename: str | None = None,
                     formats=("png", "pdf"), show: bool = True):
    """Plot a record and its spectrogram.

    Args:
        x: Samples of the record.
        fs: Sampling rate in Hz.
        start: Start time (anything ``pandas.Timestamp`` reads, naive = UTC): the time
            axis is then in UTC; without it, seconds from the start.
        segment_s, overlap, window: As for ``compute_spectrogram``.
        fmin, fmax: Frequency axis limits in Hz (default: the lowest frequency above 0
            and the Nyquist frequency).
        log_frequency: Logarithmic frequency axis.
        clip_percentiles: Colour limits from these percentiles of the dB values in the
            frequency range shown, unless ``vmin``/``vmax`` are given.
        cmap: Colour map.
        unit: Data unit, for the waveform and colour bar labels.
        title: Figure title.
        filename: Save as ``<filename>.<format>`` for each of ``formats``.
        show: Call ``plt.show()``.

    Returns (figure, (frequencies, times in s, PSD)).
    """
    import matplotlib.pyplot as plt

    from .correlation import _save

    x = np.asarray(x, dtype=np.float64)
    freqs, times, psd = compute_spectrogram(x, fs, segment_s=segment_s, overlap=overlap,
                                            window=window)
    lo, hi = _frequency_limits(freqs, fs, fmin, fmax)
    db = _decibels(psd)
    vmin, vmax = _colour_limits([db[(freqs >= lo) & (freqs <= hi)]], clip_percentiles, vmin, vmax)
    to_axis = _time_axis(start)

    fig, (ax_w, ax_s) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 3]})
    ax_w.plot(to_axis(np.arange(x.size) / fs), x, color="k", lw=0.5)
    ax_w.set_ylabel(f"Amplitude\n({unit})" if unit else "Amplitude")
    ax_w.grid(alpha=0.3)

    mesh = _mesh(ax_s, freqs, times, db, fs, x.size, to_axis, lo, hi, log_frequency, cmap,
                 vmin, vmax)
    ax_s.set_ylabel("Frequency (Hz)")
    ax_s.set_xlim(to_axis(0.0), to_axis(x.size / fs))
    _time_labels(ax_s, start is not None)
    fig.colorbar(mesh, ax=[ax_w, ax_s], label=_psd_label(unit), shrink=0.75, pad=0.02)
    nperseg = int(round((segment_s or default_segment(x.size, fs)) * fs))
    ax_s.text(0.995, 0.99, f"segments {min(nperseg, x.size) / fs:g} s, {overlap:g} overlap, {window}",
              transform=ax_s.transAxes, ha="right", va="top", fontsize=8, color="w")
    if title:
        ax_w.set_title(title)
    _save(fig, filename, formats, show)
    return fig, (freqs, times, psd)


def plot_spectrograms(records, fs, labels=None, starts=None, segment_s: float | None = None,
                      overlap: float = 0.5, window: str = "hann", fmin: float | None = None,
                      fmax: float | None = None, log_frequency: bool = False,
                      clip_percentiles=(2, 99.8), vmin=None, vmax=None, common_scale: bool = True,
                      waveforms: bool = False, cmap: str = "viridis", unit: str = "",
                      title: str | None = None, filename: str | None = None,
                      formats=("png", "pdf"), show: bool = True):
    """Spectrograms of several records in one figure, one panel per record, sharing
    the time and frequency axes.

    Args:
        records: Sequence of 1-D records.
        fs: Sampling rate in Hz, one for all or one per record.
        labels: Panel labels (default: "1", "2", ...).
        starts: Start time of each record, or one for all (naive = UTC): the time axis
            is then in UTC; without, seconds from each record's start.
        segment_s, overlap, window: As for ``compute_spectrogram``; the default segment
            length is that of the longest record, used for all.
        fmin, fmax, log_frequency: Frequency axis (default up to the lowest Nyquist).
        clip_percentiles, vmin, vmax: Colour limits, as for ``plot_spectrogram``.
        common_scale: One colour scale (and colour bar) for all panels, so levels can
            be compared between records; False gives each panel its own.
        waveforms: Draw each record's waveform in a small panel above its spectrogram.
        cmap, unit, title, filename, formats, show: As for ``plot_spectrogram``.

    Returns (figure, list of (frequencies, times in s, PSD), one per record).
    """
    import matplotlib.pyplot as plt

    from .correlation import _save

    records = [np.asarray(r, dtype=np.float64) for r in records]
    n = len(records)
    if n == 0:
        raise ValueError("no records to plot")
    rates = np.broadcast_to(np.asarray(fs, dtype=float), (n,))
    if labels is None:
        labels = [str(i + 1) for i in range(n)]
    if len(labels) != n:
        raise ValueError("labels and records differ in number")
    if starts is None or isinstance(starts, (str, pd.Timestamp)) or not np.iterable(starts):
        starts = [starts] * n
    if len(starts) != n:
        raise ValueError("starts and records differ in number")
    if segment_s is None:
        longest = max(range(n), key=lambda i: records[i].size / rates[i])
        segment_s = default_segment(records[longest].size, rates[longest])

    results = [compute_spectrogram(x, f, segment_s=segment_s, overlap=overlap, window=window)
               for x, f in zip(records, rates)]
    lo, hi = _frequency_limits(results[0][0], float(rates.min()), fmin, fmax)
    dbs = [_decibels(psd) for _, _, psd in results]
    shown = [db[(f >= lo) & (f <= hi)] for (f, _, _), db in zip(results, dbs)]
    if common_scale:
        limits = [_colour_limits(shown, clip_percentiles, vmin, vmax)] * n
    else:
        limits = [_colour_limits([b], clip_percentiles, vmin, vmax) for b in shown]

    ratios = ([1, 3] * n) if waveforms else [1] * n
    height = min(2.2 * n + 1.5, 16) if not waveforms else min(2.9 * n + 1.5, 18)
    fig, axes = plt.subplots(len(ratios), 1, figsize=(11, height), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": ratios})
    axes = axes[:, 0]
    spec_axes, meshes = [], []
    x_lo, x_hi = np.inf, -np.inf
    dates = starts[0] is not None
    for i, (x, f, (freqs, times, _), db) in enumerate(zip(records, rates, results, dbs)):
        to_axis = _time_axis(starts[i])
        x_lo, x_hi = min(x_lo, to_axis(0.0)), max(x_hi, to_axis(x.size / f))
        if waveforms:
            ax_w, ax = axes[2 * i], axes[2 * i + 1]
            ax_w.plot(to_axis(np.arange(x.size) / f), x, color="k", lw=0.5)
            ax_w.set_yticks([])
            ax_w.grid(alpha=0.3)
        else:
            ax = axes[i]
        mesh = _mesh(ax, freqs, times, db, f, x.size, to_axis, lo, hi, log_frequency, cmap,
                     *limits[i])
        ax.set_ylabel("Hz")
        ax.text(0.005, 0.97, labels[i], transform=ax.transAxes, ha="left", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=0.8))
        spec_axes.append(ax)
        meshes.append(mesh)
        if not common_scale:
            fig.colorbar(mesh, ax=[ax_w, ax] if waveforms else ax, pad=0.01, fraction=0.03,
                         label="dB")
    axes[-1].set_xlim(x_lo, x_hi)
    _time_labels(axes[-1], dates)
    if common_scale:
        fig.colorbar(meshes[0], ax=list(axes), label=_psd_label(unit), shrink=min(1.0, 0.4 + 0.1 * n),
                     pad=0.02)
    nperseg = int(round(segment_s * rates[0]))
    spec_axes[-1].text(0.995, 0.03, f"segments {nperseg / rates[0]:g} s, {overlap:g} overlap, {window}",
                       transform=spec_axes[-1].transAxes, ha="right", va="bottom", fontsize=8,
                       color="w")
    if title:
        axes[0].set_title(title)
    _save(fig, filename, formats, show)
    return fig, [tuple(r) for r in results]
