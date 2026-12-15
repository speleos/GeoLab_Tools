"""Spectrogram of a single DAS channel.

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
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    from .correlation import _save

    x = np.asarray(x, dtype=np.float64)
    freqs, times, psd = compute_spectrogram(x, fs, segment_s=segment_s, overlap=overlap,
                                            window=window)
    nyq = fs / 2
    lo = fmin if fmin is not None else (freqs[1] if freqs.size > 1 else 0.0)
    hi = min(fmax, nyq) if fmax is not None else nyq
    if not lo < hi:
        raise ValueError(f"empty frequency range {lo:g}-{hi:g} Hz")
    with np.errstate(divide="ignore"):
        db = 10 * np.log10(psd)
    shown = db[(freqs >= lo) & (freqs <= hi)]
    finite = shown[np.isfinite(shown)]
    if finite.size:
        auto_lo, auto_hi = np.percentile(finite, clip_percentiles)
    else:
        auto_lo, auto_hi = -1.0, 1.0
    vmin = auto_lo if vmin is None else vmin
    vmax = auto_hi if vmax is None else vmax

    t_wave = np.arange(x.size) / fs
    if start is not None:
        t0 = pd.Timestamp(start)
        if t0.tzinfo is not None:
            t0 = t0.tz_convert("UTC").tz_localize(None)
        base = mdates.date2num(t0.to_pydatetime())
        to_axis = lambda s: base + np.asarray(s) / 86400.0  # noqa: E731
    else:
        to_axis = lambda s: np.asarray(s)  # noqa: E731

    fig, (ax_w, ax_s) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 3]})
    ax_w.plot(to_axis(t_wave), x, color="k", lw=0.5)
    ax_w.set_ylabel(f"Amplitude\n({unit})" if unit else "Amplitude")
    ax_w.grid(alpha=0.3)

    # cell edges: segment centres +- half a step, frequencies +- half a bin
    dt_seg = times[1] - times[0] if times.size > 1 else (x.size / fs)
    t_edges = np.r_[times - dt_seg / 2, times[-1] + dt_seg / 2]
    df = freqs[1] - freqs[0] if freqs.size > 1 else nyq
    f_edges = np.r_[freqs - df / 2, freqs[-1] + df / 2]
    f_edges[0] = max(f_edges[0], 0.0)
    if log_frequency:
        f_edges[0] = max(f_edges[0], freqs[1] / 2 if freqs.size > 1 else 1e-3)
    mesh = ax_s.pcolormesh(to_axis(t_edges), f_edges, db, cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="flat", rasterized=True)
    if log_frequency:
        ax_s.set_yscale("log")
    ax_s.set_ylim(lo, hi)
    ax_s.set_ylabel("Frequency (Hz)")
    ax_s.set_xlim(to_axis(0.0), to_axis(x.size / fs))
    if start is not None:
        loc = mdates.AutoDateLocator()
        ax_s.xaxis.set_major_locator(loc)
        ax_s.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax_s.set_xlabel("Time (UTC)")
    else:
        ax_s.set_xlabel("Time (s)")
    label = f"PSD (dB re 1 ({unit})²/Hz)" if unit else "PSD (dB re 1 unit²/Hz)"
    fig.colorbar(mesh, ax=[ax_w, ax_s], label=label, shrink=0.75, pad=0.02)
    nperseg = int(round((segment_s or default_segment(x.size, fs)) * fs))
    ax_s.text(0.995, 0.99, f"segments {min(nperseg, x.size) / fs:g} s, {overlap:g} overlap, {window}",
              transform=ax_s.transAxes, ha="right", va="top", fontsize=8, color="w")
    if title:
        ax_w.set_title(title)
    _save(fig, filename, formats, show)
    return fig, (freqs, times, psd)
