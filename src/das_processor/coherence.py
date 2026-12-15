"""Coherence matrix between DAS channels: calculation, files and plots.

For every pair of channels (i, j) the magnitude-squared coherence

    C_ij(f) = |S_ij(f)|^2 / (S_ii(f) S_jj(f))

is estimated with Welch's method (the cross- and auto-spectra S averaged over
overlapping, windowed, demeaned segments), then averaged over the frequencies of a
band. C is between 0 (unrelated) and 1 (one channel is a linear filter of the other);
the diagonal is 1. For one pair it equals ``scipy.signal.coherence`` averaged over the
band.

``compute_coherence_spectrum`` keeps the frequency dependence for one pair of channels:
C(f), the phase of the cross-spectrum and a significance level for C.

Matrix files are CSV: ``#`` comment lines with the metadata, then the matrix with the
channel numbers as the row and column labels.
"""
from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
import pandas as pd
import scipy.signal as sps


def compute_coherence_matrix(data: np.ndarray, fs: float, freqmin: float | None = None,
                             freqmax: float | None = None, segment_s: float = 10.0,
                             overlap: float = 0.5, window: str = "hann"
                             ) -> tuple[np.ndarray, np.ndarray, int]:
    """Band-averaged magnitude-squared coherence between all channels.

    Args:
        data: Samples, shape (n_samples, n_channels), without NaN.
        fs: Sampling rate in Hz.
        freqmin, freqmax: Band in Hz (default: from the first frequency above 0 to the
            Nyquist frequency). Both ends included.
        segment_s: Welch segment length in seconds (frequency resolution 1/segment_s).
        overlap: Segment overlap, fraction in [0, 1).
        window: Segment window (a ``scipy.signal.get_window`` name).

    Returns (matrix (n_channels, n_channels), frequencies averaged, number of segments).

    Raises ValueError when fewer than 2 segments fit (coherence from one segment is 1
    everywhere), when no frequency falls in the band, or for bad arguments.
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("data must be 2-D (samples, channels) with at least one channel")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    n_samples, n_channels = data.shape
    nperseg = max(2, min(int(round(segment_s * fs)), n_samples))
    step = max(1, nperseg - int(round(overlap * nperseg)))
    n_segments = 1 + (n_samples - nperseg) // step
    if n_segments < 2:
        raise ValueError(f"only {n_segments} segment of {nperseg / fs:g} s fits the "
                         f"{n_samples / fs:g} s of data: use a shorter segment_s or longer data")

    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)
    fmin = freqs[1] if freqmin is None else freqmin
    fmax = fs / 2 if freqmax is None else freqmax
    band = (freqs >= fmin) & (freqs <= fmax) & (freqs > 0)
    if not band.any():
        raise ValueError(f"no frequency of the {fs / nperseg:g} Hz grid in {fmin:g}-{fmax:g} Hz")

    taper = sps.get_window(window, nperseg)[:, None]
    spectra = np.empty((band.sum(), n_segments, n_channels), dtype=np.complex128)
    for k in range(n_segments):
        seg = data[k * step:k * step + nperseg]
        seg = (seg - seg.mean(axis=0)) * taper
        spectra[:, k, :] = np.fft.rfft(seg, axis=0)[band]

    coherence = np.zeros((n_channels, n_channels))
    for xf in spectra:                                  # one frequency: (segments, channels)
        cross = xf.conj().T @ xf                        # sums over segments; scale cancels
        power = np.real(np.diag(cross))
        denom = np.outer(power, power)
        with np.errstate(invalid="ignore", divide="ignore"):
            coherence += np.where(denom > 0, np.abs(cross) ** 2 / denom, 0.0)
    coherence /= len(spectra)
    np.fill_diagonal(coherence, 1.0)
    return np.clip(coherence, 0.0, 1.0), freqs[band], n_segments


def write_coherence(path, matrix: pd.DataFrame, meta: Mapping[str, object] | None = None) -> str:
    """Write a coherence matrix and its metadata (default: ``matrix.attrs``) to CSV.
    The folder is created if needed. Returns the path."""
    meta = matrix.attrs if meta is None else meta
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# das-processor coherence matrix\n")
        for key, value in meta.items():
            f.write(f"# {key}: {str(value).replace(chr(10), ' ')}\n")
        matrix.to_csv(f, float_format="%.6g", index_label="channel")
    return os.fspath(path)


def read_coherence(path) -> pd.DataFrame:
    """Read a coherence matrix file; the metadata (strings) are in ``.attrs``."""
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].strip().partition(": ")
            if sep:
                meta[key] = value
    matrix = pd.read_csv(path, comment="#", index_col="channel")
    try:
        matrix.columns = matrix.columns.astype(matrix.index.dtype)
    except (TypeError, ValueError):
        pass
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{path}: not a square coherence matrix")
    matrix.attrs.update(meta)
    return matrix


def plot_coherence_matrix(matrix, filename: str | None = None, title: str | None = None,
                          distance: bool = True, cmap: str = "viridis",
                          vmin: float = 0.0, vmax: float = 1.0,
                          formats=("png", "pdf"), show: bool = True):
    """Plot a coherence matrix as an image.

    Args:
        matrix: DataFrame (from ``DASProcessor.calculate_coherence_matrix`` or
            ``read_coherence``) or the path of a matrix file.
        filename: Save as ``<filename>.<format>`` for each of ``formats``.
        title: Default: the event and the frequency band from the metadata.
        distance: Label the axes with the cable distance in km (channel x ``dx`` from
            the metadata) instead of the channel number, when ``dx`` is known.
        cmap, vmin, vmax: Colour map and limits (coherence is between 0 and 1).
        show: Call ``plt.show()``.

    The channels are drawn in their order in the matrix, one cell each, so gaps
    between channel ranges are not to scale; the tick labels give the real channels.

    Returns the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    if not isinstance(matrix, pd.DataFrame):
        matrix = read_coherence(matrix)
    meta = matrix.attrs
    channels = np.asarray(matrix.index)
    dx = None
    if distance:
        try:
            dx = float(meta["dx"])
        except (KeyError, TypeError, ValueError):
            dx = None

    def label(pos, _):
        i = int(round(pos))
        if not 0 <= i < channels.size:
            return ""
        return f"{channels[i] * dx / 1000:.2f}" if dx else f"{channels[i]}"

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax,
                   origin="lower", interpolation="nearest", aspect="equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(8, integer=True))
        axis.set_major_formatter(FuncFormatter(label))
    name = "Cable distance (km)" if dx else "Channel"
    ax.set_xlabel(name)
    ax.set_ylabel(name)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Magnitude-squared coherence")
    if title is None:
        parts = [str(meta.get("event", "")).strip()]
        if meta.get("freqmin_hz") not in (None, "") and meta.get("freqmax_hz") not in (None, ""):
            parts.append(f"{float(meta['freqmin_hz']):g}-{float(meta['freqmax_hz']):g} Hz")
        title = "  ".join(p for p in parts if p)
    if title:
        ax.set_title(title)
    fig.tight_layout()

    if filename:
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        for fmt in formats:
            fig.savefig(f"{filename}.{fmt}", dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


# ------------------------------------------------------------ coherence spectrum

def coherence_significance(n_segments: int, confidence: float = 0.95) -> float:
    """Magnitude-squared coherence that unrelated signals exceed with probability
    ``1 - confidence``, for ``n_segments`` independent segments:
    1 - (1 - confidence)^(1 / (n_segments - 1)). Overlapping segments are not fully
    independent, so this level is somewhat optimistic for them."""
    if n_segments < 2:
        return 1.0
    return float(1.0 - (1.0 - confidence) ** (1.0 / (n_segments - 1)))


def compute_coherence_spectrum(x: np.ndarray, y: np.ndarray, fs: float, segment_s: float = 10.0,
                               overlap: float = 0.5, window: str = "hann",
                               confidence: float = 0.95) -> pd.DataFrame:
    """Coherence between two records as a function of frequency.

    Args:
        x, y: The two records (same length and sampling), without NaN.
        fs: Sampling rate in Hz.
        segment_s: Welch segment length in seconds (frequency resolution 1/segment_s);
            at least two segments must fit.
        overlap: Segment overlap, fraction in [0, 1).
        window: Segment window (a ``scipy.signal.get_window`` name).
        confidence: For the significance level (``attrs["significance"]``).

    Returns a DataFrame indexed by ``frequency_hz`` with ``coherence`` (magnitude
    squared, 0-1, as ``scipy.signal.coherence``) and ``phase_rad`` (phase of the
    cross-spectrum of x and y; for y delayed by tau relative to x it is -2 pi f tau).
    ``attrs`` holds ``segments`` and ``significance``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be 1-D records of the same length")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    nperseg = max(2, min(int(round(segment_s * fs)), x.size))
    noverlap = min(int(round(overlap * nperseg)), nperseg - 1)
    n_segments = 1 + (x.size - nperseg) // (nperseg - noverlap)
    if n_segments < 2:
        raise ValueError(f"only {n_segments} segment of {nperseg / fs:g} s fits the "
                         f"{x.size / fs:g} s of data: use a shorter segment_s or longer data")
    kw = dict(fs=fs, window=window, nperseg=nperseg, noverlap=noverlap, detrend="constant")
    freqs, coh = sps.coherence(x, y, **kw)
    _, pxy = sps.csd(x, y, **kw)
    table = pd.DataFrame({"coherence": np.clip(coh, 0, 1), "phase_rad": np.angle(pxy)},
                         index=pd.Index(freqs, name="frequency_hz"))
    table.attrs.update(segments=n_segments, confidence=confidence,
                       significance=f"{coherence_significance(n_segments, confidence):.4f}")
    return table


def plot_coherence_spectrum(spectra, labels=None, filename: str | None = None,
                            title: str | None = None, log_frequency: bool = True,
                            phase: bool = True, xlim=None, formats=("png", "pdf"),
                            show: bool = True):
    """Plot coherence against frequency for one or more channel pairs, one colour each,
    with each pair's significance level dashed, and the cross-spectral phase below.

    Args:
        spectra: A DataFrame from ``DASProcessor.calculate_coherence_spectrum`` (or
            ``compute_coherence_spectrum``), the path of its file, or a list of them.
        labels: Legend labels, one per spectrum (default: each one's ``label``).
        filename: Save as ``<filename>.<format>`` for each of ``formats``.
        title: Default: the event, when all spectra share one.
        log_frequency: Logarithmic frequency axis (the 0 Hz bin is left out).
        phase: Add the phase panel (only where the coherence is above the significance
            level, where the phase means something).
        xlim: Frequency limits in Hz.
        show: Call ``plt.show()``.

    Returns the figure.
    """
    import matplotlib.pyplot as plt

    from .correlation import _save, read_table

    if isinstance(spectra, (pd.DataFrame, str, os.PathLike)):
        spectra = [spectra]
    spectra = [read_table(s) if not isinstance(s, pd.DataFrame) else s for s in spectra]
    if not spectra:
        raise ValueError("no coherence spectra to plot")
    if labels is not None and len(labels) != len(spectra):
        raise ValueError(f"{len(labels)} labels for {len(spectra)} spectra")

    if phase:
        fig, (ax, axp) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        axp = None
    events = set()
    for i, table in enumerate(spectra):
        f = table.index.to_numpy(dtype=float)
        keep = f > 0 if log_frequency else np.ones(f.size, bool)
        colour = f"C{i % 10}"
        meta = table.attrs
        label = labels[i] if labels is not None else meta.get("label") or f"pair {i + 1}"
        ax.plot(f[keep], table["coherence"].to_numpy()[keep], color=colour, lw=1.2, label=label)
        try:
            level = float(meta["significance"])
        except (KeyError, TypeError, ValueError):
            level = None
        if level is not None:
            ax.axhline(level, color=colour, ls="--", lw=0.8, alpha=0.8)
        if axp is not None and "phase_rad" in table.columns:
            ok = keep & ((table["coherence"].to_numpy() > level) if level is not None else True)
            axp.plot(f[ok], table["phase_rad"].to_numpy()[ok], ".", color=colour, ms=3)
        events.add(str(meta.get("event", "")))

    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Magnitude-squared coherence")
    ax.grid(alpha=0.3, which="both")
    conf = spectra[0].attrs.get("confidence")
    note = f" (dashed: {float(conf) * 100:g}% significance)" if conf not in (None, "") else ""
    ax.legend(fontsize="small", title=f"Channel pairs{note}", title_fontsize="small")
    bottom = axp if axp is not None else ax
    if axp is not None:
        axp.set_ylim(-np.pi, np.pi)
        axp.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        axp.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])
        axp.set_ylabel("Phase (rad)")
        axp.grid(alpha=0.3, which="both")
    if log_frequency:
        bottom.set_xscale("log")
    if xlim:
        bottom.set_xlim(xlim)
    bottom.set_xlabel("Frequency (Hz)")
    if title is None and len(events) == 1:
        title = events.pop()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, filename, formats, show)
    return fig
