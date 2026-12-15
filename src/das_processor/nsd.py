"""Noise spectral density (NSD) of DAS channels: calculation, NSD files and plots.

The NSD of one channel is the square root of its power spectral density (Welch's
method), in data units per square root of hertz. For a set of channels the files hold
the median, mean and two percentiles across the channels at each frequency, so sets of
different sizes (channel ranges) can be compared in one plot.

``compute_nsd`` returns a DataFrame; ``DASProcessor.calculate_nsd`` stores its metadata in
``DataFrame.attrs``, which ``write_nsd`` writes and ``read_nsd`` restores, so ``plot_nsd``
takes tables and files alike.

NSD files are CSV with ``#`` comment lines holding the metadata (event, channel range,
channels, sampling, units) followed by the columns ``frequency_hz``, ``median``,
``mean``, ``p<low>`` and ``p<high>``.
"""
from __future__ import annotations

import glob
import os
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.signal as sps

NSD_STATISTICS = ("median", "mean")
_CHUNK = 256          # channels per Welch call, to bound memory


def compute_nsd(data: np.ndarray, fs: float, segment_s: float = 10.0, overlap: float = 0.5,
                window: str = "hann", percentiles: Sequence[float] = (10, 90)) -> pd.DataFrame:
    """NSD statistics across the channels of ``data``.

    Args:
        data: Samples, shape (n_samples, n_channels). Channels with NaN samples should
              be removed first (they would give NaN spectra).
        fs: Sampling rate in Hz.
        segment_s: Length of the Welch segments in seconds; longer segments give finer
              frequency resolution (1 / segment_s) and fewer averages. Cut to the data
              length when longer.
        overlap: Overlap between segments, a fraction from 0 to below 1.
        window: Window for each segment (any ``scipy.signal.get_window`` name).
        percentiles: Lower and upper percentiles across channels.

    Returns a DataFrame indexed by ``frequency_hz`` with the columns ``median``,
    ``mean`` (square root of the mean PSD), ``p<low>`` and ``p<high>`` of the NSD.
    """
    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("data must be 2-D (samples, channels) with at least one channel")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    low, high = percentiles
    nperseg = max(2, min(int(round(segment_s * fs)), data.shape[0]))
    noverlap = min(int(round(overlap * nperseg)), nperseg - 1)

    psd = []
    for start in range(0, data.shape[1], _CHUNK):
        freqs, p = sps.welch(data[:, start:start + _CHUNK].astype(np.float64), fs=fs,
                             window=window, nperseg=nperseg, noverlap=noverlap,
                             detrend="constant", scaling="density", axis=0)
        psd.append(p)
    psd = np.concatenate(psd, axis=1)             # (n_freqs, n_channels)
    nsd = np.sqrt(psd)
    return pd.DataFrame({
        "median": np.median(nsd, axis=1),
        "mean": np.sqrt(psd.mean(axis=1)),
        _pcol(low): np.percentile(nsd, low, axis=1),
        _pcol(high): np.percentile(nsd, high, axis=1),
    }, index=pd.Index(freqs, name="frequency_hz"))


def _pcol(p: float) -> str:
    return f"p{p:g}"


def write_nsd(path, nsd: pd.DataFrame, meta: Mapping[str, object] | None = None) -> str:
    """Write an NSD table (from ``compute_nsd``) and its metadata (default: the table's
    ``attrs``) to a CSV file. The folder is created if needed. Returns the path."""
    if meta is None:
        meta = nsd.attrs
    folder = os.path.dirname(os.fspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# das-processor noise spectral density\n")
        for key, value in (meta or {}).items():
            text = str(value).replace("\n", " ")
            f.write(f"# {key}: {text}\n")
        nsd.to_csv(f, float_format="%.8g")
    return os.fspath(path)


def read_nsd(path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read an NSD file. Returns (table indexed by frequency_hz, metadata dict of strings);
    the metadata are also in ``table.attrs``."""
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].strip().partition(": ")
            if sep:
                meta[key] = value
    table = pd.read_csv(path, comment="#", index_col="frequency_hz")
    if "median" not in table.columns:
        raise ValueError(f"{path}: not an NSD file (no 'median' column)")
    table.attrs.update(meta)
    return table, meta


def _is_table(item) -> bool:
    return isinstance(item, pd.DataFrame) or (
        isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], pd.DataFrame))


def nsd_items(items) -> list[tuple[pd.DataFrame, dict, str]]:
    """(table, metadata, fallback label) for each NSD to plot. ``items`` is one or a list
    of: a file name or glob pattern, a DataFrame (metadata from its ``attrs``), or a
    (DataFrame, metadata) pair."""
    if isinstance(items, (str, os.PathLike)) or _is_table(items):
        items = [items]
    out = []
    for item in items:
        if isinstance(item, pd.DataFrame):
            out.append((item, dict(item.attrs), f"NSD {len(out) + 1}"))
        elif _is_table(item):
            out.append((item[0], {**item[0].attrs, **dict(item[1])}, f"NSD {len(out) + 1}"))
        else:
            for path in expand_nsd_files(item):
                table, meta = read_nsd(path)
                out.append((table, meta, os.path.basename(path)))
    for table, _, _ in out:
        if "median" not in table.columns:
            raise ValueError("an NSD table needs a 'median' column (see compute_nsd)")
    return out


def expand_nsd_files(files: str | os.PathLike | Iterable) -> list[str]:
    """File names from a name, a glob pattern or a list of them, in order, sorted per
    pattern, without duplicates."""
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    out = []
    for item in files:
        item = os.fspath(item)
        matches = sorted(glob.glob(item)) if glob.has_magic(item) else [item]
        out.extend(m for m in matches if m not in out)
    return out


def plot_nsd(nsd, labels: Sequence[str] | None = None, statistic: str = "median",
             band: bool = True, filename: str | None = None, title: str | None = None,
             xlim: tuple[float, float] | None = None, ylim: tuple[float, float] | None = None,
             formats: Sequence[str] = ("png", "pdf"), show: bool = True):
    """Plot one or more NSDs in one figure, one colour each.

    Args:
        nsd: What to plot, one or a list of: NSD file names or glob patterns (e.g.
            ``"NSD/EV_*_NSD_*.csv"``), DataFrames from ``calculate_nsd`` or
            ``compute_nsd`` (metadata from their ``attrs``), or (DataFrame, metadata)
            pairs. They can be mixed.
        labels: Legend labels, one per NSD (default: each one's ``label``, else the file
            name or ``NSD <n>``).
        statistic: ``"median"`` or ``"mean"`` line.
        band: Shade the range between the two percentiles of each NSD.
        filename: Save the figure as ``<filename>.<format>`` for each of ``formats``.
        title: Figure title (default: the event, when all NSDs share one).
        xlim, ylim: Axis limits (Hz, NSD units).
        show: Call ``plt.show()``.

    Returns the figure.
    """
    import matplotlib.pyplot as plt

    if statistic not in NSD_STATISTICS:
        raise ValueError(f"statistic must be one of {NSD_STATISTICS}")
    items = nsd_items(nsd)
    if not items:
        raise ValueError("nothing to plot: no NSD files or tables")
    if labels is not None and len(labels) != len(items):
        raise ValueError(f"{len(labels)} labels for {len(items)} NSDs")

    cmap = plt.get_cmap("tab10" if len(items) <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(9, 6))
    units, events = set(), set()
    for i, (table, meta, fallback) in enumerate(items):
        keep = table.index > 0                             # log axis
        try:                                               # the Nyquist bin is not doubled
            keep &= table.index < float(meta["fs_hz"]) / 2  # in a one-sided PSD: a false drop
        except (KeyError, TypeError, ValueError):
            pass
        table = table[keep]
        colour = cmap(i % cmap.N)
        label = labels[i] if labels is not None else meta.get("label") or fallback
        ax.plot(table.index, table[statistic], color=colour, lw=1.2, label=label)
        pcols = [c for c in table.columns if c.startswith("p")]
        if band and len(pcols) == 2:
            ax.fill_between(table.index, table[pcols[0]], table[pcols[1]], color=colour,
                            alpha=0.2, lw=0)
        units.add(str(meta.get("nsd_unit", "")))
        events.add(str(meta.get("event", "")))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (Hz)")
    unit = units.pop() if len(units) == 1 else ""
    ax.set_ylabel(f"Noise spectral density ({unit})" if unit else "Noise spectral density")
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    if title is None and len(events) == 1:
        title = events.pop()
    if title:
        ax.set_title(title)
    ax.grid(True, which="major", alpha=0.5)
    ax.grid(True, which="minor", alpha=0.15)
    band_note = " (shaded: percentiles across channels)" if band else ""
    ax.legend(title=f"{statistic.capitalize()} NSD{band_note}", fontsize="small")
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
