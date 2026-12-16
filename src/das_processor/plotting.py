"""Plotting methods of ``DASProcessor``, provided as a mixin.

``DASProcessor`` inherits from :class:`PlottingMixin`, so ``proc.plot_seismic_section(...)`` and the
other ``plot_*`` methods work as before. They rely on the processor's attributes (``dfdas``,
``exec_params`` ...), so they are not meant to be used on their own.
"""
from __future__ import annotations

# --- Standard library --------------------------------------------------------
import datetime
import logging
import os
import re
import subprocess
import warnings
from typing import Any, NamedTuple

# --- Third party -------------------------------------------------------------
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as sps
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap, ListedColormap
from matplotlib.dates import DateFormatter
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from obspy import read, Stream, UTCDateTime
from obspy.geodetics import degrees2kilometers, gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel

# --- Local -------------------------------------------------------------------
from .coords import get_earthquake, get_travel_times
from .maps import plot_event_map
from . import beamforming as _beamforming
from . import coherence as _coherence
from . import correlation as _correlation
from . import nsd as _nsd
from . import spectrogram as _spectrogram
from . import whale as _whale

logger = logging.getLogger(__name__)


# Colormaps whose midpoint is meaningful (zero for signed data).
_DIVERGING_CMAPS = frozenset({
    'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu', 'RdYlBu', 'RdYlGn',
    'Spectral', 'coolwarm', 'bwr', 'seismic',
    'berlin', 'managua', 'vanimo',          # matplotlib >= 3.10
})

# Colormaps that run from low to high with no meaningful centre.
# Cyclic maps (twilight, hsv) are listed here: their wrap-around point is
# not a "zero", so symmetric limits don't help.
_NON_DIVERGING_CMAPS = frozenset({
    'viridis', 'plasma', 'inferno', 'magma', 'cividis', 'turbo',
    'gray', 'binary', 'Greys', 'Blues', 'Greens', 'Oranges', 'Reds',
    'Purples', 'YlOrRd', 'YlGnBu', 'hot', 'afmhot', 'gist_heat', 'copper',
    'bone', 'cubehelix', 'jet', 'rainbow', 'gist_rainbow', 'nipy_spectral',
    'twilight', 'twilight_shifted', 'hsv',
})


def _is_diverging_cmap(cmap: str | Colormap) -> bool | None:
    """
    True if cmap is a known diverging map, False if a known non-diverging
    map, None if it is in neither set. Handles reversed ('_r') names and
    Colormap objects.
    """
    name = cmap if isinstance(cmap, str) else getattr(cmap, "name", "")
    base = name[:-2] if name.endswith("_r") else name
    if base in _DIVERGING_CMAPS:
        return True
    if base in _NON_DIVERGING_CMAPS:
        return False
    return None


def _auto_clim(
    data: np.ndarray, cmap: str | Colormap, pct: float = 98, symmetric: bool | None = None
) -> tuple[float, float]:
    """
    Colour limits for imshow/pcolormesh that suit the colormap.

    symmetric: True forces (-v, v); False uses the data percentiles;
    None (default) decides from the colormap sets above. A colormap in
    neither set is treated as non-diverging, with a warning.
    """
    if symmetric is None:
        symmetric = _is_diverging_cmap(cmap)
        if symmetric is None:
            warnings.warn(
                f"Colormap {cmap!r} is not classified as diverging or "
                "non-diverging; using data percentiles. Pass symmetric=True "
                "for a diverging map.", stacklevel=2)
            symmetric = False
    if symmetric:
        vmax = np.percentile(np.abs(data), pct)
        return -vmax, vmax
    lo, hi = np.percentile(data, [100 - pct, pct])
    return lo, hi


# ---------------------------------------------------------------------------
# Helpers for the seismic section plots (pure numpy, no plotting)
# ---------------------------------------------------------------------------
class _SectionWindow(NamedTuple):
    """The DAS dataframe unpacked for plotting."""
    data: np.ndarray
    dt: float
    fs: float
    dx_native: float
    window_start_utc: Any
    time_axis: np.ndarray            # seconds from the first sample
    absolute_offsets_km: np.ndarray  # distance along the cable of every channel


def _section_window(dfdas: Any, dx_default: float) -> _SectionWindow:
    """Arrays and axes of ``dfdas``; ``dx_default`` is used if the metadata has no dx."""
    data = dfdas.to_numpy()
    dt = dfdas.meta['dt']
    fs = 1.0 / dt
    window_start_utc = UTCDateTime(dfdas.meta['time'])
    time_axis = (dfdas.index - dfdas.index[0]).total_seconds()

    dx_native = dfdas.meta.get('dx', dx_default)
    absolute_offsets_km = (dfdas.columns.to_numpy() * dx_native) / 1000.0
    return _SectionWindow(data, dt, fs, dx_native, window_start_utc, time_axis, absolute_offsets_km)


def _crop_offsets(
    data: np.ndarray, absolute_offsets_km: np.ndarray, start_offset_km: float, end_offset_km: float
) -> tuple[np.ndarray, np.ndarray]:
    """Channels whose offset is within [start, end]: (data, offsets_km)."""
    spatial_mask = (absolute_offsets_km >= start_offset_km) & (absolute_offsets_km <= end_offset_km)
    return data[:, spatial_mask], absolute_offsets_km[spatial_mask]


def _crop_time(sub_data: np.ndarray, time_axis: np.ndarray, max_time_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Samples up to ``max_time_s``: (data, time)."""
    time_mask = time_axis <= max_time_s
    return sub_data[time_mask, :], time_axis[time_mask]


def _bandpass_columns(sub_data: np.ndarray, fs: float, lowcut: float = 0.5, highcut: float = 20.0) -> np.ndarray:
    """Zero-phase 4th-order Butterworth bandpass of every channel (column)."""
    nyq = 0.5 * fs
    b, a = sps.butter(4, [lowcut / nyq, highcut / nyq], btype='band')
    return sps.filtfilt(b, a, sub_data, axis=0)


def _pick_traces(
    offsets_km: np.ndarray, start_offset_km: float, end_offset_km: float, spacing_km: float
) -> tuple[list[int], np.ndarray]:
    """Channels closest to a regular offset grid, each used once: (indices, offsets)."""
    target_offsets = np.arange(start_offset_km, end_offset_km, spacing_km)
    final_offsets = []
    final_data_indices = []
    chosen = set()
    for target in target_offsets:
        idx = np.abs(offsets_km - target).argmin()
        if idx not in chosen:
            chosen.add(idx)
            final_data_indices.append(idx)
            final_offsets.append(offsets_km[idx])
    return final_data_indices, np.array(final_offsets)


def _wiggle_segments(
    final_data: np.ndarray, final_offsets: np.ndarray, plot_time: np.ndarray, fs: float,
    max_deflection_km: float, use_agc: bool, agc_window_s: float, agc_clip: float,
) -> np.ndarray:
    """Line segments (n_traces, n_samples, 2) of [offset + scaled amplitude, time].

    Each trace is detrended, edge-tapered to zero, then normalised either by a
    running RMS (AGC, clipped at ``agc_clip``) or by its standard deviation. Without
    AGC, a flat trace is skipped, so fewer segments than traces can come back.
    """
    agc_win_samples = max(1, int(agc_window_s * fs))
    agc_kernel = np.ones(agc_win_samples) / agc_win_samples

    # One array for all traces; the shared time axis goes in once, x is filled per trace.
    segments = np.empty((final_data.shape[1], plot_time.size, 2))
    segments[:, :, 1] = plot_time
    n_seg = 0

    for i in range(final_data.shape[1]):
        traccia = final_data[:, i]
        traccia = sps.detrend(traccia)
        traccia = traccia - np.median(traccia)
        edge_samples = int(0.5 * fs)
        if edge_samples > 0:
            traccia[:edge_samples] = 0
            traccia[-edge_samples:] = 0

        if use_agc:
            local_power = sps.fftconvolve(traccia**2, agc_kernel, mode='same')
            local_rms = np.sqrt(np.maximum(local_power, 0))
            floor = np.median(local_rms[local_rms > 0]) * 0.05 if np.any(local_rms > 0) else 1e-12
            local_rms = np.maximum(local_rms, floor if floor > 0 else 1e-12)
            traccia_norm = np.clip(traccia / local_rms, -agc_clip, agc_clip)
            traccia_km = (traccia_norm / agc_clip) * max_deflection_km
        else:
            std_local = np.std(traccia)
            if std_local == 0:
                continue
            traccia_norm = np.clip(traccia / std_local, -2.5, 2.5)
            traccia_km = (traccia_norm / 2.5) * max_deflection_km

        segments[n_seg, :, 0] = final_offsets[i] + traccia_km
        n_seg += 1
    return segments[:n_seg]


def _agc_trace(data: np.ndarray, fs: float, window_s: float = 2.0) -> np.ndarray:
    """Automatic gain control: ``data`` divided by its running RMS (``window_s`` window),
    clipped to +-3. The RMS is floored at 10% of its median so quiet parts are not blown up."""
    data = np.asarray(data, dtype=float)
    window_samples = max(1, int(window_s * fs))
    kernel = np.ones(window_samples) / window_samples
    power = sps.fftconvolve(data**2, kernel, mode='same')
    rms = np.sqrt(np.maximum(power, 1e-12))
    floor = np.median(rms) * 0.1
    rms[rms < floor] = floor
    return np.clip(data / rms, -3, 3)


def _agc_normalise(sub_data: np.ndarray, fs: float) -> None:
    """In place: divide each channel by its running RMS (2 s window), clip to +-3."""
    for i in range(sub_data.shape[1]):
        sub_data[:, i] = _agc_trace(sub_data[:, i], fs)


def _enhanced_segments(
    sub_data: np.ndarray, offsets_km: np.ndarray, plot_time: np.ndarray, max_deflection: float
) -> np.ndarray:
    """Line segments (n_traces, n_samples, 2) for the enhanced wiggle panel."""
    segments = np.empty((sub_data.shape[1], plot_time.size, 2))
    segments[:, :, 1] = plot_time
    for i in range(sub_data.shape[1]):
        trace = sub_data[:, i]
        trace = sps.detrend(trace)
        trace = trace - np.median(trace)
        segments[i, :, 0] = offsets_km[i] + trace * max_deflection / 3.0
    return segments


def _band_text(freqmin, freqmax) -> str:
    """", 2-15 Hz" or ", above 2 Hz" for a band-pass, "" without one."""
    if not (freqmin or freqmax):
        return ""
    return f", {freqmin or 0:g}-{freqmax:g} Hz" if freqmax else f", above {freqmin:g} Hz"


class PlottingMixin:
    """The ``plot_*`` methods of DASProcessor (see the module docstring)."""

    def plot_channel_map(self, offsets, original_offsets, filename=None, event=None, suffix="",
                         show=True):
        """
        Wraps the offset range into a 2D map, `cols` columns wide, with the
        number of lines calculated automatically. One cell = one offset.
        - Green (1): Requested and present
        - Red (2): Requested but missing
        - Blue (3): Present in original file, but not requested
        - White (0): Nothing at this offset

        Args:
            offsets: The requested channels (dfdas column numbers).
            original_offsets: The channels present in the data.
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_channel_map``); PNG and PDF are written.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there is nothing to plot.
        """
        if original_offsets is None or len(original_offsets) == 0 or offsets is None or len(offsets) == 0:
            logger.warning("No valid offsets are available for plotting.")
            return None

        step = max(1, int(self.roi_step)) # symbol width to improve readability

        # 1. Establish the offset range
        min_offset = min(min(original_offsets), min(offsets)) if len(offsets) > 0 else min(original_offsets)
        max_offset = max(max(original_offsets), max(offsets)) if len(offsets) > 0 else max(original_offsets)
        min_offset = int(min_offset)
        max_offset = int(max_offset)
    
        n_units = (max_offset - min_offset) + step

        # Automatic line width
        if n_units > 10000:
            cols = 1000
        elif n_units >= 5000:
            cols = 500
        else:
            cols = 100
        cols = -(-cols // step) * step             # multiple of step: no symbol straddles two lines
        n_rows = -(-n_units // cols)               # ceil division
        
       
        # 2. Matrix with one cell per offset unit; each offset paints `step` cells
        matrix = np.zeros((n_rows, cols), dtype=int) 

        def paint(idx, code):
            idx = np.asarray(idx, dtype=int)
            rows_ = np.repeat((idx // cols)[:, None], step, axis=1)
            cols_ = (idx % cols)[:, None] + np.arange(step)
            ok = cols_ < cols                      # safety clip at the line end
            matrix[rows_[ok], cols_[ok]] = code

    
        orig_idx = (np.asarray(list(original_offsets), dtype=int) - min_offset) 
        req_idx = (np.asarray(offsets, dtype=int) - min_offset) 

        paint(orig_idx, 3)                         # present, not requested (so far)
        paint(req_idx, 2)                          # requested, missing (so far)
        paint(np.intersect1d(orig_idx, req_idx), 1)  # requested and present
        
        # 3. Wrap into lines of `cols` columns, with blank spacer lines in between
        gap = 1                                    # blank lines between data lines
        stride = 1 + gap
        spaced = np.zeros((n_rows * stride - gap, cols), dtype=int)   # 0 = white
        spaced[::stride] = matrix                  # data lines at 0, 2, 4, ...
             # 4. Plot
        cmap = ListedColormap(['white', 'green', 'red', 'blue'])

        fig, ax = plt.subplots(figsize=(16, max(3, n_rows * 0.15)))
        ax.imshow(spaced, cmap=cmap, vmin=0, vmax=3, aspect='auto',
                  interpolation='nearest')

        
        # x: real offset within the line, y: first offset of each line
        x_step = max(1, cols // 10)
        xticks = np.arange(0, cols, x_step)
        ax.set_xticks(xticks)
        #ax.set_xticklabels([str(int(c)) for c in xticks])
        #ax.set_xlabel(f"Offset within line (0-{cols - 1})")
        
        row_step = max(1, n_rows // 15)
        ytick_rows = np.arange(0, n_rows, row_step)
        ax.set_yticks(ytick_rows * stride)         # account for the spacer lines
        ax.set_yticklabels([str(int(min_offset + r * cols)) for r in ytick_rows])
        ax.set_ylabel("Line start offset")

        ax.legend(handles=[
            Patch(facecolor='green', label='Requested & present'),
            Patch(facecolor='red', label='Requested, missing'),
            Patch(facecolor='blue', label='Present, not requested'),
        ], loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)

        fig.tight_layout()
        filename = filename or self._figure_filename(event, suffix, "channel_map")
        _correlation._save(fig, filename, ("png", "pdf"), show)
        logger.info(f"Channel map saved to {filename}.png/.pdf")
        return fig

    def _figure_filename(self, event, suffix, name):
        """``<figures_path>/<event><suffix>_<name>``, with spaces replaced by underscores."""
        event = event or getattr(self, "event", None) or name
        folder = (getattr(self, "path_params", None) or {}).get("figures_path") or "./"
        return os.path.join(folder, f"{event}{suffix}_{name}".replace(" ", "_"))

    def plot_nsd(self, nsd=None, labels=None, statistic="median", band=True, filename=None,
                 title=None, xlim=None, ylim=None, event=None, suffix="", show=True):
        """Plot NSDs (from ``calculate_nsd``) in one figure, one colour each, so several
        channel ranges, events or time windows can be compared.

        Args:
            nsd: The list ``calculate_nsd`` returns (files, or tables with
                ``write=False``), or any mix of NSD file names, glob patterns (e.g.
                ``"NSD/EV_NSD_*.csv"``) and DataFrames. Default: the sets of the last
                ``calculate_nsd``.
            labels: Legend labels, one per file (default: each file's label, e.g.
                ``spectrogram 1200-1205``).
            statistic: ``"median"`` (default) or ``"mean"`` line.
            band: Shade the percentile range across channels.
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_NSD``); PNG and PDF are written.
            title, xlim, ylim: Title (default: the event) and axis limits.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there are no files.
        """
        if nsd is None or (isinstance(nsd, list) and not nsd):
            nsd = self.nsd_files or self.nsd_tables
        if not _nsd.nsd_items(nsd):
            logger.warning("No NSD to plot: run calculate_nsd() or give files or tables.")
            return None
        if filename is None:
            event = event or self.event or "NSD"
            folder = self.path_params.get("figures_path") or "./"
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_NSD")
        fig = _nsd.plot_nsd(nsd, labels=labels, statistic=statistic, band=band,
                            filename=filename, title=title, xlim=xlim, ylim=ylim, show=show)
        logger.info(f"NSD plot saved to {filename}.png/.pdf")
        return fig

    def plot_coherence_spectrum(self, spectra=None, labels=None, filename=None, title=None,
                                log_frequency=True, phase=True, xlim=None, event=None,
                                suffix="", show=True):
        """Plot coherence against frequency for one or more channel pairs (from
        ``calculate_coherence_spectrum``), one colour each, with the significance levels
        and the cross-spectral phase.

        Args:
            spectra: A DataFrame, a file, or a list of them (default: the last
                ``calculate_coherence_spectrum``).
            labels: Legend labels (default: ``"<a> - <b> (<separation> m)"``).
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_coherence_spectrum``); PNG and PDF.
            title: Default: the event.
            log_frequency: Logarithmic frequency axis.
            phase: Add the phase panel.
            xlim: Frequency limits in Hz.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there is nothing to plot.
        """
        spectra = self.coherence_spectrum if spectra is None else spectra
        if spectra is None or (isinstance(spectra, list) and not spectra):
            logger.warning("No coherence spectrum to plot: run calculate_coherence_spectrum().")
            return None
        if filename is None:
            event = event or self.event or "coherence"
            folder = self.path_params.get("figures_path") or "./"
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_coherence_spectrum")
        fig = _coherence.plot_coherence_spectrum(spectra, labels=labels, filename=filename,
                                                 title=title, log_frequency=log_frequency,
                                                 phase=phase, xlim=xlim, show=show)
        logger.info(f"Coherence spectrum plot saved to {filename}.png/.pdf")
        return fig

    def plot_coherence_matrix(self, matrix=None, filename=None, title=None, distance=True,
                              cmap="viridis", event=None, suffix="", show=True):
        """Plot a coherence matrix (from ``calculate_coherence_matrix``).

        Args:
            matrix: The DataFrame ``calculate_coherence_matrix`` returns, or the path of
                a matrix file (default: the last calculation).
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_coherence``); PNG and PDF are written.
            title: Default: the event and the frequency band.
            distance: Label the axes with the cable distance (km) instead of channels.
            cmap: Colour map.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there is no matrix.
        """
        matrix = self.coherence_matrix if matrix is None else matrix
        if matrix is None:
            logger.warning("No coherence matrix to plot: run calculate_coherence_matrix().")
            return None
        if filename is None:
            event = event or self.event or "coherence"
            folder = self.path_params.get("figures_path") or "./"
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_coherence")
        fig = _coherence.plot_coherence_matrix(matrix, filename=filename, title=title,
                                               distance=distance, cmap=cmap, show=show)
        logger.info(f"Coherence matrix plot saved to {filename}.png/.pdf")
        return fig

    def plot_external_correlation(self, result=None, filename=None, title=None, distance=True,
                                  event=None, suffix="", show=True):
        """Plot the result of ``correlate_external``: peak correlation against channel,
        the cross-correlation of the best channel, and both records over time.

        Args:
            result: An ``ExternalCorrelation`` (default: the last ``correlate_external``).
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_xcorr_<channel>``); PNG and PDF.
            title: Default: the event, best channel, correlation and lag.
            distance: Cable distance on the first panel instead of channel numbers.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there is no result.
        """
        result = self.external_correlation if result is None else result
        if result is None:
            logger.warning("No external correlation to plot: run correlate_external().")
            return None
        if filename is None:
            event = event or self.event or "external"
            folder = self.path_params.get("figures_path") or "./"
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}"
                                            f"_xcorr_{result.meta.get('channel', result.best_channel)}")
        fig = _correlation.plot_external_correlation(result, filename=filename, title=title,
                                                     distance=distance, show=show)
        logger.info(f"External correlation plot saved to {filename}.png/.pdf")
        return fig

    def plot_autocorrelation(self, acf=None, filename=None, title=None, distance=True,
                             cmap="RdBu_r", event=None, suffix="", show=True):
        """Plot autocorrelations (from ``calculate_autocorrelation``): lag against
        channel, with the mean over the channels above.

        Args:
            acf: The DataFrame ``calculate_autocorrelation`` returns, or the path of its
                file (default: the last calculation).
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_autocorr``); PNG and PDF are written.
            title: Default: the event and the band.
            distance: Cable distance (km) instead of channel numbers.
            cmap: Colour map, from -1 to 1.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there is nothing to plot.
        """
        acf = self.autocorrelation if acf is None else acf
        if acf is None:
            logger.warning("No autocorrelation to plot: run calculate_autocorrelation().")
            return None
        if filename is None:
            event = event or self.event or "autocorr"
            folder = self.path_params.get("figures_path") or "./"
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_autocorr")
        fig = _correlation.plot_autocorrelation(acf, filename=filename, title=title,
                                                distance=distance, cmap=cmap, show=show)
        logger.info(f"Autocorrelation plot saved to {filename}.png/.pdf")
        return fig

    def plot_beamforming(self, table=None, filename=None, title=None, event=None, suffix="",
                         show=True):
        """Plot beamforming results (from ``beamform``) against time: relative and
        absolute power, back azimuth (or slowness along the cable) and apparent velocity.

        Args:
            table: The DataFrame ``beamform`` returns, or the path of its file
                (default: the last ``beamform``).
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_beam``); PNG and PDF are written.
            title: Default: the event, method and band.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there is nothing to plot.
        """
        table = self.beamforming if table is None else table
        if table is None:
            logger.warning("No beamforming result to plot: run beamform().")
            return None
        if filename is None:
            event = event or self.event or "beam"
            folder = self.path_params.get("figures_path") or "./"
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_beam")
        fig = _beamforming.plot_beamforming(table, filename=filename, title=title, show=show)
        logger.info(f"Beamforming plot saved to {filename}.png/.pdf")
        return fig

    def plot_beamforming_map(self, maps=None, window=None, filename=None, title=None,
                             velocities=(1.5, 3.0, 6.0), event=None, suffix="", show=True):
        """2-D beamforming plot from the power maps of ``beamform``: the slowness plane
        (one window, or the mean of all) for the ``"coords"`` geometry, or power against
        time and slowness along the cable for ``"line"``.

        Args:
            maps: A ``BeamMaps`` or the path of its ``.npz`` (default: the last
                ``beamform``, run with ``keep_maps=True``).
            window: Window number or time for the slowness plane; None averages all.
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_beam_map``); PNG and PDF are written.
            title: Default: the event, method, band and window.
            velocities: Apparent velocities (km/s) drawn as circles.
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there are no maps.
        """
        maps = self.beamforming_maps if maps is None else maps
        if maps is None:
            logger.warning("No beamforming maps to plot: run beamform() with keep_maps=True.")
            return None
        if filename is None:
            event = event or self.event or "beam"
            folder = self.path_params.get("figures_path") or "./"
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_beam_map")
        fig = _beamforming.plot_beamforming_map(maps, window=window, filename=filename,
                                                title=title, velocities=velocities, show=show)
        logger.info(f"Beamforming map saved to {filename}.png/.pdf")
        return fig

    def plot_cross_correlation_heatmap(self, vmin=None, vmax=None, cmap='RdBu_r', filename=None,
                                       title=None, event=None, suffix="", show=True):
        """
        Plots all cross-correlation results (from ``cross_correlate``) as a 2D
        heatmap/waterfall plot: lag against distance along the cable.

        Args:
            vmin, vmax: Colour limits (default: from the data).
            cmap: Colour map.
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_crosscorr``); PNG and PDF are written.
            title: Default: "DAS Cross-Correlation Matrix (Waterfall Plot)".
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there are no results.
        """
        if not hasattr(self, 'cross_correlation_results') or not self.cross_correlation_results:
            logger.warning("No cross-correlation results found. Run cross_correlate() first.")
            return None

        # 1. Extract channels and sort them to ensure proper spatial ordering
        channels = sorted(list(self.cross_correlation_results.keys()))

        # 2. Grab lags from the first channel to set up our X-axis extent
        sample_channel = channels[0]
        lags = self.cross_correlation_results[sample_channel]['lags']

        # 3. Build a 2D matrix (Shape: num_channels x num_lags)
        corr_matrix = np.array([self.cross_correlation_results[ch]['correlation'] for ch in channels])

        # 4. Set up spatial axis (convert channel indices to actual meters if dx exists)
        dx = self.dfdas.meta.get('dx', 1) if self.dfdas is not None else 1
        distances = [int(ch * dx) for ch in channels]

        # 5. Plotting
        fig, ax = plt.subplots(figsize=(12, 7))

        # extent defines [xmin, xmax, ymin, ymax] for the pixel mapping
        extent = [lags.min(), lags.max(), distances[-1], distances[0]]

        # Dynamic color scaling based on data if not provided
        if vmin is None or vmax is None:
            auto_min, auto_max = _auto_clim(corr_matrix, cmap)
            vmin = auto_min if vmin is None else vmin
            vmax = auto_max if vmax is None else vmax       

        im = ax.imshow(corr_matrix, aspect='auto', extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)

        fig.colorbar(im, ax=ax, label='Cross-Correlation Amplitude')
        ax.set_title(title or 'DAS Cross-Correlation Matrix (Waterfall Plot)', fontsize=14, pad=15)
        ax.set_xlabel('Lag Time (seconds)', fontsize=12)
        ax.set_ylabel('Distance (metres)', fontsize=12)
        ax.grid(alpha=0.3, linestyle='--')

        fig.tight_layout()
        filename = filename or self._figure_filename(event, suffix, "crosscorr")
        _correlation._save(fig, filename, ("png", "pdf"), show)
        logger.info(f"Cross-correlation heatmap saved to {filename}.png/.pdf")
        return fig

    def plot_cross_correlation_lines(self, channels_to_plot=None, filename=None, title=None,
                                     event=None, suffix="", show=True):
        """
        Plots cross-correlation functions (from ``cross_correlate``) as line graphs for
        specific channels.

        Args:
            channels_to_plot: dfdas column numbers (default: the first, middle and last).
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_crosscorr_lines``); PNG and PDF are written.
            title: Default: "Cross-Correlation Profiles".
            event, suffix: For the default file name.
            show: Call ``plt.show()``.

        Returns the figure, or None when there are no results.
        """
        if not hasattr(self, 'cross_correlation_results') or not self.cross_correlation_results:
            logger.warning("No cross-correlation results found.")
            return None

        # If no channels are specified, just grab 3 evenly spaced ones
        all_channels = sorted(list(self.cross_correlation_results.keys()))
        if channels_to_plot is None:
            idx = np.linspace(0, len(all_channels) - 1, 3, dtype=int)
            channels_to_plot = [all_channels[i] for i in idx]

        fig, ax = plt.subplots(figsize=(10, 5))

        for ch in channels_to_plot:
            if ch in self.cross_correlation_results:
                lags = self.cross_correlation_results[ch]['lags']
                corr = self.cross_correlation_results[ch]['correlation']

                dx = self.dfdas.meta.get('dx', 1) if self.dfdas is not None else 1
                distance = int(ch * dx)

                ax.plot(lags, corr, label=f"Ch {ch} ({distance} m)")

        ax.set_title(title or 'Cross-Correlation Profiles', fontsize=14)
        ax.set_xlabel('Lag Time (seconds)', fontsize=12)
        ax.set_ylabel('Correlation Amplitude', fontsize=12)
        ax.axvline(0, color='black', linestyle=':', alpha=0.5, label='Zero Lag')
        ax.legend(loc='upper right')
        ax.grid(alpha=0.4)

        fig.tight_layout()
        filename = filename or self._figure_filename(event, suffix, "crosscorr_lines")
        _correlation._save(fig, filename, ("png", "pdf"), show)
        logger.info(f"Cross-correlation lines saved to {filename}.png/.pdf")
        return fig

    def plot_channel_spectrogram(self, channel=None, segment_s=None, overlap=0.5, window="hann",
                                 fmin=None, fmax=None, freqmin=None, freqmax=None, band=None,
                                 log_frequency=False, vmin=None, vmax=None, cmap="viridis",
                                 filename=None, title=None, event=None, suffix="", show=True,
                                 stream=None):
        """Spectrogram of one DAS channel, under its waveform (see
        ``das_processor.spectrogram``), from ``self.dfdas`` or from a MiniSEED stream.

        Args:
            channel: DAS channel (the nearest available one, with a warning, if not
                loaded; default: the first loaded channel, or the first trace).
            segment_s: Segment length in seconds (frequency resolution 1/segment_s;
                default: about 200 segments over the record).
            overlap, window: Segment overlap (fraction) and window.
            fmin, fmax: Frequency axis limits in Hz (default: up to Nyquist).
            freqmin, freqmax: Optional band-pass (zero phase) applied to the record
                before plotting and computing the spectrogram; the record is then
                also detrended and tapered.
            band: Name of a band in ``exec_params["spectrogram_freq_params"]``
                (``{"name": {"fmin": ..., "fmax": ... or "nyquist"}}``): its limits are
                the band-pass and the frequency axis, unless freqmin/freqmax or
                fmin/fmax are given. (This replaces ``freq_type`` of the removed
                ``plot_spectrogram``.)
            log_frequency: Logarithmic frequency axis.
            vmin, vmax: Colour limits in dB (default: 2nd and 99.8th percentiles).
            cmap: Colour map.
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_spectrogram_ch<channel>``, with
                ``_mseed`` before ``_ch`` for a stream); PNG and PDF.
            title: Default: the event, channel and cable distance (and trace id).
            event, suffix: For the default file name and title.
            show: Call ``plt.show()``.
            stream: Where the data comes from. None (default): ``self.dfdas``, or
                ``self.mseed_stream`` when no DataFrame is loaded. ``"mseed"``:
                ``self.mseed_stream`` (from ``dfdas_to_mseed``, possibly decimated).
                An ObsPy Stream or Trace, or the path of a MiniSEED file, is used as
                given. The trace of ``channel`` is found from ``stats.distance`` (or
                the numeric station code) and the channel spacing.

        Returns the figure, or None when there is no data. The frequencies, times (s)
        and PSD are kept in ``self.channel_spectrogram``.
        """
        record = self._spectrogram_record(channel, stream)
        if record is None:
            return None
        x, fs, start, channel, trace_id, unit = record
        freqmin, freqmax, fmin, fmax = self._spectrogram_band(band, fs, freqmin, freqmax, fmin, fmax)
        if freqmin or freqmax:
            x = _correlation.condition(x, fs, freqmin, freqmax)
        event = event or self.event or "spectrogram"
        if title is None:
            km = self._channel_km(channel)
            where = f" at {km:.3f} km" if km is not None else ""
            what = f"channel {channel}{where}" if channel is not None else ""
            if trace_id is not None:
                what = f"{trace_id}" + (f", {what}" if what else "")
            title = f"{event}  {what}{_band_text(freqmin, freqmax)}"
        if filename is None:
            folder = self.path_params.get("figures_path") or "./"
            name = f"ch{channel}" if channel is not None else str(trace_id)
            kind = "_mseed" if trace_id is not None else ""
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_spectrogram{kind}_{name}")
        fig, data = _spectrogram.plot_spectrogram(
            x, fs, start=start, segment_s=segment_s, overlap=overlap, window=window,
            fmin=fmin, fmax=fmax, log_frequency=log_frequency, vmin=vmin, vmax=vmax,
            cmap=cmap, unit=unit, title=title, filename=filename, show=show)
        self.channel_spectrogram = dict(zip(("frequencies", "times", "psd"), data), channel=channel)
        if trace_id is not None:
            self.channel_spectrogram["trace"] = trace_id
        logger.info(f"Spectrogram of {trace_id or f'channel {channel}'} saved to {filename}.png/.pdf")
        return fig

    def plot_channels_spectrogram(self, channels=None, n_channels=4, segment_s=None, overlap=0.5,
                                  window="hann", fmin=None, fmax=None, freqmin=None, freqmax=None,
                                  band=None, log_frequency=False, vmin=None, vmax=None,
                                  common_scale=True, waveforms=False, cmap="viridis",
                                  filename=None, title=None, event=None, suffix="", show=True,
                                  stream=None):
        """Spectrograms of several DAS channels in one figure: one panel per channel,
        sharing the time and frequency axes and, by default, one colour scale.

        Args:
            channels: DAS channels (each the nearest available one, with a warning, if
                not loaded). Default: ``n_channels`` evenly spaced over the loaded
                channels (or over the traces of the stream).
            n_channels: How many channels to take when ``channels`` is not given.
            common_scale: One colour scale and colour bar for all panels, so levels can
                be compared; False gives each panel its own.
            waveforms: Draw each channel's waveform in a small panel above its
                spectrogram.
            stream: As for ``plot_channel_spectrogram``: None (``self.dfdas``),
                ``"mseed"``, a Stream, a Trace or a MiniSEED file.
            segment_s, overlap, window, fmin, fmax, freqmin, freqmax, band,
            log_frequency, vmin, vmax, cmap, event, suffix, show: As for
                ``plot_channel_spectrogram``.
            filename: Output path without extension (default
                ``<figures_path>/<event><suffix>_spectrogram[_mseed]_ch<first>-ch<last>``).
            title: Default: the event, the number of channels and the band-pass.

        Returns the figure, or None when there is no data. The spectrograms are kept in
        ``self.channels_spectrogram``: ``{"channels", "frequencies", "times", "psd"}``,
        each a list with one item per channel (and ``"traces"``, the trace ids, for a
        stream).
        """
        dfdas = getattr(self, "dfdas", None)
        if stream is None and dfdas is None and getattr(self, "mseed_stream", None):
            stream = "mseed"
        if stream is not None:
            traces = self._stream_traces(stream)
            if traces is None:
                return None
        elif dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None
        if channels is None:
            pool = traces if stream is not None else list(dfdas.columns)
            picks = np.unique(np.linspace(0, len(pool) - 1, max(1, min(int(n_channels), len(pool))))
                              .round().astype(int))
            sources = [(None, pool[i]) for i in picks] if stream is not None else \
                      [(pool[i], None) for i in picks]
        else:
            sources = [(ch, traces if stream is not None else None) for ch in np.atleast_1d(channels)]
        records = [self._spectrogram_record(ch, src) for ch, src in sources]

        freqmin, freqmax, fmin, fmax = self._spectrogram_band(
            band, min(r[1] for r in records), freqmin, freqmax, fmin, fmax)
        data, labels, used = [], [], []
        for x, fs, start, channel, trace_id, unit in records:
            if freqmin or freqmax:
                x = _correlation.condition(x, fs, freqmin, freqmax)
            data.append(x)
            km = self._channel_km(channel) if channel is not None else None
            label = f"channel {channel}" if channel is not None else ""
            label += f", {km:.3f} km" if km is not None else ""
            if trace_id is not None:
                label = f"{trace_id}" + (f" ({label})" if label else "")
            labels.append(label)
            used.append(channel)
        trace_ids = [r[4] for r in records]

        event = event or self.event or "spectrogram"
        if title is None:
            title = f"{event}  {len(records)} channels{_band_text(freqmin, freqmax)}"
        if filename is None:
            folder = self.path_params.get("figures_path") or "./"
            kind = "_mseed" if stream is not None else ""
            if all(c is not None for c in used):
                name = f"ch{used[0]}-ch{used[-1]}" if len(used) > 1 else f"ch{used[0]}"
            else:
                name = f"{trace_ids[0]}-{trace_ids[-1]}" if len(used) > 1 else str(trace_ids[0])
            filename = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_spectrogram{kind}_{name}")
        fig, results = _spectrogram.plot_spectrograms(
            data, [r[1] for r in records], labels=labels, starts=[r[2] for r in records],
            segment_s=segment_s, overlap=overlap, window=window, fmin=fmin, fmax=fmax,
            log_frequency=log_frequency, vmin=vmin, vmax=vmax, common_scale=common_scale,
            waveforms=waveforms, cmap=cmap, unit=records[0][5], title=title, filename=filename,
            show=show)
        self.channels_spectrogram = {"channels": used, "frequencies": [r[0] for r in results],
                                     "times": [r[1] for r in results], "psd": [r[2] for r in results]}
        if stream is not None:
            self.channels_spectrogram["traces"] = trace_ids
        logger.info(f"Spectrograms of {len(records)} channels saved to {filename}.png/.pdf")
        return fig

    def _channel_km(self, channel):
        """Distance of ``channel`` along the cable in km, or None when unknown."""
        dfdas = getattr(self, "dfdas", None)
        try:
            dx = dfdas.meta["dx"] if dfdas is not None else self.acquisition_params["dx"]
            return float(channel) * float(dx) / 1000
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

    def _spectrogram_record(self, channel, stream):
        """One record for the spectrogram plots: ``(x, fs, start, channel, trace_id, unit)``
        from ``self.dfdas`` or a stream (see ``plot_channel_spectrogram``), or None when
        there is no data."""
        dfdas = getattr(self, "dfdas", None)
        if stream is None and dfdas is None and getattr(self, "mseed_stream", None):
            stream = "mseed"
        trace_id = None
        if stream is None:
            if dfdas is None:
                logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
                return None
            fs = 1.0 / float(dfdas.meta["dt"])
            channel = self._loaded_channel(dfdas.columns[0] if channel is None else channel)
            x = dfdas[channel].to_numpy(dtype=np.float64)
            start = dfdas.index[0] if isinstance(dfdas.index, pd.DatetimeIndex) else None
            integer = False
        else:
            picked = self._stream_trace(stream, channel)
            if picked is None:
                return None
            tr, channel = picked
            trace_id = tr.id
            fs = float(tr.stats.sampling_rate)
            x = np.asarray(tr.data, dtype=np.float64)
            integer = np.issubdtype(np.asarray(tr.data).dtype, np.integer)
            start = getattr(tr.stats, "starttime", None)
            if start is not None:
                start = pd.Timestamp(getattr(start, "datetime", start))
                if start.tzinfo is not None:
                    start = start.tz_convert("UTC").tz_localize(None)
        if not np.isfinite(x).all():
            raise ValueError(f"channel {channel} has NaN or inf samples")
        return x, fs, start, channel, trace_id, self._data_unit(integer)

    def _data_unit(self, integer=False):
        """The unit of the samples: "counts" for integer data, "normalized" after
        normalization, else ``dfdas.meta["unit"]`` ("" when unknown)."""
        if integer:
            return "counts"
        meta = getattr(getattr(self, "dfdas", None), "meta", None) or {}
        return "normalized" if meta.get("normalization") else str(meta.get("unit") or "").strip()

    def _spectrogram_band(self, band, fs, freqmin, freqmax, fmin, fmax):
        """Fill freqmin/freqmax/fmin/fmax from ``exec_params["spectrogram_freq_params"][band]``
        where they are not given."""
        if band is None:
            return freqmin, freqmax, fmin, fmax
        bands = self.exec_params.get("spectrogram_freq_params") or {}
        if band not in bands:
            logger.warning(f"Band {band!r} is not in exec_params['spectrogram_freq_params']: "
                           "no band-pass.")
            return freqmin, freqmax, fmin, fmax
        lo = bands[band].get("fmin")
        hi = bands[band].get("fmax")
        hi = fs / 2 if hi in (None, "nyquist") else min(float(hi), fs / 2)
        freqmin = lo if freqmin is None else freqmin
        freqmax = (hi if hi < fs / 2 else None) if freqmax is None else freqmax
        fmin = lo if fmin is None else fmin
        fmax = hi if fmax is None else fmax
        return freqmin, freqmax, fmin, fmax

    def _trace_channel(self, tr):
        """The DAS channel of a trace made by ``dfdas_to_mseed``: ``stats.distance`` over
        the channel spacing, or the numeric station code over ``acquisition_params["dx"]``;
        None when neither is available."""
        stats = tr.stats
        dfdas = getattr(self, "dfdas", None)
        ap = getattr(self, "acquisition_params", None) or {}
        distance = getattr(stats, "distance", None)
        dx = (getattr(dfdas, "meta", None) or {}).get("dx") or ap.get("dx")
        if distance is not None and dx:
            return int(round(float(distance) / float(dx)))
        code = getattr(stats, "decoded_station", None) or getattr(stats, "station", None)
        if code is not None and str(code).isdigit() and ap.get("dx"):
            return int(round(int(code) / float(ap["dx"])))
        return None

    def _stream_traces(self, stream):
        """The traces of ``stream``: ``"mseed"`` (``self.mseed_stream``), a Stream, a Trace
        or a MiniSEED file. None, with a warning, when the processor has no stream."""
        if isinstance(stream, str) and stream == "mseed":
            stream = getattr(self, "mseed_stream", None)
            if stream is None or len(stream) == 0:
                logger.warning("No MiniSEED stream in self.mseed_stream. Run dfdas_to_mseed() first.")
                return None
        elif isinstance(stream, (str, os.PathLike)):
            stream = read(os.fspath(stream))
        traces = [stream] if hasattr(stream, "stats") else list(stream)
        if not traces:
            raise ValueError("the stream has no traces")
        return traces

    def _stream_trace(self, stream, channel=None):
        """The trace of ``channel`` in ``stream`` (see ``plot_channel_spectrogram``), with
        its channel number: ``(trace, channel)``, or None when there is no stream."""
        traces = self._stream_traces(stream)
        if traces is None:
            return None
        channels = [self._trace_channel(tr) for tr in traces]
        if channel is None:
            return traces[0], channels[0]
        known = [(c, tr) for c, tr in zip(channels, traces) if c is not None]
        if not known:
            raise ValueError(f"cannot tell which trace holds channel {channel}: the traces have "
                             "no stats.distance or numeric station code, or the channel spacing "
                             "(acquisition_params['dx']) is unknown")
        nearest, tr = min(known, key=lambda item: abs(item[0] - float(channel)))
        if nearest != channel:
            logger.warning(f"Channel {channel} is not in the stream: using the nearest, {nearest}.")
        return tr, nearest

    def _envelope_image(self, data, cmap, vmin, vmax, log):
        """What both envelope plots draw: ``(values, extent, start, cmap, norm)``, with the
        colour settings filled in (see ``plot_hilbert_envelope``); start is the time of the
        first sample (a Timestamp) or ``meta["time"]``."""
        from matplotlib.colors import LogNorm, Normalize

        dfdas = getattr(self, "dfdas", None)
        if isinstance(data, pd.DataFrame):
            attrs, channels, index = data.attrs, np.asarray(data.columns, dtype=float), data.index
        else:
            attrs, channels, index = {}, np.asarray(dfdas.columns, dtype=float), dfdas.index
        values = np.asarray(data, dtype=float)
        meta = dfdas.meta if dfdas is not None else {}
        ep = self.exec_params or {}
        cmap = cmap or attrs.get("cmap") or ep.get("envelope_cmap") or "Greys"
        vmin = next(v for v in (vmin, attrs.get("vmin"), ep.get("envelope_vmin"), 0.7) if v is not None)
        vmax = next(v for v in (vmax, attrs.get("vmax"), ep.get("envelope_vmax"), 2.0) if v is not None)

        dx = float(meta.get("dx", 1.0))
        dt = float(meta["dt"]) if "dt" in meta else (
            (index[1] - index[0]).total_seconds() if isinstance(index, pd.DatetimeIndex) else 1.0)
        km = channels * dx / 1000
        half = (km[1] - km[0]) / 2 if km.size > 1 else 0.5
        extent = [km[0] - half, km[-1] + half, 0, values.shape[0] * dt]
        start = index[0] if isinstance(index, pd.DatetimeIndex) else meta.get("time")
        return values, extent, start, cmap, (LogNorm if log else Normalize)(vmin=vmin, vmax=vmax)

    def _envelope_filename(self, filename, prefix, event, suffix):
        if filename is None:
            folder = os.path.join(self.path_params.get("figures_path") or "./", "Envelopes")
            filename = os.path.join(folder, f"{prefix}_{str(event).replace(' ', '_')}{suffix}")
        return filename

    def plot_hilbert_envelope(self, data=None, filename=None, title=None, cmap=None, vmin=None,
                              vmax=None, log=True, event=None, suffix="", show=True):
        """Image of the envelope (from ``calculate_hilbert_envelope``): distance along
        the cable against time from the start of the record.

        Args:
            data: The envelope DataFrame (default: ``self.hilbert_envelope``), or an
                array of samples x channels matching ``self.dfdas``.
            filename: Output path without extension (default
                ``<figures_path>/Envelopes/env_<event><suffix>``); PNG and PDF.
            title: Default: the event and the start time.
            cmap, vmin, vmax: Colours (default: the settings given to
                ``calculate_hilbert_envelope``, then ``exec_params["envelope_cmap"]``,
                ``["envelope_vmin"]``, ``["envelope_vmax"]``, then ``"Greys"``, 0.7, 2).
            log: Logarithmic colour scale.
            event, suffix: For the default file name and title.
            show: Call ``plt.show()``.

        Returns the figure, or None when there is no envelope.
        """
        data = self.hilbert_envelope if data is None else data
        if data is None:
            logger.warning("No envelope to plot: run calculate_hilbert_envelope().")
            return None
        values, extent, start, cmap, norm = self._envelope_image(data, cmap, vmin, vmax, log)

        fig, ax = plt.subplots(figsize=(5, 7))
        ax.imshow(values, aspect="auto", extent=extent, origin="lower", norm=norm,
                  cmap=cmap, interpolation="nearest")
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Time (s)")
        event = event or self.event or "envelope"
        if title is None:
            title = f"{event}{suffix}\nStart time: {start}"
        ax.set_title(title)
        fig.tight_layout()
        filename = self._envelope_filename(filename, "env", event, suffix)
        _correlation._save(fig, filename, ("png", "pdf"), show)
        logger.info(f"Envelope plot saved as {filename}.png/.pdf")
        return fig

    def plot_whale_envelope(self, data=None, result=None, filename=None, title=None, cmap=None,
                            vmin=None, vmax=None, log=True, mark_channel=True, event=None,
                            suffix="", show=True):
        """The envelope image beside the spectrogram of the whale-detection channel, on
        the same time axis, with the detections as dashed red lines across both.

        Run ``calculate_hilbert_envelope`` and ``detect_whales`` first (in either order).
        The spectrogram is the one of the detection figure: the channel ``detect_whales``
        plotted (the one with the most detections), with its ``spectrogram`` settings.
        The detection times are placed by their absolute time, so the stream and the
        envelope may start at different times. With one detection channel (``"single"`` or
        ``"auto"`` mode) the detections are lines across both panels; with several
        (``"all"``) each is a short red mark on its own channel in the envelope, which shows
        the moveout of a call along the cable, and the spectrogram has the lines of its own
        channel only.

        Args:
            data: The envelope (default ``self.hilbert_envelope``; see
                ``plot_hilbert_envelope``).
            result: A WhaleResult (default ``self.whale_result``).
            filename: Output path without extension (default
                ``<figures_path>/Envelopes/env_whales_<event><suffix>``); PNG and PDF.
            title: Default: the event and the start time.
            cmap, vmin, vmax, log: Envelope colours, as in ``plot_hilbert_envelope``.
            mark_channel: Draw the spectrogram channel on the envelope as a dotted line
                (when its distance is known).
            event, suffix: For the default file name and title.
            show: Call ``plt.show()``.

        The envelope has no colour bar: it is a ratio to each channel's median, shown
        between ``vmin`` and ``vmax``. The spectrogram's colour bar is the magnitude in dB
        re 1 data unit (``dfdas.meta["unit"]``, or counts for an integer stream).

        Returns the figure, or None when the envelope or the detection result is missing.
        """
        data = self.hilbert_envelope if data is None else data
        result = getattr(self, "whale_result", None) if result is None else result
        if data is None:
            logger.warning("No envelope to plot: run calculate_hilbert_envelope().")
            return None
        if result is None or not result.processed:
            logger.warning("No whale detections to plot: run detect_whales().")
            return None
        values, extent, start, cmap, norm = self._envelope_image(data, cmap, vmin, vmax, log)
        duration = extent[3]
        start = pd.Timestamp(start) if start is not None else None

        def offset(time):
            """Seconds from the start of the envelope to ``time`` (0 when unknown)."""
            if start is None or time is None:
                return 0.0
            time = pd.Timestamp(time)
            if time.tzinfo is not None:
                time = time.tz_convert("UTC").tz_localize(None)
            return (time - start).total_seconds()

        proc = _whale._choose_plot_result(result.processed)
        spec = result.spectrogram or _whale.SpectrogramParams()
        t_edges, f_edges, sxx_db, s_min, s_max, _ = _whale.detection_spectrogram(proc, spec)
        t_edges = t_edges + offset(proc.get("start_time"))
        def when(d):
            return offset(d["datetime"]) if d.get("datetime") is not None else d["time_s"]
        times = [when(d) for d in result.detections]
        own = [when(d) for d in result.detections if d.get("channel_idx", proc["idx"]) == proc["idx"]]
        several = len(result.processed) > 1
        if several:     # each detection on its own channel: (km, time)
            km_of = {q["idx"]: self._channel_km(q["channel"]) for q in result.processed
                     if q.get("channel") is not None}
            marks = [(km_of[d["channel_idx"]], when(d)) for d in result.detections
                     if km_of.get(d.get("channel_idx")) is not None]

        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8, 7), sharey=True,
                                       gridspec_kw={"width_ratios": [1, 0.6], "wspace": 0.05})
        ax0.imshow(values, aspect="auto", extent=extent, origin="lower", norm=norm,
                   cmap=cmap, interpolation="nearest")
        mesh = ax1.pcolormesh(f_edges, t_edges, sxx_db.T, shading="flat", cmap=spec.cmap,
                              vmin=s_min, vmax=s_max)
        if several:
            if marks:
                width = abs(extent[1] - extent[0]) / max(values.shape[1], 1)
                ax0.errorbar([m[0] for m in marks], [m[1] for m in marks], xerr=width / 2, fmt="none",
                             ecolor="red", elinewidth=2, label="Detections")
        else:
            for i, t in enumerate(times):
                ax0.axhline(t, color="red", ls="--", lw=1, alpha=0.8,
                            label="Detections" if i == 0 else None)
        for t in own:
            ax1.axhline(t, color="red", ls="--", lw=1, alpha=0.8)
        km = self._channel_km(proc["channel"]) if proc.get("channel") is not None else None
        if mark_channel and km is not None:
            ax0.axvline(km, color="tab:blue", ls=":", lw=1.2,
                        label=f"Spectrogram channel ({proc['channel']})")
        if ax0.get_legend_handles_labels()[0]:
            ax0.legend(loc="upper right", fontsize="small")
        ax0.set_xlim(extent[0], extent[1])
        ax0.set_ylim(0, duration)
        ax0.set_xlabel("Distance (km)")
        ax0.set_ylabel("Time (s)")
        ax0.set_title("Envelope")
        ax1.set_xlim(spec.fmax, spec.fmin)          # frequency decreasing to the right
        ax1.set_xlabel("Frequency (Hz)")
        ax1.set_title(f"Spectrogram, channel {proc.get('channel', proc['label'])}")
        ax1.tick_params(axis="y", left=True, right=True, labelleft=False, labelright=True)
        unit = proc.get("unit", self._data_unit())
        label = {"": "Amplitude (dB)", "normalized": "Amplitude (dB, normalized data)"}.get(
            unit, f"Amplitude (dB re 1 {unit})")
        bar = ax1.inset_axes([0, -0.16, 1, 0.03])      # below the axis: both panels keep one height
        fig.colorbar(mesh, cax=bar, orientation="horizontal", label=label)
        event = event or self.event or "envelope"
        if title is None:
            title = f"{event}{suffix}: {len(times)} whale detection(s)\nStart time: {start}"
        fig.suptitle(title)
        filename = self._envelope_filename(filename, "env_whales", event, suffix)
        _correlation._save(fig, filename, ("png", "pdf"), show)
        logger.info(f"Envelope and whale detections plot saved as {filename}.png/.pdf")
        return fig

    def plot_seismic_2d(self, channel_step=1, start_offset_km=30.8,
                        end_offset_km=50.0, dx_meters=12.5, max_time_s=45.0,
                        station=None, event=None, suffix="", **kwargs):
        """
        2D version of seismic plot using imshow.
        """

        if self.dfdas is None:
            logger.warning("No data in memory to plot.")
            return

        event = event or self.event
        logger.info(f"»»» Generating 2D Record Section for {event}...")

        data = self.dfdas.to_numpy()
        dt = self.dfdas.meta['dt']
        fs = 1.0 / dt
        window_start_utc = UTCDateTime(self.dfdas.meta['time'])
        time_axis = (self.dfdas.index - self.dfdas.index[0]).total_seconds()
        
        dx_native = self.dfdas.meta.get('dx', 1.0213)
        absolute_offsets_km = (self.dfdas.columns.to_numpy() * dx_native) / 1000.0

        spatial_mask = (absolute_offsets_km >= start_offset_km) & (absolute_offsets_km <= end_offset_km)
        sub_data = data[:, spatial_mask]
        offsets_km = absolute_offsets_km[spatial_mask]

        if sub_data.shape[1] == 0:
            logger.error(f"ERROR: no channels in range {start_offset_km}-{end_offset_km} km.")
            logger.info(f"Available range: {absolute_offsets_km.min():.2f} - {absolute_offsets_km.max():.2f} km")
            return

        time_mask = time_axis <= max_time_s
        sub_data = sub_data[time_mask, :]
        plot_time = time_axis[time_mask]
        logger.info(f"-> Data: {sub_data.shape[1]} channels, {sub_data.shape[0]} time samples")

        lowcut, highcut = 0.5, 20.0
        nyq = 0.5 * fs
        if highcut >= nyq:
            highcut = nyq * 0.95
        b, a = sps.butter(4, [lowcut/nyq, highcut/nyq], btype='band')
        sub_data = sps.filtfilt(b, a, sub_data, axis=0)

        for i in range(sub_data.shape[1]):
            std_i = np.std(sub_data[:, i])
            if std_i > 0:
                sub_data[:, i] = sub_data[:, i] / std_i
        sub_data = np.clip(sub_data, -2.5, 2.5)

        fig, ax = plt.subplots(figsize=(14, 8))
        extent = [offsets_km[0], offsets_km[-1], plot_time[-1], plot_time[0]]
        im = ax.imshow(sub_data, aspect='auto', extent=extent,     # samples down, channels across
                       cmap='seismic', interpolation='bilinear', vmin=-1.5, vmax=1.5)

        ref_station = station or (list(self.station_coordinates.keys())[0] if self.station_coordinates else None)
        if ref_station is not None:
            try:
                rec_lat = self.station_coordinates[ref_station]["latitude"]
                rec_lon = self.station_coordinates[ref_station]["longitude"]
                arrivals_p, arrivals_s = get_travel_times(event, self.get_current_params(), rec_lat, rec_lon)
                src = self.sources.get(event, {})
                origin_time = UTCDateTime(src.get("start_time"))
                eq = get_earthquake(src) or {}
                p_rel = (origin_time + arrivals_p[0].time) - window_start_utc if arrivals_p else None
                s_rel = (origin_time + arrivals_s[0].time) - window_start_utc if arrivals_s else None
                epi_dist_km = degrees2kilometers(locations2degrees(
                    eq.get("latitude"), eq.get("longitude"), rec_lat, rec_lon))
                t_rel = (origin_time + epi_dist_km / 1.5) - window_start_utc

                for label, t_val, color in [("P", p_rel, 'red'), ("S", s_rel, 'blue'), ("T", t_rel, 'green')]:
                    if t_val is not None and plot_time.min() <= t_val <= plot_time.max():
                        ax.axhline(t_val, color=color, linestyle='--', linewidth=1.5, alpha=0.7)
                        ax.text(start_offset_km + 0.2, t_val, label, color=color,
                                fontsize=12, fontweight='bold', va='center', ha='left')
                        ax.text(end_offset_km - 0.2, t_val, label, color=color,
                                fontsize=12, fontweight='bold', va='center', ha='right')
            except Exception as e:
                logger.error(f"Unable to calculate theoretical phases: {e}")

        ax.set_xlabel("Offset [km]", fontsize=12, fontweight='bold')
        ax.set_ylabel("Time [s]", fontsize=12, fontweight='bold')
        ax.set_title(f"{event} - Band-passed 0.5-20 Hz", fontsize=14, pad=15)
        ax.grid(True, linestyle=':', alpha=0.3)
        cbar = plt.colorbar(im, ax=ax, label='Normalized Amplitude')
        cbar.ax.tick_params(labelsize=10)

        pp = self.path_params
        save_path = os.path.join(pp.get("figures_path", "./"), "Seismic_Plots")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        event_safe = event.replace(" ", "_")
        filename = os.path.join(save_path, f"{event_safe}{suffix}_record_section_2d.png")
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"2D plot saved to: {filename}")
        plt.show()
        plt.close(fig)

    def plot_seismic_zoom(self, start_offset_km=30.8, end_offset_km=50.0,
                          t_min=5, t_max=30, event=None, suffix="", **kwargs):
        """
        Zoomed version of the seismic plot to view P and S arrivals.
        """

        if self.dfdas is None:
            logger.warning("No data in memory to plot.")
            return

        event = event or self.event
        logger.info(f"»»» Generating ZOOM Record Section for {event}...")

        data = self.dfdas.to_numpy()
        dt = self.dfdas.meta['dt']
        fs = 1.0 / dt
        time_axis = (self.dfdas.index - self.dfdas.index[0]).total_seconds()
        
        dx_native = self.dfdas.meta.get('dx', 1.0213)
        absolute_offsets_km = (self.dfdas.columns.to_numpy() * dx_native) / 1000.0

        spatial_mask = (absolute_offsets_km >= start_offset_km) & (absolute_offsets_km <= end_offset_km)
        sub_data = data[:, spatial_mask]
        offsets_km = absolute_offsets_km[spatial_mask]

        time_mask = (time_axis >= t_min) & (time_axis <= t_max)
        sub_data = sub_data[time_mask, :]
        plot_time = time_axis[time_mask]

        lowcut, highcut = 0.5, 20.0
        nyq = 0.5 * fs
        b, a = sps.butter(4, [lowcut/nyq, highcut/nyq], btype='band')
        sub_data = sps.filtfilt(b, a, sub_data, axis=0)

        for i in range(sub_data.shape[1]):
            std_i = np.std(sub_data[:, i])
            if std_i > 0:
                sub_data[:, i] = sub_data[:, i] / std_i
        sub_data = np.clip(sub_data, -2.5, 2.5)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        extent = [offsets_km[0], offsets_km[-1], plot_time[-1], plot_time[0]]
        ax1.imshow(sub_data, aspect='auto', extent=extent,         # samples down, channels across
                         cmap='seismic', interpolation='bilinear', vmin=-1.5, vmax=1.5)
        ax1.set_xlabel("Offset [km]", fontsize=12)
        ax1.set_ylabel("Time [s]", fontsize=12)
        ax1.set_title(f"{event} - Zoom P/S arrivals", fontsize=14)
        ax1.grid(True, linestyle=':', alpha=0.3)

        mean_trace = np.mean(sub_data, axis=1)
        ax2.plot(mean_trace, plot_time, color='black', linewidth=1.5)
        ax2.set_xlabel("Mean Amplitude", fontsize=12)
        ax2.set_ylabel("Time [s]", fontsize=12)
        ax2.set_title("Stacked Trace", fontsize=14)
        ax2.grid(True, linestyle=':', alpha=0.3)
        ax2.set_ylim(plot_time[-1], plot_time[0])      # time down, as in the image
        
        # Linee teoriche
        window_start_utc = UTCDateTime(self.dfdas.meta['time'])
        ref_station = list(self.station_coordinates.keys())[0] if self.station_coordinates else None
        if ref_station is not None:
            try:
                rec_lat = self.station_coordinates[ref_station]["latitude"]
                rec_lon = self.station_coordinates[ref_station]["longitude"]
                src = self.sources.get(event, {})
                origin_time = UTCDateTime(src.get("start_time"))
                arrivals_p, arrivals_s = get_travel_times(event, self.get_current_params(), rec_lat, rec_lon)
                
                if arrivals_p:
                    p_rel = (origin_time + arrivals_p[0].time) - window_start_utc
                    ax1.axhline(y=p_rel, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
                    ax2.axhline(y=p_rel, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
                    ax2.text(0.1, p_rel, 'P', color='red', fontweight='bold')
                if arrivals_s:
                    s_rel = (origin_time + arrivals_s[0].time) - window_start_utc
                    ax1.axhline(y=s_rel, color='blue', linestyle='--', linewidth=1.5, alpha=0.7)
                    ax2.axhline(y=s_rel, color='blue', linestyle='--', linewidth=1.5, alpha=0.7)
                    ax2.text(0.1, s_rel, 'S', color='blue', fontweight='bold')
            except Exception as e:
                logger.error(f"Error computing phases: {e}")

        plt.tight_layout()
        pp = self.path_params
        save_path = os.path.join(pp.get("figures_path", "./"), "Seismic_Plots")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        filename = os.path.join(save_path, f"{event}_record_section_zoom.png")
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"Zoom plot saved to: {filename}")
        plt.show()
        plt.close(fig)

    # ------------------------------------------------------------------
    # Seismic section plots
    # ------------------------------------------------------------------
    def _reference_station(self, station):
        """The station to compute phase arrivals for: ``station``, else the first configured."""
        return station or (list(self.station_coordinates.keys())[0] if self.station_coordinates else None)

    def _save_seismic_figure(self, fig, file_name, message):
        """Save ``fig`` as ``<figures_path>/Seismic_Plots/<file_name>`` (300 dpi), show and close it."""
        pp = self.path_params
        save_path = os.path.join(pp.get("figures_path", "./"), "Seismic_Plots")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        filename = os.path.join(save_path, file_name)
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"{message}{filename}")
        plt.show()
        plt.close(fig)

    def plot_seismic_section(self, channel_step=1, scale_factor=1.0, start_offset_km=30.8,
                              end_offset_km=None, dx_meters=12.5, max_time_s=45.0,
                              station=None, event=None, suffix="", use_agc=True,
                              agc_window_s=2.0, agc_clip=4.0, **kwargs):
        """
        Record section with wiggle traces, band-passed 0.5-20 Hz, with P/S/T phases.

        Traces are picked on a regular grid (``dx_meters``) between ``start_offset_km``
        and ``end_offset_km`` (default start + 21.5 km), cut at ``max_time_s``, and
        drawn with AGC (``use_agc``) or standard-deviation normalisation. Theoretical
        P, S and T arrivals are marked for ``station`` (default: the first configured
        station). The figure is saved to ``<figures_path>/Seismic_Plots/<event>_record_section<suffix>.png``.
        ``channel_step`` and ``**kwargs`` are accepted for compatibility and not used.
        """
        if self.dfdas is None:
            logger.warning("No data in memory to plot.")
            return

        event = event or self.event
        logger.info(f"»»» Generating Record Section for {event}...")

        win = _section_window(self.dfdas, 1.0213001907746815)

        if end_offset_km is None:
            end_offset_km = start_offset_km + 21.5

        logger.info(f"-> Diagnostics: dx={win.dx_native:.4f} m/channel | dt={win.dt:.5f}s (fs={win.fs:.1f}Hz) | "
              f"available channel coverage: {win.absolute_offsets_km.min():.2f} - {win.absolute_offsets_km.max():.2f} km | "
              f"data window: {win.time_axis.min():.1f} - {win.time_axis.max():.1f} s | "
              f"window start (UTC): {win.window_start_utc}")

        sub_data, offsets_km = _crop_offsets(win.data, win.absolute_offsets_km, start_offset_km, end_offset_km)

        if sub_data.shape[1] == 0:
            logger.error("ERROR: no channels in requested offset range.")
            return

        sub_data, plot_time = _crop_time(sub_data, win.time_axis, max_time_s)
        sub_data = _bandpass_columns(sub_data, win.fs)

        trace_spacing_km = dx_meters / 1000.0
        final_data_indices, final_offsets = _pick_traces(
            offsets_km, start_offset_km, end_offset_km, trace_spacing_km)
        final_data = sub_data[:, final_data_indices]
        logger.info(f"-> Plotting {final_data.shape[1]} traces (target spacing: {dx_meters} m).")

        fig, ax = plt.subplots(figsize=(15, 8.5))
        segments = _wiggle_segments(
            final_data, final_offsets, plot_time, win.fs,
            trace_spacing_km * 0.45 * scale_factor, use_agc, agc_window_s, agc_clip)
        if len(segments):
            ax.add_collection(LineCollection(segments, colors='#2c3e50',
                                             linewidths=0.4, alpha=0.8))

        self._draw_section_phases(ax, event, station, win.window_start_utc, plot_time,
                                  start_offset_km, end_offset_km)

        ax.set_xlim(start_offset_km, end_offset_km)
        ax.set_ylim(max_time_s, 0.0)
        ax.set_xlabel("Offset [km]", fontsize=10, labelpad=10)
        ax.set_ylabel("Time [s]", fontsize=10, labelpad=10)
        ax.set_title(f"{event} record section", fontsize=12, pad=15)
        ax.grid(True, linestyle=':', color='gainsboro', linewidth=0.5)
        ax.tick_params(top=True, bottom=True, left=True, right=True,
                       labeltop=True, labelbottom=True, labelleft=True, labelright=True, labelsize=9)
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')

        event_safe = event.replace(" ", "_")
        self._save_seismic_figure(fig, f"{event_safe}_record_section{suffix}.png", "Figure saved to: ")

    def _draw_section_phases(self, ax, event, station, window_start_utc, plot_time,
                             start_offset_km, end_offset_km):
        """Dashed P, S and T (hydroacoustic, 1.5 km/s) arrival lines with labels at both edges."""
        ref_station = self._reference_station(station)
        if ref_station is None:
            return
        try:
            rec_lat = self.station_coordinates[ref_station]["latitude"]
            rec_lon = self.station_coordinates[ref_station]["longitude"]
            arrivals_p, arrivals_s = get_travel_times(event, self.get_current_params(), rec_lat, rec_lon)
            src = self.sources.get(event, {})
            origin_time = UTCDateTime(src.get("start_time"))
            eq = get_earthquake(src) or {}
            p_rel = (origin_time + arrivals_p[0].time) - window_start_utc if arrivals_p else None
            s_rel = (origin_time + arrivals_s[0].time) - window_start_utc if arrivals_s else None
            epi_dist_km = degrees2kilometers(locations2degrees(
                eq.get("latitude"), eq.get("longitude"), rec_lat, rec_lon))
            t_rel = (origin_time + epi_dist_km / 1.5) - window_start_utc

            for label, t_val in [("P", p_rel), ("S", s_rel), ("T", t_rel)]:
                if t_val is not None and plot_time.min() <= t_val <= plot_time.max():
                    ax.axhline(t_val, color='crimson', linestyle='--', linewidth=0.7, alpha=0.7)
                    ax.text(start_offset_km - 0.3, t_val, label, color='crimson',
                            fontsize=10, fontweight='bold', va='center', ha='right')
                    ax.text(end_offset_km + 0.3, t_val, label, color='crimson',
                            fontsize=10, fontweight='bold', va='center', ha='left')
                else:
                    logger.warning(f"WARNING: phase {label} at t={t_val} is outside the plotted window "
                          f"({plot_time.min():.1f}-{plot_time.max():.1f}s).")
        except Exception as e:
            logger.error(f"Unable to calculate theoretical phases: {e}")

    def plot_seismic_enhanced(self, channel_step=8, scale_factor=15.0, 
                               start_offset_km=30.8, end_offset_km=50.0,
                               dx_meters=102.0, max_time_s=40.0,
                               station=None, event=None, suffix="", **kwargs):
        """
        Three-panel view of the loaded ``dfdas``: AGC-normalised wiggle plot, heatmap
        and stacked trace, with P, S and T arrivals, titled with the event name. The data
        is band-passed 0.5-20 Hz. Every ``channel_step``-th channel is used. For the cable
        section with TauP phase curves, land-station and stack panels, use
        ``plot_record_sections(agc=True, t_phase=True)``. The figure is saved to
        ``<figures_path>/Seismic_Plots/<event>_enhanced_section<suffix>.png``. ``dx_meters``
        and ``**kwargs`` are accepted for compatibility and not used.
        """

        if self.dfdas is None:
            logger.warning("No data in memory to plot.")
            return

        event = event or self.event
        logger.info(f"»»» Generating ENHANCED Record Section for {event}...")

        win = _section_window(self.dfdas, 1.0213)

        sub_data, offsets_km = _crop_offsets(win.data, win.absolute_offsets_km, start_offset_km, end_offset_km)

        if sub_data.shape[1] == 0:
            logger.error("ERROR: no channels in the requested range.")
            return

        sub_data, plot_time = _crop_time(sub_data, win.time_axis, max_time_s)
        sub_data = _bandpass_columns(sub_data, win.fs)   # 0.5-20 Hz

        # Spatial decimation
        step = max(1, channel_step)
        sub_data = sub_data[:, ::step]
        offsets_km = offsets_km[::step]

        _agc_normalise(sub_data, win.fs)

        # Create figure with 3 panels
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))

        # 1. Wiggle plot
        ax1 = axes[0]
        trace_spacing_km = offsets_km[1] - offsets_km[0] if len(offsets_km) > 1 else 0.1
        max_deflection = trace_spacing_km * 0.6 * scale_factor
        ax1.add_collection(LineCollection(
            _enhanced_segments(sub_data, offsets_km, plot_time, max_deflection),
            colors='k', linewidths=0.3, alpha=0.7))

        ax1.set_ylabel("Time [s]")
        ax1.set_xlim(start_offset_km, end_offset_km)
        ax1.set_ylim(max_time_s, 0)
        ax1.set_title("Wiggle Plot (AGC normalized)")
        ax1.grid(True, alpha=0.2)

        # 2. Heatmap 2D: samples down (rows), channels across (columns)
        ax2 = axes[1]
        extent = [offsets_km[0], offsets_km[-1], plot_time[-1], plot_time[0]]
        im = ax2.imshow(sub_data, aspect='auto', extent=extent,
                        cmap='seismic', interpolation='bilinear',
                        vmin=-1.5, vmax=1.5)
        ax2.set_ylabel("Time [s]")
        ax2.set_xlabel("Offset [km]")
        ax2.set_title("Heatmap (AGC normalized)")
        plt.colorbar(im, ax=ax2, label='Normalized Amplitude')

        # 3. Stacked trace with phases
        ax3 = axes[2]
        stack = np.mean(sub_data, axis=1)
        ax3.plot(stack, plot_time, 'k-', linewidth=1.5)
        ax3.set_xlabel("Stacked Amplitude")
        ax3.set_ylabel("Time [s]")
        ax3.set_title("Stacked Trace")
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(max_time_s, 0)

        self._draw_enhanced_phases(ax1, ax2, ax3, event, station, win.window_start_utc, max_time_s)

        plt.suptitle(f"{event}", fontsize=14, fontweight='bold')
        plt.tight_layout()

        self._save_seismic_figure(fig, f"{event}_enhanced_section{suffix}.png", "Enhanced plot saved to: ")

    def _draw_enhanced_phases(self, ax1, ax2, ax3, event, station, window_start_utc, max_time_s):
        """P (red), S (blue) and T (green) lines across the three panels, labelled on the stack."""
        def mark(t_rel, color, linewidth, alpha, label):
            for axis in (ax1, ax2, ax3):
                axis.axhline(y=t_rel, color=color, linestyle='--', linewidth=linewidth, alpha=alpha)
            ax3.text(0.1, t_rel, label, color=color, fontweight='bold')

        ref_station = self._reference_station(station)
        if ref_station is None:
            return
        try:
            rec_lat = self.station_coordinates[ref_station]["latitude"]
            rec_lon = self.station_coordinates[ref_station]["longitude"]
            src = self.sources.get(event, {})
            origin_time = UTCDateTime(src.get("start_time"))
            eq = get_earthquake(src) or {}
            arrivals_p, arrivals_s = get_travel_times(event, self.get_current_params(), rec_lat, rec_lon)

            if arrivals_p:
                p_abs = origin_time + arrivals_p[0].time
                p_rel = p_abs - window_start_utc
                mark(p_rel, 'red', 1.5, 0.7, 'P')
            if arrivals_s:
                s_abs = origin_time + arrivals_s[0].time
                s_rel = s_abs - window_start_utc
                mark(s_rel, 'blue', 1.5, 0.7, 'S')
            # T-phase
            epi_dist_km = degrees2kilometers(locations2degrees(
                eq.get("latitude"), eq.get("longitude"), rec_lat, rec_lon))
            t_abs = origin_time + epi_dist_km / 1.5
            t_rel = t_abs - window_start_utc
            if 0 <= t_rel <= max_time_s:
                mark(t_rel, 'green', 1.0, 0.5, 'T')
        except Exception as e:
            logger.error(f"Error computing phases: {e}")

    # ------------------------------------------------------------------
    # Record section: the public method, then one helper per step
    # ------------------------------------------------------------------
    _RECORD_PHASES = ('p', 'sP', 's', 'P', 'PP', 'S', 'SS', 'SKS')

    def plot_record_sections(self, dataset=None, event=None, suffix="", agc=False,
                             agc_window_s=2.0, t_phase=False, freqmin=None, freqmax=None):
        """Plot a vertical record section of the DAS cable for ``event``.

        The cable traces are drawn as a section with theoretical phase curves.
        Depending on ``exec_params`` it adds land-station traces
        (``plot_land_station``, from MiniSEED or an EIDA download) and/or stacks
        of cable traces (``plot_stack``) in side panels; ``plot_section_colour``
        fills the section. Other keys read: ``station``, ``land_station`` (optional:
        without it the time window starts window_in before the first P at the cable
        station ``station``, and there is no land-station panel), ``verbose`` (exec_params), ``figures_path``, ``MSEED_path``,
        ``mseed_land_stations`` (path_params) and
        ``land_station_min_freq``/``land_station_max_freq`` (freq_params). The event
        entry in ``sources`` needs an ``earthquake`` dict (latitude, longitude, depth,
        magnitude), start_time, end_time and window_in.

        Args:
            dataset: Stream to plot, or a dfdas DataFrame to convert. When None the
                     processor's loaded stream (or dfdas) is used.
            event: Key of the event in ``self.sources``.
            suffix: Appended to the output file name.
            agc: Normalise each cable trace by its running RMS (automatic gain control,
                 clipped to +-3), as in ``plot_seismic_enhanced``. Weak arrivals far
                 along the cable then show as clearly as strong ones. The traces are
                 copied first, so the processor's stream keeps its amplitudes.
            agc_window_s: Length of the AGC window, in seconds.
            t_phase: Also draw the hydroacoustic T phase (1.5 km/s from the epicentre).
            freqmin, freqmax: Band-pass of the cable data. By default 0.5-30 Hz for a
                 local earthquake and 0.01-0.1 Hz otherwise.

        Writes ``<figures_path>/<event>_record-section[_suffix]<STA-CHA...>.eps/.pdf``
        runs ``./plot_GMTmap.sh`` for the GMT map and, unless ``exec_params["plot_map"]``
        is False, draws the cartopy location map
        ``<figures_path>/<event>_map[_suffix].pdf/.png`` (see ``_plot_event_map``).
        Note that the cable stream is band-pass filtered in place.
        """
        ep, pp, fp = self.exec_params, self.path_params, self.freq_params
        station_coordinates = self.station_coordinates

        event_info = self.sources.get(event, {})
        earthquake = get_earthquake(event_info)
        if earthquake is None:
            raise ValueError(f"{event}: plot_record_sections needs an event with an 'earthquake' dict.")
        cable_station = ep["station"]

        logger.info("Plotting record section.")
        gmt_result = self._run_gmt_map(event, earthquake)

        filename = f'{pp.get("figures_path")}/{event}_record-section{f"_{suffix}" if suffix else ""}'

        local = self._is_local_event(earthquake, cable_station)

        if ep.get("verbose"):
            self._log_gmt_result(gmt_result)

        # Land station and source geometry. The land station is optional: without it (or
        # without its coordinates) the window and the phase list come from the cable station.
        source_latitude = earthquake.get("latitude")
        source_longitude = earthquake.get("longitude")
        source_depth = earthquake.get("depth")
        land_station = ep.get("land_station")
        if land_station is not None and land_station not in station_coordinates:
            logger.warning(f"Land station {land_station} has no coordinates in station_coordinates.")
            land_station = None
        plot_land = bool(ep.get("plot_land_station"))
        if plot_land and land_station is None:
            logger.warning("plot_land_station is on but there is no land station "
                           "(exec_params['land_station']): the land-station panel is skipped.")
            plot_land = False
        receiver = land_station if land_station is not None else cable_station
        station_lat = station_coordinates.get(receiver, {}).get("latitude")
        station_lon = station_coordinates.get(receiver, {}).get("longitude")

        # Bandpass of the cable data depends on distance, unless given
        if local:
            max_freq = 30
            min_freq = .5
        else:
            max_freq = .1
            min_freq = 0.01
        if freqmin is not None:
            min_freq = freqmin
        if freqmax is not None:
            max_freq = freqmax

        # One figure, sized for the number of side panels
        if ep.get("plot_stack"):
            figsize = (40, 8)
            gs = GridSpec(1, 5, width_ratios=[9, .7, .7, .7, .7])
        elif plot_land:
            figsize = (40, 8)
            gs = GridSpec(1, 4, width_ratios=[9, .7, .7, .7])
        else:
            figsize = (30, 8)
            gs = GridSpec(1, 1)
        fig = plt.figure(figsize=figsize, dpi=1200)     # this figure only, not rcParams

        i91 = TauPyModel(model="iasp91")
        logger.info("Calculating travel times.")
        logger.info(f'source_depth: {source_depth}\n'
                     f'source latitude: {source_latitude}\n'
                     f'source longitude: {source_longitude}\n'
                     f'receiver: {receiver}\n'
                     f'latitude: {station_lat}\n'
                     f'longitude: {station_lon}\n'
                     f'phase: {self._RECORD_PHASES}')
        arrivals_p = i91.get_travel_times_geo(
            source_depth_in_km=source_depth, receiver_latitude_in_deg=station_lat,
            receiver_longitude_in_deg=station_lon, source_latitude_in_deg=source_latitude,
            source_longitude_in_deg=source_longitude,
            phase_list=self._RECORD_PHASES, ray_param_tol=0.1)
        logger.info(f'Arrivals: {arrivals_p}')

        # Time window: from window_in before the first P to the event duration
        window_in = event_info.get("window_in") or 0
        time_delta = window_in + (
            UTCDateTime(event_info["end_time"]) - UTCDateTime(event_info["start_time"]))
        pdiff_time = UTCDateTime(event_info.get("start_time")) + arrivals_p[0].time
        start_trim_time = pdiff_time - datetime.timedelta(seconds=window_in)
        end_trim_time = start_trim_time + datetime.timedelta(seconds=time_delta)

        date_format = DateFormatter("%d-%m-%Y %H:%M:%S")

        self._shift_arrivals_to_window(arrivals_p, event_info)

        # Cable data
        st = self._record_section_stream(dataset, event)
        if st is None:
            logger.warning("No Stream available for plotting.")
            self._plot_event_map(event, earthquake, suffix=suffix)
            return

        st.filter("bandpass", freqmin=min_freq, freqmax=max_freq, corners=4, zerophase=True)
        st_every_other = self._decimate_for_section(st, local)
        self._plot_event_map(event, earthquake, st_every_other, suffix=suffix)
        if agc:
            st_every_other = Stream(traces=[tr.copy() for tr in st_every_other])
            for tr in st_every_other:
                tr.data = _agc_trace(tr.data, tr.stats.sampling_rate, agc_window_s)

        # Side panels: land station and/or cable stacks

        st_event = []
        ylim = None
        ylim_stack = None

        if plot_land:
            st_event = self._load_land_station(
            event, land_station, start_trim_time, end_trim_time)
            ylim = self._condition_land_station(st_event, fp)
            ylim_stack = self._add_das_stacks(st_event, st_every_other)

        ax1 = None
        if len(st_event) > 0:
            ax1, ax2, panel_names = self._draw_trace_panels(
                fig, gs, st_event, date_format, time_delta, ylim, ylim_stack)
            filename += panel_names
            if ylim_stack is not None and (ylim is None or not plot_land):
                ylim = ylim_stack
            self._label_phases_on_panel(ax2[0], arrivals_p, start_trim_time, time_delta, local, ylim)

        # Main panel: the cable section with phase curves
        ax0 = fig.add_subplot(gs[0])
        offset_traveltime_arrival = self._cable_arrival_curves(
            i91, st_every_other, event_info, source_depth, source_latitude, source_longitude,
            t_phase=t_phase)
        self._draw_cable_section(
            fig, ax0, ax1[0] if ax1 is not None else None, st_every_other, event,
            offset_traveltime_arrival, time_delta, local)

        self._save_record_section(filename)

        logger.debug(f'Interspace spacing={st_every_other[1].stats.distance-st_every_other[0].stats.distance} from {st_every_other[0].stats.distance} to {st_every_other[-1].stats.distance}. {len(st_every_other)} traces.')
        logger.info("Finished plotting record section.")

    @staticmethod
    def _run_gmt_map(event, earthquake):
        """Run the GMT map script for the earthquake and return the CompletedProcess."""
        return subprocess.run(["bash", "./plot_GMTmap.sh",
                               str(earthquake.get("longitude")),
                               str(earthquake.get("latitude")),
                               f'"{str(earthquake.get("magnitude"))} {earthquake.get("depth")}km"',
                               f'{str(event)}_map.ps'],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    @staticmethod
    def _log_gmt_result(result):
        logger.debug("Standard output:\n%s", result.stdout)
        logger.debug("Standard error:\n%s", result.stderr)
        if result.returncode == 0:
            logger.debug("Bash script executed successfully.")
        else:
            logger.warning("Bash script returned an error (return code %d).", result.returncode)

    def _plot_event_map(self, event, earthquake, stream=None, suffix=""):
        """Location map of the earthquake, the cable and the stations (cartopy).

        Saved as ``<figures_path>/<event>_map[_suffix].pdf/.png``. Settings:
        ``exec_params["plot_map"]`` (default True), ``exec_params["map_extent"]``
        ([lon_min, lon_max, lat_min, lat_max], default: fitted to the points) and
        ``path_params["bathymetry_grid"]`` (netCDF elevation grid, e.g. GEBCO; default:
        plain land and sea). The cable is drawn from the coordinates of ``stream``'s
        traces; ``exec_params["station"]`` and ``["land_station"]`` are marked.
        A missing cartopy or a failing map is logged and does not stop the plot.
        Returns the files written, or None.
        """
        ep, pp = self.exec_params, self.path_params
        if not ep.get("plot_map", True):
            return None

        stations = {}
        for name in (ep.get("station"), ep.get("land_station")):
            coords = self.station_coordinates.get(name) if name else None
            if coords and coords.get("latitude") is not None and coords.get("longitude") is not None:
                stations[name] = (coords["latitude"], coords["longitude"])

        cable = None
        if stream is not None:
            points = [(tr.stats.coordinates.latitude, tr.stats.coordinates.longitude) for tr in stream
                      if getattr(tr.stats, "coordinates", None) is not None]
            points = [p for p in points if p[0] is not None and p[1] is not None and p != (0.0, 0.0)]
            if points:
                cable = ([p[0] for p in points], [p[1] for p in points])

        event_safe = str(event).replace(" ", "_")
        filename = os.path.join(pp.get("figures_path") or ".",
                                f'{event_safe}_map{f"_{suffix}" if suffix else ""}')
        try:
            return plot_event_map(filename, earthquake, stations=stations, cable=cable,
                                  extent=ep.get("map_extent"), grid_path=pp.get("bathymetry_grid"),
                                  title=str(event))
        except ImportError:
            logger.warning("cartopy is not installed, so no event map was drawn. "
                           "Install it with: pip install \"das-processor[maps]\"")
        except Exception as e:      # the map is an extra: never lose the record section to it
            logger.warning(f"The event map could not be drawn: {e}")
        return None

    def _is_local_event(self, earthquake, cable_station):
        """True when the earthquake is closer than 100 km to the cable station.

        An explicit ``local`` (True/False) in the earthquake dict wins over the distance."""
        if earthquake.get("local") is not None:
            local = bool(earthquake["local"])
            logger.info(f"Earthquake set as {'local' if local else 'regional/teleseismic'} in sources.")
            return local
        dist_az_baz = gps2dist_azimuth(earthquake['latitude'], earthquake['longitude'],
                                       self.station_coordinates.get(cable_station)["latitude"],
                                       self.station_coordinates.get(cable_station)["longitude"])
        if dist_az_baz[0] < 100000:
            logger.info("Distance to event is less than 100 km. Considering it a local event for plotting.")
            return True
        logger.info("Distance to event is greater than 100 km. Considering it a regional/teleseismic event.")
        return False

    @staticmethod
    def _shift_arrivals_to_window(arrivals_p, event_info):
        """Re-reference the arrival times (in place) to the start of the plotted window.

        After this the first arrival (P) sits ``window_in`` seconds after the window start,
        and every other phase keeps its travel-time difference to P.  The values are seconds
        after the window start, not after the origin time."""
        p_time = arrivals_p[0].time - (event_info.get('window_in') or 0)
        event_time = UTCDateTime(event_info.get('start_time'))

        for arr in arrivals_p:
            # Keep time as float offset (seconds)
            arr.time = round(arr.time, 3)
            logger.debug("%s %s (origin + travel time)", arr.name, event_time + arr.time)
            arr.time -= p_time
            logger.debug("%s %.3f s after the window start", arr.name, arr.time)

    def _record_section_stream(self, dataset, event):
        """The cable Stream to plot, or None if there is none.

        Uses ``dataset`` if it is a Stream; converts it with ``dfdas_to_mseed`` if
        it is a dfdas DataFrame (temporarily set as ``self.dfdas``); with no
        dataset, uses the loaded ``mseed_stream`` or converts ``self.dfdas``.
        """
        restore_dfdas = False
        if dataset is None:
            st = None
            if hasattr(self, 'mseed_stream') and self.mseed_stream is not None:
                st = self.mseed_stream
            elif self.dfdas is not None:
                st = self.dfdas_to_mseed(event, write=False)
        elif isinstance(dataset, Stream):
            st = dataset
        else:
            orig_dfdas = getattr(self, 'dfdas', None)
            self.dfdas = dataset
            restore_dfdas = True
            st = self.dfdas_to_mseed(event, write=False)

        if restore_dfdas:
            self.dfdas = orig_dfdas
        return st

    @staticmethod
    def _decimate_for_section(st, local):
        """Keep about 400 (local) or 100 evenly spaced traces so the section stays legible."""
        decim = 400 if local else 100
        if len(st) > decim:
            every_other_trace = []
            for i, trace in enumerate(st):
                if i % int(len(st) / decim) == 0:
                    every_other_trace.append(trace)
            return Stream(traces=every_other_trace)
        return st.copy()

    def _load_land_station(self, event, land_station, start_trim_time, end_trim_time):
        """Land-station traces for the window: from MiniSEED, else from EIDA.

        Returns an empty Stream when nothing is found.
        """
        ep, pp = self.exec_params, self.path_params
        station_coordinates = self.station_coordinates
        channels = station_coordinates.get(land_station, {}).get("channels")

        st_event = Stream()
        if ep.get("plot_land_station"):
            logger.info(f'Getting channels {channels} from {ep.get("land_station")}')
            if "MSEED_file" in self.sources.get(event, {}):
                st_land = read(os.path.join(pp.get("MSEED_path", ""), self.sources.get(event, {}).get("MSEED_file", "")))
            else:
                st_land = read(pp.get("mseed_land_stations"))
            st_event = st_land.select(channel=channels, station=ep.get("land_station"))
            st_event.trim(starttime=start_trim_time, endtime=end_trim_time)

        if len(st_event) > 0:
            if start_trim_time < st_event[0].stats.starttime - 0.01:
                logger.warning(f'{st_event[0].stats.station}.{st_event[0].stats.channel} has not enough data before the event.')
                logger.info(f'{st_event[0].stats.starttime}>{start_trim_time} diff={start_trim_time-st_event[0].stats.starttime}')
            if end_trim_time < st_event[0].stats.endtime - 0.01:
                logger.warning(f'{st_event[0].stats.station}.{st_event[0].stats.channel} has not enough data after the event.')
                logger.info(f'{st_event[0].stats.endtime}>{end_trim_time} diff={end_trim_time-st_event[0].stats.endtime}')
        else:
            logger.warning(f'The selected channel ({channels}) doesn\'t exist in {os.path.join(pp.get("MSEED_path", ""), self.sources.get(event, {}).get("MSEED_file", ""))}.')
            # Try to download land station data from a configured EIDA node if available
            try:
                logger.info("Attempting to download land station data from configured EIDA node...")
                st_dl = self.download_waveform_data(station_code=land_station, starttime=start_trim_time, endtime=end_trim_time)
                if st_dl is not None and len(st_dl) > 0:
                    # Select requested channels and trim to window
                    try:
                        st_event = st_dl.select(channel=channels, station=land_station)
                        st_event.trim(starttime=start_trim_time, endtime=end_trim_time)
                        logger.info(f"Successfully downloaded and trimmed data for station {land_station}.")
                    except Exception as e:
                        logger.warning(f"Downloaded data present but required channels not found: {e}")
                else:
                    logger.warning("No data returned from EIDA for the requested interval/station.")
            except Exception as e:
                logger.error(f"EIDA download attempt failed: {e}")
        return st_event

    @staticmethod
    def _condition_land_station(st_event, fp):
        """Detrend, taper and bandpass the land traces (in place).

        Keeps one Z, N and E trace when there are more than three. Returns the
        amplitude limit for the panels, or None when there are no traces.
        """
        if len(st_event) == 0:
            return None
        st_event.detrend()
        st_event.taper(max_percentage=0.05, type='hann')
        st_event.filter("bandpass", freqmin=fp.get("land_station_min_freq"), freqmax=fp.get("land_station_max_freq"), corners=8, zerophase=True)
        logger.info(f'Land stations bandpass filtered between {fp.get("land_station_min_freq")} and {fp.get("land_station_max_freq")} Hz')
        ylim = (round(max(abs(st_event[0].data)) / 5) + 1) * 5

        if len(st_event) > 3:
            st_z = st_event.select(channel='*Z')[:1]
            st_n = st_event.select(channel='*N')[:1]
            st_e = st_event.select(channel='*E')[:1]
            st_event.clear()

            # Append the selected traces back into st_event
            st_event += st_z
            st_event += st_n
            st_event += st_e
        return ylim

    def _add_das_stacks(self, st_event, st_every_other):
        """With ``plot_stack``, append four stacks of cable traces to ``st_event``.

        Returns the amplitude limit for the stack panels, or None without stacking.
        """
        if not self.exec_params.get("plot_stack"):
            return None
        trace_ranges = {(0, 10), (20, 30), (50, 60), (- 10, None)}
        for start, end in trace_ranges:
            last_traces = st_every_other[start:end]
            st_stack = Stream()
            st_stack.extend(last_traces)
            st_event += st_stack.stack()
            st_event[-1].stats.station = "DAS"
            st_event[-1].stats.location = f'{last_traces[0].stats.distance}-{last_traces[-1].stats.distance}'
        return 1.2e-8

    @staticmethod
    def _draw_trace_panels(fig, gs, st_event, date_format, time_delta, ylim, ylim_stack):
        """One side panel per trace of ``st_event``. Returns (ax1, ax2, names), where
        ``names`` is the "STATION-CHANNEL" text of each panel, joined, for the file name."""
        names = ""
        ax1 = [None] * len(st_event)
        ax2 = [None] * len(st_event)
        for idx, event_channel in enumerate(st_event):
            ax1[idx] = fig.add_subplot(gs[idx + 1])
            ax1[idx].set_title(f'{event_channel.stats.station}-{event_channel.stats.channel}')
            names += f'{st_event[idx].stats.station}-{st_event[idx].stats.channel}'

            ax2[idx] = ax1[idx].twinx()
            ax2[idx].yaxis.set_major_formatter(date_format)
            ax2[idx].plot(event_channel.data, event_channel.times("matplotlib"), color="black", linewidth=0.05)
            ax1[idx].plot([0, 0], [0, time_delta], color="white")
            ax2[idx].invert_yaxis()
            ax1[idx].margins(0, 0)
            ax2[idx].margins(0, 0)
            ax1[idx].invert_yaxis()
            logger.info(f'Adding {event_channel.stats.station}-{event_channel.stats.channel}')
            if event_channel.stats.station == "DAS":
                ax1[idx].set_xlim(-ylim_stack, ylim_stack)
                ax1[idx].set_title(f'{event_channel.stats.station}-{event_channel.stats.location}')
            else:
                ax1[idx].set_xlim(-ylim, ylim)
                ax1[idx].set_title(f'{event_channel.stats.station}-{event_channel.stats.channel}')
            ax1[idx].set_ylim(time_delta, 0)
        return ax1, ax2, names

    def _label_phases_on_panel(self, ax, arrivals_p, window_start, time_delta, local, ylim):
        """Mark the first arrival of each phase on the first side panel.

        ``arr.time`` is seconds after ``window_start`` (see ``_shift_arrivals_to_window``)."""
        label_space = 1 if local else 10
        prev = 0
        unique_phases = []
        for arr in arrivals_p:
            if arr.name not in unique_phases:
                unique_phases.append(arr.name)
                if arr.time > prev + label_space and arr.time < time_delta:
                    prev = arr.time
                    arrival_time = UTCDateTime(window_start) + arr.time
                    plot_time = mdates.date2num(arrival_time.datetime)
                    logger.debug("UNIQUE ARRIVAL %s %s %s %s", arr.name, arr.time, plot_time, arrival_time)
                    ax.axhline(y=plot_time, color='red')
                    ax.annotate(arr.name, xy=(ylim * 0.9, plot_time), xytext=(-100, 0),
                                textcoords='offset pixels')
        logger.debug("%s %s", "Unique arrivals", unique_phases)

    def _cable_arrival_curves(self, i91, st_every_other, event_info,
                              source_depth, source_latitude, source_longitude, t_phase=False):
        """Theoretical arrival time per phase along the cable.

        With ``t_phase`` a ``"T"`` curve is added: the hydroacoustic phase, travelling at
        1.5 km/s over the epicentral distance of each trace.

        Returns {phase: [[distance_km, time_s], ...]} where time_s is seconds after the start
        of the plotted data (the section's time axis).  All traces share one reference, so the
        curves keep their moveout along the cable.
        """
        offset_traveltime_arrival = {}
        logger.debug(f'start time: {event_info["start_time"]}')
        if self.clock_offset != 0:
            logger.debug(f'clock offset: {self.clock_offset}')

        origin = UTCDateTime(event_info.get("start_time"))
        data_start = min(tr.stats.starttime for tr in st_every_other)
        origin_after_start = (origin - data_start) + self.clock_offset

        for tr in st_every_other:
            station_lat = tr.stats.coordinates.latitude
            station_lon = tr.stats.coordinates.longitude
            arrivals = i91.get_travel_times_geo(
                source_depth_in_km=source_depth,
                receiver_latitude_in_deg=station_lat,
                receiver_longitude_in_deg=station_lon,
                source_latitude_in_deg=source_latitude,
                source_longitude_in_deg=source_longitude,
                phase_list=self._RECORD_PHASES,
                ray_param_tol=0.1)

            logger.debug(f'{arrivals[0]} at {tr.stats.distance}')
            unique_phases = []
            for arrival in arrivals:
                if arrival.name not in unique_phases:
                    unique_phases.append(arrival.name)
                    distance_km = tr.stats.distance / 1000
                    if arrival.name not in offset_traveltime_arrival:
                        offset_traveltime_arrival[arrival.name] = []
                    offset_traveltime_arrival[arrival.name].append([distance_km, round(origin_after_start + arrival.time, 3)])
            if t_phase:
                epi_dist_km = degrees2kilometers(locations2degrees(
                    source_latitude, source_longitude, station_lat, station_lon))
                offset_traveltime_arrival.setdefault("T", []).append(
                    [tr.stats.distance / 1000, round(origin_after_start + epi_dist_km / 1.5, 3)])
        return offset_traveltime_arrival

    @staticmethod
    def _artist_count(ax):
        return len(ax.lines) + len(ax.collections) + len(ax.patches)

    @classmethod
    def _find_section_axes(cls, fig, fallback, before):
        """The axes ObsPy drew the section on: the one that gained the most artists
        (ObsPy may reuse the axes it is given, add its own, or draw on another), else ``fallback``."""
        best, best_gain = fallback, 0
        for ax in fig.axes:
            gain = cls._artist_count(ax) - before.get(id(ax), 0)
            if gain > best_gain:
                best, best_gain = ax, gain
        return best

    @staticmethod
    def _offset_scale(ax):
        """Factor from km (what the phase curves use) to the unit of the section's distance axis:
        1000 when ObsPy labelled that axis in metres, else 1."""
        return 1000.0 if re.search(r"\[\s*m\s*\]", ax.get_xlabel().lower()) else 1.0

    def _draw_cable_section(self, fig, ax0, ax_side, st_every_other, event,
                            offset_traveltime_arrival, time_delta, local):
        """Plot the cable section and overlay the phase curves on the axes it was drawn on.

        In these sections distance is always the horizontal axis (x) and time always the
        vertical axis (y, increasing downwards). The phase curves are drawn the same way:
        distance on x, time on y, on a twin axes that shares the section's y axis.
        ``ax0`` is the axes created for the section; ``ax_side`` is the first side panel
        (or None), which shares the time axis. The curves go on the axes ObsPy actually drew
        the traces on, which is ``ax0`` unless ObsPy used another one.
        """
        before = {id(a): self._artist_count(a) for a in fig.axes}
        if self.exec_params.get("plot_section_colour"):
            st_every_other.plot(fig=fig, type='section', norm_method="trace", time_down=True, orientation='vertical', linewidth=0.1, fillcolors=('blue', 'red'), scale=2.5, dpi=900)
        else:
            st_every_other.plot(fig=fig, type='section', norm_method="trace", time_down=True, orientation='vertical', linewidth=0.1, scale=1.5, dpi=900)

        section = self._find_section_axes(fig, ax0, before)
        offset_scale = self._offset_scale(section)
        logger.debug("Section drawn on %s axes (xlabel=%r, ylabel=%r), offset scale x%g",
                     "the expected" if section is ax0 else "a different", section.get_xlabel(),
                     section.get_ylabel(), offset_scale)
        if section is not ax0:
            logger.warning("ObsPy drew the section on a different axes than the one created for it; "
                           "the phase curves are overlaid on the axes that holds the traces.")

        section.set_title(f'{event} M{(get_earthquake(self.sources.get(event)) or {}).get("magnitude")}')
        overlay = section.twinx()
        overlay.sharey(section)
        if ax_side is not None:
            ax_side.sharey(section)
            yticklabels = ax_side.get_yticklabels()
            plt.setp(yticklabels, visible=False)
        prev = 0
        annot = ""
        label_space = 1 if local else 10
        logger.debug("%s %s %s", "LABEL SPACE:", local, label_space)

        for name, data in offset_traveltime_arrival.items():
            x = [point[0] * offset_scale for point in data]       # distance on the horizontal axis
            y = [point[1] for point in data]                      # time on the vertical axis
            overlay.plot(x, y, linestyle='-', linewidth=.5, color='red')
            annot = annot + " " + name
            first_point = data[0]
            if first_point[1] > prev + label_space and first_point[1] < time_delta:
                overlay.annotate(annot, xy=(first_point[0] * offset_scale, first_point[1]), textcoords="offset points", xytext=(-5, 0), ha='center', fontsize=8)
                annot = ""
            prev = first_point[1]

    @staticmethod
    def _save_record_section(filename):
        plt.tight_layout()
        plt.savefig(filename + '.eps', dpi=900, format='eps')
        plt.savefig(filename + '.pdf', dpi=300, format='pdf')
        plt.show()
        plt.close()
