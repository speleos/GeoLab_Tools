"""Beamforming of DAS channels with ObsPy's array processing.

This is a wrapper around :func:`obspy.signal.array_analysis.array_processing`, the
sliding-window frequency-wavenumber (f-k) beamformer of ObsPy (LGPL-3.0), with
either conventional (Bartlett) or Capon (minimum-variance) power:

- Beyreuther, M., Barsch, R., Krischer, L., Megies, T., Behr, Y. & Wassermann, J.
  (2010). ObsPy: A Python toolbox for seismology. Seismological Research Letters,
  81(3), 530-533.
- Krischer, L., Megies, T., Barsch, R., Beyreuther, M., Lecocq, T., Caudron, C. &
  Wassermann, J. (2015). ObsPy: a bridge for seismology into the scientific Python
  ecosystem. Computational Science & Discovery, 8, 014003.
- Capon, J. (1969). High-resolution frequency-wavenumber spectrum analysis.
  Proceedings of the IEEE, 57(8), 1408-1418.
- Rost, S. & Thomas, C. (2002). Array seismology: methods and applications. Reviews
  of Geophysics, 40(3), 1008.

For beamforming with DAS, and its limits, see van den Ende, M. P. A. & Ampuero,
J.-P. (2021). Evaluating seismic beamforming capabilities of distributed acoustic
sensing arrays. Solid Earth, 12, 915-934.

In each window the data of all channels are Fourier transformed, steered over a grid
of horizontal slowness vectors and summed over the frequencies from ``freqmin`` to
``freqmax``; the slowness with the most power gives the back azimuth and apparent
slowness of the dominant plane wave.

ObsPy's Capon estimates the cross-spectral matrix from the one window being processed
(a single snapshot per frequency, rank one, inverted with a pseudo-inverse), so with
many channels its estimates are much less stable than Bartlett's, and its relative
power is not between 0 and 1. Bartlett is the robust choice for DAS.

Two geometries:

- ``"coords"``: the channel positions from the coordinates CSV, a 2-D slowness grid,
  and back azimuth and slowness as for a seismic array. A straight cable cannot tell
  waves arriving from either side of it apart (the back azimuth is mirrored about the
  cable); bends resolve this.
- ``"line"``: the cable taken as straight, channels at channel x dx along it, and a
  1-D slowness grid along the cable: the apparent slowness along the cable, signed
  (positive: the wave travels towards larger cable distance).

DAS measures strain along the cable, so waves crossing the cable broadside are
recorded weakly or not at all, and the response depends on the wave type.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

METHODS = {"bartlett": 0, "capon": 1}


def _next_pow_2(n: int) -> int:
    return 1 << max(0, int(n - 1).bit_length())


def steering_bytes(n_channels: int, fs: float, win_len_s: float, freqmin: float,
                   freqmax: float, n_grid: int) -> int:
    """Size of the steering-vector table ObsPy allocates (frequencies x grid x channels,
    complex128)."""
    nfft = _next_pow_2(int(win_len_s * fs))
    df = fs / nfft
    nlow = max(1, int(freqmin / df + 0.5))
    nhigh = min(nfft // 2 - 1, int(freqmax / df + 0.5))
    return max(0, nhigh - nlow + 1) * n_grid * n_channels * 16


@dataclass
class BeamMaps:
    """Relative beam power over the slowness grid for every window.

    ``power`` has shape (n_windows, n_x, n_y): x is the east (or along-cable) slowness
    ``slowness_x``, y the north slowness ``slowness_y`` (a single 0 for the ``"line"``
    geometry), both in s/km and pointing in the direction of propagation. ``times``
    are the window starts (UTC).
    """
    power: np.ndarray
    slowness_x: np.ndarray
    slowness_y: np.ndarray
    times: pd.DatetimeIndex
    geometry: str
    meta: dict

    def save(self, path) -> str:
        """Save as a compressed ``.npz`` file; returns the path."""
        folder = os.path.dirname(os.fspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        np.savez_compressed(path, power=self.power, slowness_x=self.slowness_x,
                            slowness_y=self.slowness_y,
                            times=self.times.to_numpy(dtype="datetime64[ns]").astype("int64"),
                            geometry=self.geometry,
                            meta_keys=np.array(list(self.meta), dtype=str),
                            meta_values=np.array([str(v) for v in self.meta.values()], dtype=str))
        return os.fspath(path)

    @classmethod
    def load(cls, path) -> "BeamMaps":
        with np.load(path) as f:
            return cls(power=f["power"], slowness_x=f["slowness_x"], slowness_y=f["slowness_y"],
                       times=pd.DatetimeIndex(pd.to_datetime(f["times"], unit="ns"), name="time"),
                       geometry=str(f["geometry"]),
                       meta=dict(zip(f["meta_keys"].tolist(), f["meta_values"].tolist())))


def array_processing(stream, freqmin: float, freqmax: float, win_len_s: float = 2.0,
                     win_frac: float = 0.5, slowness_max: float = 1.0,
                     slowness_step: float = 0.02, method: str = "bartlett",
                     prewhiten: bool = False, geometry: str = "coords",
                     return_maps: bool = False):
    """Run ObsPy's sliding-window beamformer on a Stream with coordinates.

    Args:
        stream: ObsPy Stream, one trace per channel, all with the same sampling rate and
            times. For ``geometry="coords"`` each ``stats.coordinates`` holds
            ``latitude``, ``longitude`` (degrees) and ``elevation`` (km); for
            ``"line"``, ``x`` (km along the cable), ``y`` = 0 and ``elevation`` = 0.
        freqmin, freqmax: Band summed over, in Hz.
        win_len_s: Window length in seconds.
        win_frac: Step between windows as a fraction of the window.
        slowness_max: Largest slowness in s/km (grid from -max to +max).
        slowness_step: Slowness grid step in s/km.
        method: ``"bartlett"`` (conventional f-k beamforming) or ``"capon"`` (see the
            module notes on ObsPy's single-snapshot Capon).
        prewhiten: Prewhiten the spectra in each window.
        geometry: ``"coords"`` (2-D) or ``"line"`` (1-D along the cable).
        return_maps: Also keep the power over the whole slowness grid of every window
            (for ``plot_beamforming_map``), as float32.

    Returns a DataFrame indexed by the window start (UTC) with ``rel_power`` (power of
    the beam relative to the power of the channels: 0-1, semblance-like, for
    Bartlett), ``abs_power``, ``backazimuth`` (degrees), ``slowness`` (s/km) and
    ``velocity`` (km/s); for ``"line"`` also ``cable_slowness`` (s/km, signed).
    With ``return_maps``, returns (DataFrame, ``BeamMaps``).
    """
    from obspy.signal.array_analysis import array_processing as obspy_array_processing

    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    if geometry not in ("coords", "line"):
        raise ValueError("geometry must be 'coords' or 'line'")
    if not 0 < win_frac <= 1:
        raise ValueError("win_frac must be in (0, 1]")
    if len(stream) < 3:
        raise ValueError("beamforming needs at least 3 channels")
    fs = float(stream[0].stats.sampling_rate)
    if freqmax is None or freqmin is None or not 0 < freqmin < freqmax:
        raise ValueError("freqmin and freqmax are needed, with 0 < freqmin < freqmax")
    if freqmax > fs / 2:
        raise ValueError(f"freqmax {freqmax} Hz is above the Nyquist frequency {fs / 2:g} Hz")
    if win_len_s * fs < 8:
        raise ValueError(f"win_len_s = {win_len_s} s holds fewer than 8 samples")
    stime = max(tr.stats.starttime for tr in stream)
    etime = min(tr.stats.endtime for tr in stream)
    if etime - stime < win_len_s:
        raise ValueError(f"the data ({etime - stime:g} s) are shorter than one window ({win_len_s} s)")

    sll_y, slm_y = (-slowness_max, slowness_max) if geometry == "coords" else (0.0, 0.0)
    maps = []

    def store(relpow_map, abspow_map, offset):        # ObsPy reuses the arrays: copy
        maps.append(np.asarray(relpow_map, dtype=np.float32).copy())

    out = obspy_array_processing(
        stream, win_len=win_len_s, win_frac=win_frac,
        sll_x=-slowness_max, slm_x=slowness_max, sll_y=sll_y, slm_y=slm_y, sl_s=slowness_step,
        semb_thres=-1e9, vel_thres=-1e9, frqlow=freqmin, frqhigh=freqmax,
        stime=stime, etime=etime, prewhiten=int(bool(prewhiten)), verbose=False,
        coordsys="lonlat" if geometry == "coords" else "xy", timestamp="julsec",
        method=METHODS[method], store=store if return_maps else None)
    out = np.atleast_2d(np.asarray(out, dtype=float))
    if out.size == 0:
        raise ValueError("no complete window in the data")
    times = pd.to_datetime(out[:, 0], unit="s")
    table = pd.DataFrame({
        "rel_power": out[:, 1], "abs_power": out[:, 2],
        "backazimuth": out[:, 3] % 360, "slowness": out[:, 4],
    }, index=pd.DatetimeIndex(times, name="time"))
    with np.errstate(divide="ignore"):
        table["velocity"] = np.where(table["slowness"] > 1e-6, 1.0 / table["slowness"], np.inf)
    if geometry == "line":
        # The slowness vector points along +x (azimuth 90, back azimuth 270) for waves
        # travelling towards larger cable distance.
        towards_far_end = np.abs(((table["backazimuth"] - 270 + 180) % 360) - 180) < 45
        table["cable_slowness"] = np.where(towards_far_end, table["slowness"], -table["slowness"])
    if not return_maps:
        return table
    n = min(len(maps), len(table))
    nx = int((2 * slowness_max) / slowness_step + 0.5) + 1          # as ObsPy builds the grid
    ny = int((slm_y - sll_y) / slowness_step + 0.5) + 1
    beam_maps = BeamMaps(
        power=np.stack(maps[:n]) if n else np.empty((0, nx, ny), np.float32),
        slowness_x=-slowness_max + np.arange(nx) * slowness_step,
        slowness_y=sll_y + np.arange(ny) * slowness_step,
        times=table.index[:n], geometry=geometry, meta={})
    return table, beam_maps


def maps_bytes(duration_s: float, win_len_s: float, win_frac: float, slowness_max: float,
               slowness_step: float, geometry: str) -> int:
    """Memory for the float32 power maps of every window."""
    n_windows = max(1, int((duration_s - win_len_s) / (win_len_s * win_frac)) + 1)
    nx = int((2 * slowness_max) / slowness_step + 0.5) + 1
    return n_windows * nx * (nx if geometry == "coords" else 1) * 4


def _window_index(maps: BeamMaps, window):
    """Index of ``window``: an int, or a time (nearest window start)."""
    if isinstance(window, (int, np.integer)):
        if not -len(maps.times) <= window < len(maps.times):
            raise IndexError(f"window {window} out of range (0-{len(maps.times) - 1})")
        return int(window) % len(maps.times)
    t = pd.Timestamp(window)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return int(np.argmin(np.abs((maps.times - t).total_seconds())))


def plot_beamforming_map(maps, window=None, filename: str | None = None,
                         title: str | None = None, cmap: str = "viridis",
                         velocities=(1.5, 3.0, 6.0), formats=("png", "pdf"), show: bool = True):
    """2-D beamforming plot.

    - ``"coords"`` geometry: relative power over the slowness plane, for one window or
      averaged over all of them. The axes point towards the source (east and north
      components of the slowness vector, reversed), so the peak lies in the direction
      of the back azimuth; circles mark the apparent ``velocities`` (km/s) and a cross
      the peak.
    - ``"line"`` geometry: relative power against time and slowness along the cable
      (positive: travelling towards larger cable distance), with the peak of each
      window marked.

    Args:
        maps: ``BeamMaps`` from ``DASProcessor.beamform`` or the path of its ``.npz``.
        window: For ``"coords"``: a window number or time (nearest window); None
            averages all windows. Ignored for ``"line"``.
        filename: Save as ``<filename>.<format>`` for each of ``formats``.
        title: Default: the event, method, band and window.
        cmap: Colour map.
        velocities: Apparent velocities (km/s) drawn as circles on the slowness plane.
        show: Call ``plt.show()``.

    Returns the figure.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    from .correlation import _save

    if not isinstance(maps, BeamMaps):
        maps = BeamMaps.load(maps)
    if len(maps.times) == 0:
        raise ValueError("no beamforming windows to plot")
    meta = maps.meta
    head = "  ".join(str(p) for p in (meta.get("event", ""),
                                      f"{meta['method']} beamforming" if meta.get("method") else "",
                                      meta.get("band", "")) if p)

    if maps.geometry == "line":
        power = maps.power[:, :, 0].T                     # (slowness, windows)
        fig, ax = plt.subplots(figsize=(10, 5))
        t = mdates.date2num(maps.times.to_pydatetime())
        step = t[1] - t[0] if t.size > 1 else 1 / 86400
        s = maps.slowness_x
        ds = s[1] - s[0] if s.size > 1 else 1
        im = ax.imshow(power, aspect="auto", origin="lower", cmap=cmap, interpolation="nearest",
                       extent=(t[0], t[-1] + step, s[0] - ds / 2, s[-1] + ds / 2))
        peak = s[np.argmax(power, axis=0)]
        ax.plot(t + step / 2, peak, "w.", ms=4, label="peak")
        ax.axhline(0, color="w", lw=0.5, alpha=0.5)
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        ax.set_xlabel(f"Time (UTC) from {maps.times[0]:%Y-%m-%d %H:%M:%S}")
        ax.set_ylabel("Slowness along cable (s/km)\n+: towards far end")
        ax.legend(loc="upper right", fontsize="small")
        fig.colorbar(im, ax=ax, label="Relative power", pad=0.02)
        title = head if title is None else title
    else:
        if window is None:
            power = maps.power.mean(axis=0)
            which = f"mean of {len(maps.times)} windows"
        else:
            i = _window_index(maps, window)
            power = maps.power[i]
            which = f"window {i}, {maps.times[i]:%H:%M:%S}"
        # towards the source: reverse the slowness vector (power[ix, iy] -> image rows y)
        sx, sy = -maps.slowness_x, -maps.slowness_y
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        mesh = ax.pcolormesh(sx, sy, power.T, cmap=cmap, shading="nearest")
        smax = float(np.max(np.abs(maps.slowness_x)))
        theta = np.linspace(0, 2 * np.pi, 361)
        for v in velocities:
            r = 1.0 / v
            if r <= smax:
                ax.plot(r * np.sin(theta), r * np.cos(theta), color="w", lw=0.6, alpha=0.7)
                ax.text(r * np.sin(np.radians(45)), r * np.cos(np.radians(45)), f"{v:g} km/s",
                        color="w", fontsize=8)
        ax.axhline(0, color="w", lw=0.4, alpha=0.5)
        ax.axvline(0, color="w", lw=0.4, alpha=0.5)
        ix, iy = np.unravel_index(np.argmax(power), power.shape)
        px, py = sx[ix], sy[iy]
        slow = float(np.hypot(px, py))
        baz = float(np.degrees(np.arctan2(px, py)) % 360)
        ax.plot(px, py, "+", color="r", ms=14, mew=2,
                label=f"peak: back azimuth {baz:.0f}°, {slow:.3f} s/km"
                      + (f" ({1 / slow:.2f} km/s)" if slow > 0 else ""))
        ax.set_aspect("equal")
        ax.set_xlim(-smax, smax)
        ax.set_ylim(-smax, smax)
        ax.set_xlabel("Slowness towards source, east (s/km)")
        ax.set_ylabel("Slowness towards source, north (s/km)")
        ax.legend(loc="lower left", fontsize="small")
        fig.colorbar(mesh, ax=ax, label="Relative power", shrink=0.85)
        title = "  ".join(p for p in (head, which) if p) if title is None else title
    if title:
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, filename, formats, show)
    return fig


def write_beamforming(path, table: pd.DataFrame) -> str:
    """Write a beamforming table (metadata from ``table.attrs``) as CSV with ``#``
    comment lines. Returns the path."""
    from .correlation import write_table
    return write_table(path, table, kind="beamforming")


def read_beamforming(path) -> pd.DataFrame:
    """Read a beamforming table; the index is converted back to datetimes."""
    from .correlation import read_table
    table = read_table(path)
    table.index = pd.DatetimeIndex(pd.to_datetime(table.index), name="time")
    return table


def plot_beamforming(table, filename: str | None = None, title: str | None = None,
                     cmap: str = "viridis", formats=("png", "pdf"), show: bool = True):
    """Plot beamforming results against time: relative and absolute power, back azimuth
    (or the signed slowness along the cable for the ``"line"`` geometry) and apparent
    velocity, each point coloured by its relative power.

    Args:
        table: DataFrame from ``DASProcessor.beamform`` or the path of its file.
        filename: Save as ``<filename>.<format>`` for each of ``formats``.
        title: Default: the event, method and band from the metadata.
        cmap: Colour map for the relative power.
        show: Call ``plt.show()``.

    Returns the figure.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    from .correlation import _save

    if not isinstance(table, pd.DataFrame):
        table = read_beamforming(table)
    meta = table.attrs
    line = "cable_slowness" in table.columns
    t = table.index
    colour = table["rel_power"].to_numpy()
    panels = [("rel_power", "Relative power"), ("abs_power", "Absolute power")]
    if line:
        panels += [("cable_slowness", "Slowness along cable (s/km)\n+: towards far end")]
    else:
        panels += [("backazimuth", "Back azimuth (°)")]
    panels += [("velocity", "Apparent velocity (km/s)")]

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.3 * len(panels)), sharex=True)
    for ax, (column, label) in zip(axes, panels):
        values = table[column].to_numpy(dtype=float)
        sc = ax.scatter(t, np.where(np.isfinite(values), values, np.nan), c=colour, s=12,
                        cmap=cmap, vmin=np.nanmin(colour), vmax=np.nanmax(colour), lw=0)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    if not line:
        axes[2].set_ylim(0, 360)
        axes[2].set_yticks([0, 90, 180, 270, 360])
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    axes[-1].set_xlabel(f"Time (UTC) from {t[0]:%Y-%m-%d %H:%M:%S}" if len(t) else "Time (UTC)")
    fig.colorbar(sc, ax=axes, label="Relative power", shrink=0.6, pad=0.02)
    if title is None:
        parts = [str(meta.get("event", "")).strip()]
        if meta.get("method"):
            parts.append(f"{meta['method']} beamforming")
        if meta.get("band"):
            parts.append(str(meta["band"]))
        title = "  ".join(p for p in parts if p)
    if title:
        axes[0].set_title(title)
    _save(fig, filename, formats, show)
    return fig
