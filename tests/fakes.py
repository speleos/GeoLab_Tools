"""Stand-ins for the I/O boundaries (ObsPy, HDF5, matplotlib, TauP) and builders of
small synthetic DAS data. Everything here is deterministic."""
from __future__ import annotations

import copy
import datetime as dt
import fnmatch
from typing import Any, NamedTuple

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Time, traces, streams
# --------------------------------------------------------------------------
class FakeUTC:
    """UTCDateTime reduced to float seconds: supports +/- seconds or timedelta and comparison."""

    def __init__(self, value: Any = 0.0):
        if isinstance(value, FakeUTC):
            self.v = value.v
        elif isinstance(value, dt.datetime):
            self.v = value.replace(tzinfo=dt.timezone.utc).timestamp()
        elif isinstance(value, str):
            try:
                self.v = float(value)
            except ValueError:                     # "2026-04-12 08:30:00.0", "2026-04-13T00:00:00"
                self.v = dt.datetime.fromisoformat(value).replace(tzinfo=dt.timezone.utc).timestamp()
        else:
            self.v = float(value)

    @property
    def datetime(self) -> dt.datetime:
        return dt.datetime.fromtimestamp(self.v, dt.timezone.utc).replace(tzinfo=None)

    def _n(self, other):
        if isinstance(other, FakeUTC):
            return other.v
        return other.total_seconds() if isinstance(other, dt.timedelta) else float(other)

    def __add__(self, other):
        return FakeUTC(self.v + self._n(other))

    __radd__ = __add__

    def __sub__(self, other):
        return self.v - other.v if isinstance(other, FakeUTC) else FakeUTC(self.v - self._n(other))

    def __lt__(self, other):
        return self.v < self._n(other)

    def __gt__(self, other):
        return self.v > self._n(other)

    def __repr__(self):
        return f"UTC({self.v:.3f})"


class Stats(dict):
    """Trace stats: item and attribute access."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


class FakeTrace:
    def __init__(self, data=None, fs: float = 100.0, station: str = "", channel: str = "HSF",
                 start: dt.datetime = dt.datetime(2026, 1, 1)):
        self.data = data
        self.stats = Stats(sampling_rate=fs, station=station, channel=channel,
                           starttime=FakeTime(start), network="XX", location="", distance=0.0,
                           coordinates=Stats(latitude=0.0, longitude=0.0))
        self.written: list[tuple] = []

    def times(self, kind=None):
        return np.arange(len(self.data))

    def copy(self):
        return copy.deepcopy(self)

    def write(self, path, **kwargs):
        self.written.append((path, kwargs))

    def __repr__(self):
        return f"{self.stats.station}.{self.stats.channel}"


class FakeTime:
    """starttime with .datetime (whale) and the calendar fields used when naming files."""

    def __init__(self, d: dt.datetime):
        self.datetime = d
        self.year, self.julday = d.year, d.timetuple().tm_yday

    def strftime(self, fmt):
        return self.datetime.strftime(fmt)

    def __repr__(self):
        return self.datetime.isoformat()


class FakeStream(list):
    """Minimal ObsPy Stream: a list of traces plus the few methods the package calls."""

    def __init__(self, traces=None):
        super().__init__(traces or [])
        self.written: list[tuple] = []

    def append(self, trace):
        super().append(trace)

    def write(self, path, **kwargs):
        self.written.append((path, kwargs))

    def select(self, channel=None, station=None):
        return FakeStream([t for t in self if (channel is None or fnmatch.fnmatch(t.stats.channel, channel))
                           and (station is None or t.stats.station == station)])

    def __getitem__(self, key):
        result = list.__getitem__(self, key)
        return FakeStream(result) if isinstance(key, slice) else result


def fake_correlate(a, b, shift, demean=True, normalize="naive", method="direct", domain=None):
    """obspy.signal.cross_correlation.correlate: cc[i] is the lag ``i - shift`` of ``a`` against ``b``."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if demean:
        a, b = a - a.mean(), b - b.mean()
    n = len(a)
    out = np.empty(2 * shift + 1)
    norm = np.sqrt(np.sum(a * a) * np.sum(b * b))
    for i, s in enumerate(range(-shift, shift + 1)):
        lo, hi = max(0, -s), min(len(b), n - s)
        out[i] = np.dot(a[lo + s:hi + s], b[lo:hi]) / norm if hi > lo else 0.0
    return out


# --------------------------------------------------------------------------
# Recording matplotlib
# --------------------------------------------------------------------------
class Call(NamedTuple):
    name: str
    args: tuple
    kwargs: dict


class Recorder:
    def __init__(self):
        self.calls: list[Call] = []

    def named(self, name: str) -> list[Call]:
        return [c for c in self.calls if c.name == name]

    def names(self) -> list[str]:
        return [c.name for c in self.calls]


class Rec:
    """Records every method call made on it (and on what it returns)."""
    PROPS = {"patch", "xaxis", "yaxis", "rcParams", "ax"}

    def __init__(self, name: str, recorder: Recorder):
        self._n, self._r, self._c, self._p = name, recorder, {}, {}
        self._axes: list = []                                   # what ``fig.axes`` returns
        self._artists = {"lines": [], "collections": [], "patches": []}
        self.labels = {"x": "", "y": ""}                        # what get_xlabel/get_ylabel return

    def __repr__(self):
        return self._n

    def __getattr__(self, attr):
        if attr.startswith("_"):
            raise AttributeError(attr)
        if attr in self.PROPS:
            return self._p.setdefault(attr, Rec(f"{self._n}.{attr}", self._r))
        if attr == "axes":
            return self._axes
        if attr in self._artists:
            return self._artists[attr]
        if attr in ("get_xlabel", "get_ylabel"):
            return lambda: self.labels[attr[4]]

        def call(*args, **kwargs):
            self._r.calls.append(Call(f"{self._n}.{attr}", args, kwargs))
            self._c[attr] = self._c.get(attr, 0) + 1
            child = Rec(f"{self._n}.{attr}#{self._c[attr]}", self._r)
            if attr == "add_subplot":
                self._axes.append(child)
            return child
        return call

    def __getitem__(self, key):
        return Rec(f"{self._n}[{key}]", self._r)

    def __setitem__(self, key, value):
        self._r.calls.append(Call(f"{self._n}[]=", (key, value), {}))


class RecPlt(Rec):
    """pyplot: one shared figure, ``subplots`` returns axes."""

    def __init__(self, recorder: Recorder):
        super().__init__("plt", recorder)
        self.fig = Rec("FIG", recorder)

    def figure(self, *args, **kwargs):
        self._r.calls.append(Call("plt.figure", args, kwargs))
        return self.fig

    def subplots(self, *args, **kwargs):
        self._r.calls.append(Call("plt.subplots", args, kwargs))
        if args and args[0] == 3:
            return self.fig, [Rec("AX1", self._r), Rec("AX2", self._r), Rec("AX3", self._r)]
        if args[:2] == (1, 2):
            return self.fig, [Rec("AX1", self._r), Rec("AX2", self._r)]
        return self.fig, Rec("AX", self._r)


def recording_line_collection(recorder: Recorder):
    class LineCollection:
        def __init__(self, segments, **kwargs):
            recorder.calls.append(Call("LineCollection", (segments,), kwargs))
    return LineCollection


class Arrival:
    def __init__(self, name: str, time: float):
        self.name, self.time = name, time

    def __repr__(self):
        return f"Arrival({self.name}, {self.time:.3f})"


# --------------------------------------------------------------------------
# HDF5
# --------------------------------------------------------------------------
class H5Registry:
    """Fake DAS files: ``add(path, data, meta)`` then patch ``das_io.DictFile`` with ``file_class``."""

    def __init__(self):
        self.files: dict[str, dict] = {}

    def add(self, path: str, data: np.ndarray, meta: dict | None = None, time: float | None = None):
        open(path, "w").close()                       # the loader checks the file exists
        self.files[path] = dict(data=data, meta=meta, time=time)

    def file_class(self):
        registry = self.files

        class _Data:
            def __init__(self, arr):
                self.a, self.ndim, self.shape = arr, arr.ndim, arr.shape

            def __getitem__(self, key):
                rows, cols = key
                if isinstance(cols, np.ndarray) and isinstance(rows, slice) and rows.stop is not None:
                    raise TypeError("h5py does not accept this combination")   # as h5py does
                return self.a[rows, cols]

        class _Leaf:
            def __init__(self, v):
                self.v = v

            def __getitem__(self, key):
                return self.v

        class FakeFile:
            def __init__(self, path, mode="r"):
                self.d = registry[path]

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __getitem__(self, key):
                if key == "data":
                    return _Data(self.d["data"])
                if key == "header":
                    return {"time": _Leaf(self.d["time"])}
                raise KeyError(key)

            def load_dict(self, skipFields=()):
                import copy
                return copy.deepcopy(self.d["meta"])
        return FakeFile


def das_meta(n_ch: int, *, sens_cols: int | None = None, sensor_len: int | None = None,
             data_type: int = 0, unit: str = "rad/m/s", sensitivity_unit: str = "nm/m",
             sens: np.ndarray | None = None, **override) -> dict:
    """A complete (current-format) file metadata dict."""
    cols = n_ch if sens_cols is None else sens_cols
    header = dict(
        channels=np.arange(n_ch) + 100,
        sensorType=np.array([f"S{i}" for i in range(n_ch if sensor_len is None else sensor_len)]),
        dataScale=2.5e-3, dt=0.01, dx=10.0, gaugeLength=20.0, experiment="exp", dataType=data_type,
        dimensionRanges={"dimension0": {"min": 0}}, dimensionUnits=["s", "m"],
        dimensionNames=["time", "distance"], name="Strain rate", time=1.7e9, unit=unit,
        sensitivities=(np.arange(1, 2 * cols + 1, dtype=float).reshape(2, cols) if sens is None else sens),
        sensitivityUnits=[sensitivity_unit] * 2, spatialUnwrRange=40.0,
        sensitivity=3.0, sensitivityUnit="nm/m",
    )
    header.update(override)
    return dict(fileVersion=8, header=header)


# --------------------------------------------------------------------------
# DAS data builders
# --------------------------------------------------------------------------
class DasFrame(pd.DataFrame):
    """A DataFrame carrying ``.meta`` like DASDataFrame, without the HDF5 machinery."""
    _metadata = ["meta"]

    @property
    def _constructor(self):
        return DasFrame


def das_frame(n_ch: int = 5, n_s: int = 50, *, dtype=np.float32, dt_s: float = 0.004, dx: float = 12.5,
              seed: int = 2, amplitude: float = 1e-9, first_channel: int = 0, step: int = 1) -> DasFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(0, amplitude, (n_s, n_ch)).astype(dtype)
    frame = DasFrame(data, columns=(np.arange(n_ch) * step + first_channel),
                     index=pd.date_range("2026-01-01", periods=n_s, freq=f"{int(dt_s * 1000)}ms"))
    frame.meta = dict(time=1.7e9, dt=dt_s, dx=dx)
    return frame


def whale_template(fs: float = 100.0) -> np.ndarray:
    """A 1 s, 20 Hz tone burst."""
    t = np.arange(int(fs) + 1) / fs
    return np.hanning(len(t)) * np.sin(2 * np.pi * 20 * t)


def planted_stream(*, fs: float = 100.0, seconds: float = 120.0, calls_at=(20.0, 50.0, 80.0),
                   n_traces: int = 2, seed: int = 3, amplitude: float = 20.0, stations=("S0", "S1")) -> FakeStream:
    """Noise traces; the first one carries the template at ``calls_at`` (seconds)."""
    rng = np.random.default_rng(seed)
    tpl = whale_template(fs)
    traces = []
    for i in range(n_traces):
        x = rng.normal(0, 1, int(seconds * fs))
        if i == 0:
            for t0 in calls_at:
                s0 = int(t0 * fs)
                x[s0:s0 + len(tpl)] += amplitude * tpl
        traces.append(FakeTrace(x, fs, station=stations[i] if i < len(stations) else f"S{i}"))
    return FakeStream(traces)
