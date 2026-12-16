"""Make the figures and text outputs of docs/examples.md from synthetic data.

Every example runs the same process chain that the manual shows, through
``DASProcessor.run_process_chain``, on a synthetic event:

- 300 channels, 30.6-36.7 km along the cable: ROI channels 6000-7196, every 4th, with a
  ROI step of 5 (dfdas columns 30000-35980, 1.0213 m apart), 60 s at 500 Hz;
- an M 3.1 earthquake 28-33 km from the channels, at the start of the record: P, S and a
  hydroacoustic T phase, timed with TauP (iasp91) for the epicentral distance of every channel;
- a slow wave travelling along the fibre at 300 m/s (cable noise);
- three fin-whale-like calls (1 s, 23 -> 17 Hz) from a source 600 m off the cable;
- a 12 Hz tone, coherent along the first 2 km;
- random noise;
- a different gain on every channel (coupling to the ground varies along a cable).

Run from the repository root:

    python docs/examples/make_examples.py              # every example
    python docs/examples/make_examples.py nsd fk       # only those whose name contains one of these

The figures go to docs/images/examples/, the text outputs to docs/examples/outputs/.
Examples that need real data (S3, an EIDA node, cartopy maps) are skipped; their
placeholders are made by make_placeholders().
"""
from __future__ import annotations

import contextlib
import glob
import io
import logging
import os
import shutil
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from obspy import Trace, UTCDateTime  # noqa: E402
from obspy.geodetics import kilometers2degrees  # noqa: E402
from obspy.taup import TauPyModel  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import das_processor  # noqa: E402
from das_processor.das_io import DASDataFrame  # noqa: E402
from das_processor.das_processor import DASProcessor  # noqa: E402

IMAGES = os.path.join(ROOT, "docs", "images", "examples")
OUTPUTS = os.path.join(ROOT, "docs", "examples", "outputs")
DPI = 110

# --- the synthetic event --------------------------------------------------------------
FS = 500.0                     # Hz, before decimation
DURATION = 60.0                # s
DX = 1.0213                    # m per channel number
CHANNELS = np.arange(30000, 36000, 20)
START = pd.Timestamp("2026-04-13 08:30:00")
STATION = {"SYN1": {"latitude": 32.60, "longitude": -16.90, "channels": "HH*"}}
CABLE_LAT, CABLE_LON = 32.60, -16.90          # the cable starts here and runs east
EARTHQUAKE = {"latitude": 32.40, "longitude": -16.65, "depth": 10.0, "magnitude": 3.1}
WHALE_KM, WHALE_OFFSET_M, WHALE_CALLS = 34.5, 600.0, (30.0, 41.0, 52.0)
TONE_CHANNELS = CHANNELS[CHANNELS * DX / 1000 < 32.6]


def _call(tau):
    """A 1 s fin-whale-like downsweep, 23 -> 17 Hz."""
    inside = (tau >= 0) & (tau < 1)
    phase = 2 * np.pi * (23 * tau - 3 * tau ** 2)
    return np.where(inside, np.sin(np.pi * np.clip(tau, 0, 1)) ** 2 * np.sin(phase), 0.0)


def _wavelet(tau, f0, width):
    return np.exp(-(tau / width) ** 2) * np.sin(2 * np.pi * f0 * tau)


def channel_positions():
    """Latitude, longitude (east of the cable start) and epicentral distance (km) of every channel."""
    km = CHANNELS * DX / 1000 - 30.0                       # the cable start is channel 29375
    lat = np.full(km.shape, CABLE_LAT)
    lon = CABLE_LON + km / (111.32 * np.cos(np.radians(CABLE_LAT)))
    dlat = (lat - EARTHQUAKE["latitude"]) * 111.2
    dlon = (lon - EARTHQUAKE["longitude"]) * 111.32 * np.cos(np.radians(CABLE_LAT))
    return lat, lon, np.hypot(dlat, dlon)


def synthetic_data(seed=1):
    """The synthetic record, samples x channels, in rad."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(DURATION * FS)) / FS
    x = CHANNELS * DX                                      # m
    data = rng.normal(0, 1.0, (t.size, CHANNELS.size))

    # earthquake: P, S (TauP iasp91) and T (1.5 km/s), 10 s after the start of the record
    _, _, dist = channel_positions()
    model = TauPyModel("iasp91")
    grid = np.linspace(dist.min(), dist.max(), 8)
    tp, ts = [], []
    for d in grid:
        arr = model.get_travel_times(EARTHQUAKE["depth"], kilometers2degrees(d), ["p", "P", "s", "S"])
        tp.append(min(a.time for a in arr if a.name.lower() == "p"))
        ts.append(min(a.time for a in arr if a.name.lower() == "s"))
    tp, ts = np.interp(dist, grid, tp), np.interp(dist, grid, ts)
    origin = 0.0                                           # the record starts at the origin time
    for i in range(CHANNELS.size):
        data[:, i] += 15 * _wavelet(t - origin - tp[i], 6.0, 0.25)
        data[:, i] += 30 * _wavelet(t - origin - ts[i], 3.0, 0.5)
        data[:, i] += 10 * _wavelet(t - origin - dist[i] / 1.5, 5.0, 1.5)

    # slow wave along the fibre, 300 m/s
    tau = t[:, None] - 5.0 - (x - x[0]) / 300.0
    data += 12 * np.exp(-(tau / 1.0) ** 2) * np.sin(2 * np.pi * 3.0 * tau)

    # fin-whale-like calls, 600 m off the cable
    r = np.hypot(x - WHALE_KM * 1000, WHALE_OFFSET_M)
    for t0 in WHALE_CALLS:
        data += 8 * (WHALE_OFFSET_M / r) * _call(t[:, None] - t0 - r / 1500.0)

    # a 12 Hz tone, coherent along the first 2 km (machinery on shore)
    near = np.isin(CHANNELS, TONE_CHANNELS)
    data[:, near] += 1.5 * np.sin(2 * np.pi * 12 * t)[:, None]

    # coupling: a smooth trend along the cable and a random factor per channel
    gain = np.exp(0.5 * np.sin(np.linspace(0, 3 * np.pi, CHANNELS.size)) + rng.normal(0, 0.35, CHANNELS.size))
    return t, (data * gain).astype(np.float32)


def global_params(workdir):
    paths = {k: os.path.join(workdir, v) for k, v in {
        "figures_path": "FIGURES", "csv_out_path": "CSV", "MSEED_path": "MSEED", "SGY_path": "SGY",
        "nsd_path": "NSD", "coherence_path": "COHERENCE", "correlation_path": "CORRELATION",
        "beamforming_path": "BEAMFORMING", "events_path": "EVENTS", "coords_path": "COORDS"}.items()}
    for folder in paths.values():
        os.makedirs(folder, exist_ok=True)
    paths["coords_DAS"] = "roi_chan_lat_long_depth_dist.csv"
    return {
        "exec_params": {"network": "XX", "verbose": False, "station": "SYN1"},
        "path_params": paths,
        "channel_ranges": {                                    # ROI channels (column / roi_step)
            "all": {"channel_min": [6000], "channel_max": [7196], "channel_step": [4]},
            "three_sets": {"channel_min": [6000, 6400, 6800], "channel_max": [6200, 6600, 7000],
                           "channel_step": [4, 4, 4]},
        },
        "offset_ranges": {"31-33 km": {"offset_min": [31000], "offset_max": [33000], "offset_step": [20]},
                          "every 10": {"offset_min": [31000], "offset_max": [32000], "offset_step": [10]}},
        "station_coordinates": STATION,
        "acquisition_params": {"roi_step": 5, "dx": DX, "gauge_length": 10, "original_sample_rate": FS,
                               "sensitivity": 1, "sensitivityUnits": "rad/(strain*m)"},
        "freq_params": {"decimation_factor": [5]},
        "trace_header": {"XX": {"network": "XX", "location": "", "mseed": "D", "channel": "HSF",
                                "station_prefix": "S"}},
    }


def make_processor(workdir, data, t, chain, event="SYNTHETIC", extra=None):
    p = DASProcessor(global_params(workdir))
    index = START + pd.to_timedelta(t, unit="s")
    p.dfdas = DASDataFrame(data.copy(), index=index, columns=CHANNELS,
                           meta={"dt": 1 / FS, "dx": DX, "time": str(START), "unit": "rad"})
    p.roi_step = 5
    p.dfdas_offsets = None
    p.filemeta = {}
    p.first_chan, p.last_chan = int(CHANNELS[0]), int(CHANNELS[-1])
    p.event = event
    info = {"start_time": str(START), "end_time": str(START + pd.Timedelta(seconds=DURATION)),
            "window_in": 0, "window_duration": DURATION, "earthquake": EARTHQUAKE,
            "channel_ranges": "all", "process_chain": chain}
    info.update(extra or {})
    p.sources = {event: info}
    p.event_info = info
    return p


# --- the examples ------------------------------------------------------------------------
# name: (chain, figures to keep as {glob under the work folder: image name}, text output or None)
DECIMATE = {"operation": "decimate_dfdas", "params": {"factors": [5]}}
EXAMPLES = {
    "decimate": ([DECIMATE], {}, "decimate"),
    "bandpass": ([DECIMATE, {"operation": "bandpass_filter",
                             "params": {"freqmin": 2, "freqmax": 10, "order": 4, "taper": 0.05}}], {}, "compare"),
    "normalize": ([DECIMATE, {"operation": "normalize_traces",
                              "params": {"normalization_strategy": "rms"}}], {}, "compare"),
    "fk": ([DECIMATE, {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}}], {}, "compare"),
    "decimate_channels": ([DECIMATE, {"operation": "decimate_channels", "params": {"factor": 4}}], {}, "compare"),
    "subset": ([{"operation": "extract_channel_subset", "params": {"offset_range_key": "31-33 km"}}], {}, "subset"),
    "channel_map": ([{"operation": "extract_channel_subset", "params": {"offset_range_key": "every 10"}}],
                    {"FIGURES/*_channel_map.png": "plot_channel_map.png"}, None),
    "nsd": ([DECIMATE,
             {"operation": "calculate_nsd", "params": {"channel_range": "three_sets", "segment_s": 5}},
             {"operation": "plot_nsd", "params": {"show": False}}],
            {"FIGURES/*_NSD.png": "plot_nsd.png"}, None),
    "coherence_matrix": ([DECIMATE,
                          {"operation": "calculate_coherence_matrix",
                           "params": {"freqmin": 10, "freqmax": 14, "segment_s": 5, "channel_step": 2}},
                          {"operation": "plot_coherence_matrix", "params": {"show": False}}],
                         {"FIGURES/**/*coherence*.png": "plot_coherence_matrix.png"}, None),
    "coherence_spectrum": ([DECIMATE,
                            {"operation": "calculate_coherence_spectrum",
                             "params": {"channel_a": 30600, "channel_b": 30800, "segment_s": 5}},
                            {"operation": "plot_coherence_spectrum", "params": {"show": False}}],
                           {"FIGURES/**/*coherence*.png": "plot_coherence_spectrum.png"}, None),
    "external": ([DECIMATE,
                  {"operation": "correlate_external",
                   "params": {"signal": "EXTERNAL/hydrophone.mseed", "channel": 33000, "n_neighbours": 20,
                              "max_lag_s": 2, "freqmin": 2, "freqmax": 10}},
                  {"operation": "plot_external_correlation", "params": {"show": False}}],
                 {"FIGURES/*_xcorr_*.png": "plot_external_correlation.png"}, None),
    "autocorrelation": ([DECIMATE,
                         {"operation": "calculate_autocorrelation",
                          "params": {"max_lag_s": 3, "freqmin": 2, "freqmax": 10, "channel_step": 2}},
                         {"operation": "plot_autocorrelation", "params": {"show": False}}],
                        {"FIGURES/*_autocorr.png": "plot_autocorrelation.png"}, None),
    "beamforming": ([DECIMATE,
                     {"operation": "beamform",
                      "params": {"freqmin": 2, "freqmax": 10, "win_len_s": 2, "channel_step": 2,
                                 "geometry": "line", "slowness_max": 1.0}},
                     {"operation": "plot_beamforming", "params": {"show": False}},
                     {"operation": "plot_beamforming_map", "params": {"show": False}}],
                    {"FIGURES/*_beam_map.png": "plot_beamforming_map.png",
                     "FIGURES/*_beam.png": "plot_beamforming.png"}, None),
    "spectrogram": ([DECIMATE,
                     {"operation": "plot_channel_spectrogram",
                      "params": {"channel": 34500, "fmax": 50, "segment_s": 1, "show": False}}],
                    {"FIGURES/**/*spectrogram*.png": "plot_channel_spectrogram.png"}, None),
    "spectrograms": ([DECIMATE,
                      {"operation": "plot_channels_spectrogram",
                       "params": {"channels": [30600, 32600, 34500, 35900], "fmax": 50, "segment_s": 1,
                                  "waveforms": True, "show": False}}],
                     {"FIGURES/**/*spectrogram*.png": "plot_channels_spectrogram.png"}, None),
    "envelope": ([DECIMATE,
                  {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
                  {"operation": "bandpass_filter", "params": {"freqmin": 2, "freqmax": 10}},
                  {"operation": "calculate_hilbert_envelope", "params": {}},
                  {"operation": "plot_hilbert_envelope", "params": {"vmin": 1, "vmax": 50, "show": False}}],
                 {"FIGURES/Envelopes/env_*.png": "plot_hilbert_envelope.png"}, None),
    "whales": ([DECIMATE,
                {"operation": "detect_whales",
                 "params": {"species": "fin", "detection_mode": "auto", "detection": {"band_detect": [15, 25]},
                            "spectrogram": {"fmin": 10, "fmax": 40, "nperseg": 256, "noverlap": 224, "nfft": 512}}},
                {"operation": "bandpass_filter", "params": {"freqmin": 10, "freqmax": 40}},
                {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
                {"operation": "calculate_hilbert_envelope", "params": {}},
                {"operation": "plot_whale_envelope", "params": {"vmin": 0.7, "vmax": 2, "show": False}}],
               {"FIGURES/*whale-detections*.png": "detect_whales.png",
                "FIGURES/Envelopes/env_whales_*.png": "plot_whale_envelope.png"}, "whales"),
    "cross_correlation": ([DECIMATE,
                           {"operation": "bandpass_filter", "params": {"freqmin": 2, "freqmax": 10}},
                           {"operation": "cross_correlate", "params": {"max_lag_seconds": 5}},
                           {"operation": "plot_cross_correlation_heatmap", "params": {}},
                           {"operation": "plot_cross_correlation_lines", "params": {}}],
                          {"FIGURES/*_crosscorr.png": "plot_cross_correlation_heatmap.png",
                           "FIGURES/*_crosscorr_lines.png": "plot_cross_correlation_lines.png"}, None),
    "seismic_section": ([DECIMATE,
                         {"operation": "plot_seismic_section",
                          "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "channel_step": 3,
                                     "max_time_s": 40, "station": "SYN1"}}],
                        {"FIGURES/Seismic_Plots/*record_section*.png": "plot_seismic_section.png"}, None),
    "seismic_2d": ([DECIMATE,
                    {"operation": "plot_seismic_2d",
                     "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "max_time_s": 40,
                                "station": "SYN1"}}],
                   {"FIGURES/Seismic_Plots/*.png": "plot_seismic_2d.png"}, None),
    "seismic_zoom": ([DECIMATE,
                      {"operation": "plot_seismic_zoom",
                       "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "t_min": 5, "t_max": 30}}],
                     {"FIGURES/Seismic_Plots/*.png": "plot_seismic_zoom.png"}, None),
    "seismic_enhanced": ([DECIMATE,
                          {"operation": "plot_seismic_enhanced",
                           "params": {"start_offset_km": 30.6, "end_offset_km": 36.7, "channel_step": 3,
                                      "max_time_s": 40, "station": "SYN1"}}],
                         {"FIGURES/Seismic_Plots/*.png": "plot_seismic_enhanced.png"}, None),
    "record_sections": ([DECIMATE,
                         {"operation": "plot_record_sections",
                          "params": {"agc": True, "t_phase": True, "freqmin": 0.5, "freqmax": 20}}],
                        {"SHOWN/01.png": "plot_record_sections.png"}, None),
    "mseed": ([DECIMATE, {"operation": "dfdas_to_mseed", "params": {"write": True}}], {}, "mseed"),
    "decimate_st": ([DECIMATE, {"operation": "dfdas_to_mseed", "params": {"write": False}},
                     {"operation": "decimate_st", "params": {}}], {}, "stream"),
    "su": ([DECIMATE, {"operation": "dfdas_to_su", "params": {}},
            {"operation": "dfdas_to_su", "params": {"segy": True}}], {}, "files"),
    "csv": ([DECIMATE, {"operation": "dfdas_to_csv", "params": {}}], {}, "files"),
}


def _write_external(workdir, t, data):
    """A 'hydrophone' record: channel 33000, delayed by 0.3 s, with its own noise, at 100 Hz."""
    os.makedirs(os.path.join(workdir, "EXTERNAL"), exist_ok=True)
    i = int(np.where(CHANNELS == 33000)[0][0])
    x = np.roll(data[:, i].astype(float), int(0.3 * FS))[::5]
    x += np.random.default_rng(5).normal(0, 1.5, x.size)
    tr = Trace(x.astype(np.float32), header={"sampling_rate": FS / 5, "network": "XX", "station": "HYD",
                                             "channel": "HDH", "starttime": UTCDateTime(START.to_pydatetime())})
    tr.write(os.path.join(workdir, "EXTERNAL", "hydrophone.mseed"), format="MSEED")


def _compare(before, after, title, path):
    """Before/after image of a step that changes the data (made by this script, not the package)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, frame, label in zip(axes, (before, after), ("Before", "After")):
        values = frame.to_numpy(dtype=float)
        clip = np.nanpercentile(np.abs(values), 99)
        km = frame.columns.to_numpy() * DX / 1000
        dur = len(frame) * frame.meta["dt"]
        ax.imshow(values, aspect="auto", origin="lower", cmap="seismic", vmin=-clip, vmax=clip,
                  extent=[km[0], km[-1], 0, dur], interpolation="nearest")
        ax.set_title(label)
        ax.set_xlabel("Distance (km)")
    axes[0].set_ylabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    _copy_png(path, path)


def _text(name, p, before, workdir, log):
    out = io.StringIO()
    if name == "decimate":
        out.write(f"before: {before.shape[0]} samples x {before.shape[1]} channels, dt = {before.meta['dt']} s\n")
        out.write(f"after:  {p.dfdas.shape[0]} samples x {p.dfdas.shape[1]} channels, dt = {p.dfdas.meta['dt']} s\n")
    elif name == "subset":
        km = p.dfdas.columns.to_numpy() * DX / 1000
        out.write(f"before: {before.shape[1]} channels, {before.columns[0]}-{before.columns[-1]}\n")
        out.write(f"after:  {p.dfdas.shape[1]} channels, {p.dfdas.columns[0]}-{p.dfdas.columns[-1]} "
                  f"({km[0]:.2f}-{km[-1]:.2f} km)\n")
    elif name in ("mseed", "stream"):
        out.write(str(p.mseed_stream.__str__(extended=False)).replace("\n\n", "\n") + "\n")
    elif name == "whales":
        r = p.whale_result
        for d in r.detections:
            out.write(f"station {d['channel_label']} ({int(d['channel_label']) / 1000:.2f} km)  "
                      f"{d['datetime']:%H:%M:%S.%f}"[:-4] + f"  corr {d['corr']:.2f}  SNR {d['snr']:.1f}\n")
    if name in ("files", "mseed"):
        for f in sorted(glob.glob(os.path.join(workdir, "**", "*.*"), recursive=True)):
            rel = os.path.relpath(f, workdir)
            if rel.startswith(("EXTERNAL", "FIN_")):
                continue
            out.write(f"{rel}  ({os.path.getsize(f) / 1e6:.1f} MB)\n")
    return out.getvalue()


def _write_coordinates(workdir):
    """The channel coordinates CSV (path_params coords_path/coords_DAS)."""
    lat, lon, _ = channel_positions()
    os.makedirs(os.path.join(workdir, "COORDS"), exist_ok=True)
    pd.DataFrame({"CHANNEL": CHANNELS, "ROI_CHANNEL": CHANNELS // 5, "LATITUDE": lat, "LONGITUDE": lon,
                  "ALTITUDE": -1500.0, "AZIMUTH": 90.0, "DIP": 0.0,
                  "DISTANCE": CHANNELS * DX}).to_csv(
        os.path.join(workdir, "COORDS", "roi_chan_lat_long_depth_dist.csv"), index=False)


class _ShowCapture:
    """plt.show() saves the open figures to <workdir>/SHOWN/ (some plots only show)."""

    def __init__(self, workdir):
        self.folder = os.path.join(workdir, "SHOWN")
        self.count = 0

    def __call__(self, *args, **kwargs):
        os.makedirs(self.folder, exist_ok=True)
        for num in plt.get_fignums():
            self.count += 1
            plt.figure(num).savefig(os.path.join(self.folder, f"{self.count:02d}.png"), dpi=DPI)
            plt.close(num)


def run(name, t, data):
    chain, keep, extra = EXAMPLES[name]
    workdir = tempfile.mkdtemp(prefix=f"example_{name}_")
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        das_processor.init_whale_templates(".", prefixes=["FIN"]) if name == "whales" else None
        if name == "external":
            _write_external(workdir, t, data)
        _write_coordinates(workdir)
        p = make_processor(workdir, data, t, chain)
        before = None
        if extra in ("compare", "decimate", "subset"):
            q = make_processor(workdir, data, t, [DECIMATE] if extra == "compare" else [])
            q.run_process_chain()
            before = q.dfdas
        show, plt.show = plt.show, _ShowCapture(workdir)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                p.run_process_chain()
        finally:
            plt.show = show
        if os.environ.get("EXAMPLES_DEBUG"):
            for f in sorted(glob.glob(os.path.join(workdir, "**", "*.*"), recursive=True)):
                print("     ", os.path.relpath(f, workdir))
        made = []
        for pattern, image in keep.items():
            files = sorted(glob.glob(os.path.join(workdir, pattern), recursive=True), key=os.path.getmtime)
            if not files:
                print(f"  {name}: nothing matches {pattern}")
                continue
            _copy_png(files[-1], os.path.join(IMAGES, image))
            made.append(image)
        if extra == "compare":
            title = {"bandpass": "bandpass_filter 2-10 Hz", "normalize": "normalize_traces (rms)",
                     "fk": "fk_filter, vmin 1400 m/s",
                     "decimate_channels": "decimate_channels, factor 4"}[name]
            image = {"bandpass": "bandpass_filter.png", "normalize": "normalize_traces.png",
                     "fk": "fk_filter.png", "decimate_channels": "decimate_channels.png"}[name]
            _compare(before, p.dfdas, title, os.path.join(IMAGES, image))
            made.append(image)
        elif extra:
            text = _text(extra, p, before, workdir, None)
            with open(os.path.join(OUTPUTS, f"{name}.txt"), "w") as f:
                f.write(text)
            made.append(f"outputs/{name}.txt")
        print(f"  {name}: {', '.join(made) or 'nothing'}")
    finally:
        os.chdir(cwd)
        plt.close("all")
        shutil.rmtree(workdir, ignore_errors=True)


def _copy_png(src, dst, width=1100):
    """Copy a figure at a web-friendly size (the package saves at 300 dpi), as a 256-colour PNG."""
    from PIL import Image
    with Image.open(src) as image:
        image = image.convert("RGB")
        if image.width > 3 * image.height:          # very wide figures (record sections) stay readable
            width *= 2
        if image.width > width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        image.quantize(256, dither=Image.Dither.NONE).save(dst, optimize=True)


PLACEHOLDERS = {
    "event_map.png": "Event map (cartopy)\nfrom plot_record_sections",
    "plot_record_sections_land.png": "plot_record_sections with a land station\n"
                                     "(exec_params plot_land_station and plot_stack)",
}


def make_placeholders():
    """Grey images for the examples that need real data."""
    for name, text in PLACEHOLDERS.items():
        fig = plt.figure(figsize=(8, 4.5))
        fig.patch.set_facecolor("#e6e6e6")
        fig.text(0.5, 0.55, text, ha="center", va="center", fontsize=15)
        fig.text(0.5, 0.25, "Placeholder: to be replaced with a figure from real data",
                 ha="center", va="center", fontsize=11, style="italic", color="#555555")
        fig.savefig(os.path.join(IMAGES, name), dpi=DPI, facecolor=fig.get_facecolor())
        plt.close(fig)


def main(selection):
    logging.getLogger("das_processor").setLevel(logging.WARNING)
    os.makedirs(IMAGES, exist_ok=True)
    os.makedirs(OUTPUTS, exist_ok=True)
    t, data = synthetic_data()
    for name in EXAMPLES:
        if selection and not any(s in name for s in selection):
            continue
        try:
            run(name, t, data)
        except Exception as exc:                     # keep going: report and continue
            print(f"  {name}: FAILED: {type(exc).__name__}: {exc}")
    if not selection:
        make_placeholders()


if __name__ == "__main__":
    main(sys.argv[1:])
