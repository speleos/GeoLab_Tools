# das-processor

Tools for processing Distributed Acoustic Sensing (DAS) data recorded with OptoDAS interrogators: cut an event window out of continuous HDF5 files, decimate it, export it to MiniSEED / CSV / HDF5, build StationXML, detect baleen whale calls, and produce record sections, spectrograms and other plots.

Work is organised around **events**. An event is a dictionary in `sources.py` that says *what* to cut (time window, channels, location) and, optionally, *which processing steps* to run on it (the **process chain**). You can also skip the process chain and drive the processor yourself, step by step (see [Processing without a process chain](#processing-without-a-process-chain)).

## Contents

1. [Installation](#installation)
2. [Quick start](#quick-start)
3. [The configuration files](#the-configuration-files)
4. [Defining an event with processing steps](#defining-an-event-with-processing-steps)
5. [Running events](#running-events)
6. [Other event modes](#other-event-modes)
7. [Processing without a process chain](#processing-without-a-process-chain)
   - [Examples of every operation](docs/examples.md) (separate page, with figures)
8. [Whale call detection](#whale-call-detection)
9. [Output files and logs](#output-files-and-logs)
10. [Logging and verbosity](#logging-and-verbosity)
11. [Command line](#command-line)
12. [Troubleshooting](#troubleshooting)
13. [Development](#development)
14. [Version history](#version-history)
15. [License and credits](#license-and-credits)

## Installation

Requires Python 3.10 or newer.

```bash
pip install git+https://github.com/speleos/GeoLab_Tools.git
```

The event map drawn with the record sections needs cartopy, an optional extra:

```bash
pip install "das-processor[maps] @ git+https://github.com/speleos/GeoLab_Tools.git"
```

Without it the record sections are still drawn, with a warning that the map was skipped.

For development (editable install, plus `pytest`, `build` and `twine`):

```bash
git clone https://github.com/speleos/GeoLab_Tools.git
cd GeoLab_Tools
pip install -e ".[dev]"
python -m unittest discover -s tests      # see Development
```

## Quick start

**1. Create the configuration files** in the folder where you will work:

```bash
das-processor init
```

or from Python:

```python
from das_processor import init_config
init_config()          # creates defaults.py and sources.py if they do not exist
```

Existing files are never overwritten (use `init_config(overwrite=True)` to reset them).

**2. Edit them.** In `defaults.py` set your data paths, channel ranges and station coordinates. In `sources.py` define the events you want to process.

If you already have a `sources.py` from a version before 0.4.0, convert it once with `das-processor convert-sources` (see [Converting an older `sources.py`](#converting-an-older-sourcespy)).

Whale-call detection (optional) needs a template file in the folder where you run it; `init_whale_templates()` copies the bundled one (`FIN_100Hz.txt`), see [Whale call detection](#whale-call-detection).

**3. Run** (a complete script is shown in [Running events](#running-events)):

```python
from das_processor import *
from sources import sources
from defaults import *          # or import the names you need, see below

DAS = process_events(["MY_EVENT"], global_params)   # returns the processor of the last event
DAS.dfdas                                           # the loaded data
```

## The configuration files

`defaults.py` and `sources.py` are plain Python files that live in **your** working folder, not inside the package. Edit them freely.

### `defaults.py`

| Name | Contents |
|---|---|
| `path_params` | Folders for raw data (`experiment_path`, `DAS_data_path`), cut events (`events_path`), MiniSEED output (`MSEED_path`), figures (`figures_path`), coordinate tables, the elevation grid for the event map (`bathymetry_grid`) and so on |
| `channel_ranges` | Named channel selections: lists of `channel_min`, `channel_max`, `channel_step` (in units of the ROI step). Events refer to them by name |
| `offset_ranges` | Named offset selections (used by `extract_channel_subset`) |
| `freq_params` | Default `decimation_factor` and land-station filter limits |
| `acquisition_params` | OptoDAS defaults: `roi_step`, `gauge_length`, `dx`, `overlap`, `gps_status`, sensitivity, `original_sample_rate`. Updated from the file headers while loading |
| `trace_header` | Network metadata per network code (`'5V'`, `'3X'`, ...) used for MiniSEED headers and StationXML |
| `station_coordinates` | Land/reference stations, with `latitude` and `longitude` (and `channels`) |
| `clock_offset` | Clock correction in seconds, applied to events where `GPS` is `False` |

### `sources.py`

Defines one dictionary called `sources`, with one entry per event. See the next section. The template from `das-processor init` lists the fields at the top and has an example event for each kind of processing; together their process chains use every analysis and plot of the package. Copy the one closest to what you need, and change its times, channel range and parameters:

| Event | Mode | Process chain |
|---|---|---|
| `EQ_20260413` | load (earthquake) | Decimation; `plot_seismic_section`; SU and SEG-Y files (`dfdas_to_su`); spectrograms of one channel and of four channels; coherence spectrum of two channels and coherence matrix; autocorrelation; beamforming along the cable (`geometry="line"`) with both plots |
| `NOISE` | load | Ambient noise: decimation; noise spectral density (`calculate_nsd`, `plot_nsd`); then `normalize_traces` and the spectrograms of four normalised channels |
| `WHALES` | load | Decimation; fin whale call detection (`detect_whales`). Needs the call template in the working folder (`init_whale_templates()`) |
| `WHALES_ENVELOPE` | load | Decimation; `detect_whales` (fin); `bandpass_filter` (10-40 Hz); `fk_filter` (above 1400 m/s); `calculate_hilbert_envelope`; `plot_whale_envelope`. See [Detections on the envelope](#detections-on-the-envelope) |
| `EXTERNAL_CORRELATION` | load | `correlate_external` with an external MiniSEED file (a hydrophone, say: replace the placeholder path), then `plot_external_correlation` |
| `EQ_RECORD_SECTION` | load (earthquake) | Decimation; `plot_record_sections` with AGC and the T phase (and the location map); `plot_seismic_enhanced`, `plot_seismic_zoom`, `plot_seismic_2d`; then `fk_filter` and `plot_seismic_section` of the filtered data |
| `EQ_FK_ENVELOPE` | load (earthquake) | Decimation; `fk_filter` (above 1400 m/s); `calculate_hilbert_envelope`; `plot_hilbert_envelope`. See [Envelope](#envelope) |
| `EQ_BANDPASS_ENVELOPE` | load (earthquake) | Decimation; `bandpass_filter` (2-10 Hz); `calculate_hilbert_envelope`; `plot_hilbert_envelope` |
| `EQ_FK_BANDPASS_ENVELOPE` | load (earthquake) | Decimation; `fk_filter` (above 1400 m/s); `bandpass_filter` (2-10 Hz); `calculate_hilbert_envelope`; `plot_hilbert_envelope` |
| `cross_correlation` | load | Four hours, decimated by 100; `cross_correlate` against a reference channel, with the heatmap and line plots |
| `DECIMATE_MSEED` | time_lapse | 13 days in one-day windows: decimation and one MiniSEED file per channel |
| `S3 download` | s3_download | Downloads the raw files of an interval from S3 |
| `DECIMATE-MSEED-MSEED` | load | MiniSEED per channel, one MiniSEED file with all traces, and StationXML |
| `DELETE_RAW` | delete_data | Lists the raw files of an interval (a dry run) |
| `SUBSET` | load | `extract_channel_subset` of an `offset_ranges` entry, saved as HDF5 (`save_dfdas_file`) and CSV (`dfdas_to_csv`) |

Some steps change the data in place (`decimate_dfdas`, `decimate_channels`, `bandpass_filter`, `normalize_traces`, `fk_filter`, `extract_channel_subset`), so the steps after them see the changed data; and a step that fails stops the rest of its event. That is why normalisation, the f-k filter and the steps that need files of your own (whale templates, an external record) sit in events of their own or at the end of a chain.

## Defining an event with processing steps

Add an entry to `sources` in `sources.py`. The key is the event name:

```python
sources = {
    "STATIONXML_20260413": {
        "start_time": "2026-04-13T00:00:00",
        "earthquake": {"latitude": 31.51, "longitude": -16.21, "depth": 0.0, "magnitude": 2.3},
        "window_in": 0,
        "window_duration": 30,
        "GPS": True,
        "channel_ranges": "mseed_A",
        "DAS_data_path": "/mnt/DOMLUIZ/DATA_dphi",
        "mseed_output_path": "/tmp/mseed",

        "process_chain": [
            {"operation": "decimate_dfdas", "params": {"factors": [2]}},
            {"operation": "dfdas_to_mseed", "params": {"write": "channels"}},
        ],
    },
}
```

### Event fields

| Field | Meaning |
|---|---|
| `start_time` | Reference time, ISO format. For an earthquake this is the origin time; for any other event it is the start of the window |
| `earthquake` | Optional. Makes the event an earthquake: a dict with `latitude`, `longitude`, `depth` (km) and `magnitude`, and optionally `local` (see below). The P arrival is computed with TauP at `exec_params["station"]` and the window is cut around it. Without it the window is `start_time - window_in` |
| `type` | Optional. The types `"spectrogram"`, `"whales"` and `"spectrogram_currents"` always read the raw files for the window; other events first look for a prepared `<event>.hdf5` in `events_path` (for `time_lapse`, one file per window) |
| `window_in` | Seconds to include **before** the P arrival (earthquakes) or before `start_time` (other events). Default 0 |
| `window_duration` | Seconds to include after that point. Total length is `window_in + window_duration`. For `mode: "time_lapse"` it is the duration of each temporal slice, and processing is repeated until `end_time` is reached |
| `end_time` | Reference time, ISO format. For `mode: "time_lapse"` this marks the end of the last slice of length `window_duration` to be processed |
| `GPS` | `True` if the interrogator clock was GPS-locked. If `False`, `clock_offset` is applied to the start time, unless the file header shows the GPS was locked after all (status 0) |
| `channel_ranges` | Name of an entry in `channel_ranges` in `defaults.py`. Validated at start-up: unknown names raise an error |
| `DAS_data_path` | Folder with the raw files (sub-folders named `YYYYMMDD`). Overrides `path_params["experiment_path"]` for this event only |
| `mseed_output_path` | Overrides `path_params["MSEED_path"]` for this event |
| `events_path` | Overrides `path_params["events_path"]` (where the cut event HDF5 is cached) |
| `save_DAS_event` | `True`/`False` overrides `exec_params["save_DFDAS"]` for this event, but does not overwrite existing files |
| `mode` | Optional. See [Other event modes](#other-event-modes). Leave out (or use `"load"`) for a normal event |
| `process_chain` | Optional list of processing steps (below) |

Path overrides are applied while the event runs and restored afterwards, so events with different data folders can be processed in one call.

In the `earthquake` dict, `local` (`True`/`False`) sets whether the record-section plots treat the earthquake as local. Without it, earthquakes closer than 100 km to `exec_params["station"]` are local.

`validate_sources(sources)` checks every event and returns `{event: [problems]}` (empty when all are valid). `process_events` checks the events it is asked to run before it starts.

### Converting an older `sources.py`

The tool also updates process-chain steps whose operation was renamed or replaced (below).

Before version 0.4.0 an earthquake was marked with `"type": "seismic"`, with `latitude`, `longitude`, `depth`, `magnitude` (and `local`) at the top level of the event, and many events also had `"mode": "seismic"`. Such files still run, with a deprecation warning for each event, and `validate_sources` reports them. Convert them once:

```bash
das-processor convert-sources sources.py --dry-run   # show the changes as a diff, write nothing
das-processor convert-sources sources.py             # convert; the original is kept as sources.py.bak
das-processor convert-sources old.py -o sources.py   # write the result to another file
```

or from Python:

```python
from das_processor import convert_sources
result = convert_sources("sources.py")      # dry_run=True, output=..., backup=False also work
print(result.report())
```

What the conversion does:

| Old | New |
|---|---|
| `"type": "seismic"` (or any type starting with `seismic`) with the four fields | `"earthquake": {"latitude": ..., "longitude": ..., "depth": ..., "magnitude": ..., "local": ...}`; the fields and `type` are removed |
| `"mode": "seismic"` | removed (the default mode, `"load"`, does the same) |
| `"type": "seismic"` next to an `earthquake` dict | removed |
| process-chain step `"operation": "plot_spectrogram"` (removed in 0.4.11), `"params": {"freq_type": ...}` | `"operation": "plot_channel_spectrogram"`, `"params": {"band": ...}` (the same band of `exec_params["spectrogram_freq_params"]`; without `channel`, the first loaded channel, as before) |

The file is edited in place as text: comments, spacing and all other fields stay as they were, and a comment that sat on a moved field's line is kept on the `earthquake` line. Before writing, the tool checks that the new file parses and holds exactly the converted events. A file that needs no change is not rewritten, so running it twice is safe.

#### Automatic update

You usually do not need to run the tool yourself. `load_config()` and `create_global_params(defaults, sources, exec_params)` check the `sources.py` they are given (for `create_global_params`, the file behind the imported `sources` module). If it uses an outdated layout, it is converted in place and a warning lists the changes:

```
WARNING: sources.py used an outdated layout and was updated to the current one. The original is saved as sources.py.bak.
WARNING:   'EQ': removed "mode": "seismic"; latitude, longitude, depth, magnitude, local moved into "earthquake"; removed "type": 'seismic'; operation plot_spectrogram -> plot_channel_spectrogram (freq_type -> band)
```

The run then goes on with the converted events, and the imported module's `sources` is replaced by them. If `sources.py.bak` already exists, the backup is time-stamped (`sources.py.20261215-103000.bak`), so an earlier backup is never overwritten. A file that cannot be checked (a syntax error, or `sources` built by code rather than written as a `{...}` literal) is left alone, with a warning. To do the same check from Python:

```python
from das_processor import update_sources
update_sources("sources.py")          # backup=False keeps no copy; returns the Conversion, or None
```

It does not guess. These cases are listed under "Left unchanged" and need a decision:

- an event with `type: "seismic"` but not all four fields;
- an event that is not an earthquake but has `latitude`, `magnitude`, `local`... Those fields were never used for such events: put them in an `earthquake` dict if the window should be cut at the P arrival, or delete them.

### The process chain

`process_chain` is a list of steps run **in order** on the loaded data, each step acting on `DAS.dfdas` in place. Each step has the name of a `DASProcessor` method and its arguments:

```python
{"operation": "<method name>", "params": {"<argument>": <value>, ...}}
```

Rules:

- `operation` can be any method of `DASProcessor`. Unknown names are logged as a warning and skipped.
- `params` are passed as keyword arguments. Keys that the method does not accept are **silently dropped**, so check spelling.
- If the method has an `event` or `suffix` argument you do not need to supply it: the current event name and the window suffix are filled in automatically. Steps that write files use the suffix in the file names, so the windows of a `time_lapse` event do not overwrite each other.
- Order matters. For example, decimate before converting to MiniSEED.

Commonly used operations:

| Operation | Main arguments | What it does |
|---|---|---|
| `decimate_dfdas` | `factors` (list, e.g. `[2]` or `[5, 2]`) | Anti-aliased decimation of `dfdas`. Without `factors`, uses `freq_params["decimation_factor"]` |
| `decimate_channels` | `factor` (2), `first` | Spatial decimation: keeps one trace in `factor` of `dfdas`, in place, from the first loaded channel or the channel number `first`. The channel numbers and `dx` are kept; traces are selected without a spatial filter, so slow waves can alias |
| `bandpass_filter` | `freqmin`, `freqmax`, `order` (4), `taper` (0.05) | Zero-phase Butterworth band-pass of `dfdas`, in place (one corner: a high- or low-pass); channels with NaN are left unchanged; the filter is recorded in `dfdas.meta["filters"]` |
| `normalize_traces` | `normalization_strategy` (`"rms"`, default, or `"std"`) | Divides every channel by its own RMS or standard deviation (NaNs ignored); all-zero or all-NaN channels are left unchanged. The data become dimensionless, so export float, not int32, MiniSEED afterwards |
| `calculate_nsd` | `channel_range`, `segment_s` (10), `overlap` (0.5), `window` (`"hann"`), `percentiles` (`[10, 90]`), `output_dir`, `write` (True) | Noise spectral density per channel set, one file per set; returns the files (the tables with `write=False`); see [Noise spectral density](#noise-spectral-density) |
| `plot_nsd` | `nsd`, `labels`, `statistic`, `band`, `filename`, `title`, `xlim`, `ylim` | Plots NSD files or tables in one figure, one colour each; without `nsd`, the last `calculate_nsd` |
| `calculate_coherence_matrix` | `channel_range`, `channel_step` (1), `freqmin`, `freqmax`, `segment_s` (10), `overlap` (0.5), `window`, `write` (True) | Coherence between every pair of channels, averaged over a band; returns the matrix as a DataFrame; see [Coherence matrix](#coherence-matrix) |
| `plot_coherence_matrix` | `matrix`, `filename`, `title`, `distance` (True), `cmap` | Plots a coherence matrix (default: the last one) against cable distance |
| `calculate_coherence_spectrum` | `channel_a`, `channel_b`, `segment_s` (10), `overlap` (0.5), `window`, `confidence` (0.95), `write` (True) | Coherence between two channels against frequency, with phase and significance level; see [Coherence matrix](#coherence-matrix) |
| `plot_coherence_spectrum` | `spectra`, `labels`, `filename`, `title`, `log_frequency`, `phase`, `xlim` | Plots one or more coherence spectra in one figure |
| `correlate_external` | `signal`, `channel`, `n_neighbours` (0), `max_lag_s` (1), `freqmin`, `freqmax`, `absolute` (True), `trace_id`, `write` (True) | Correlates channels around `channel` with an external record and returns the best channel; see [Correlation with an external signal](#correlation-with-an-external-signal) |
| `plot_external_correlation` | `result`, `filename`, `title`, `distance` | Plots the last (or a given) `correlate_external` result |
| `calculate_autocorrelation` | `max_lag_s`, `channel_range`, `channel_step` (1), `freqmin`, `freqmax`, `segment_s`, `write` (True) | Autocorrelation of each channel up to `max_lag_s`; see [Autocorrelation](#autocorrelation) |
| `plot_autocorrelation` | `acf`, `filename`, `title`, `distance`, `cmap` | Plots autocorrelations against lag and cable distance |
| `beamform` | `freqmin`, `freqmax`, `win_len_s` (2), `win_frac` (0.5), `slowness_max` (1), `slowness_step` (0.02), `method` (`"bartlett"`), `geometry` (`"coords"`), `channel_range`, `channel_step`, `prewhiten`, `write`, `keep_maps` (True) | Sliding-window f-k beamforming with ObsPy; see [Beamforming](#beamforming) |
| `plot_beamforming` | `table`, `filename`, `title` | Plots beamforming results against time |
| `plot_beamforming_map` | `maps`, `window`, `filename`, `title`, `velocities` | 2-D beamforming plot: the slowness plane, or slowness along the cable against time |
| `dfdas_to_mseed` | `write`, `format`, `dType`, `decimate`, `filename`, `stationXML` | Converts to an ObsPy `Stream` and optionally writes MiniSEED |
| `dfdas_to_csv` | `params` | Saves the decimated data to CSV |
| `dfdas_to_su` | `filename`, `byte_order`, `fldr`, `coordinates`, `segy` | Writes Seismic Unix, or SEG-Y with `segy=True`, with the cable distance in the headers; see [Seismic Unix and SEG-Y output](#seismic-unix-and-seg-y-output) |
| `save_dfdas_file` | `params` | Saves `dfdas` to HDF5 |
| `extract_channel_subset` | `offset_range_key` | Keeps the channels of a named entry in `offset_ranges` |
| `fk_filter` | `vmin`, `vmax`, `sigma`, `taper`, `dtype` | Apparent-velocity (frequency-wavenumber) pass filter on `dfdas`, in place |
| `plot_seismic_section` / `plot_seismic_2d` / `plot_seismic_zoom` / `plot_seismic_enhanced` | `channel_step`, `start_offset_km`, `end_offset_km`, `max_time_s`, `scale_factor`, ... | Quick record sections of the loaded `dfdas` (use travel-time phases, so they expect an earthquake). `plot_seismic_enhanced` draws three panels titled with the event name: AGC-normalised wiggles, a heatmap and the stacked trace, band-passed 0.5-20 Hz, with P, S and T marks |
| `plot_channel_spectrogram` | `channel`, `segment_s`, `overlap`, `window`, `fmin`, `fmax`, `freqmin`, `freqmax`, `band`, `log_frequency`, `vmin`, `vmax`, `cmap` | Spectrogram of any loaded channel under its waveform; see [Spectrogram of a channel](#spectrogram-of-a-channel) |
| `plot_channels_spectrogram` | `channels`, `n_channels` (4), `common_scale` (True), `waveforms` (False), and those of `plot_channel_spectrogram` | Spectrograms of several channels in one figure; see [Spectrograms of several channels](#spectrograms-of-several-channels) |
| `calculate_hilbert_envelope` | `params` (`envelope_cmap`, `envelope_vmin`, `envelope_vmax` for the plot) | Envelope of every channel (Hilbert transform along time), divided by the channel's median; kept in `DAS.hilbert_envelope`; see [Envelope](#envelope) |
| `plot_hilbert_envelope` | `data`, `filename`, `title`, `cmap`, `vmin`, `vmax`, `log` (True) | Image of the envelope against cable distance and time |
| `cross_correlate`, `plot_cross_correlation_heatmap`, `plot_cross_correlation_lines` | `reference` (fibre channel number, as in the `dfdas` columns), `max_lag_seconds`, ... | Cross-correlation of all channels and plots (`<figures_path>/<event>_crosscorr[_lines].png/.pdf`) |
| `plot_record_sections` | `dataset`, `agc`, `agc_window_s`, `t_phase`, `freqmin`, `freqmax` | Cable record section with theoretical phase curves; with `exec_params["plot_land_station"]` the land station is drawn beside it, and with `plot_stack` as well, four stacks of cable traces. See [Record section options](#record-section-options) |
| `detect_whales` | `species`, `template`, `detection_mode`, `detection`, `spectrogram`, ... | Baleen whale call detection; see [Whale call detection](#whale-call-detection) |
| `plot_whale_envelope` | `cmap`, `vmin`, `vmax`, `log`, `mark_channel`, `filename`, `title` | The envelope image beside the spectrogram of the whale-detection channel, with the detections; see [Detections on the envelope](#detections-on-the-envelope) |
| `download_waveform_data` | `station_code`, `starttime`, `endtime`, `network`, `channel`, ... | Download land-station waveforms from an EIDA node |

Use `help(DASProcessor.<method>)` for the full list of arguments. **[docs/examples.md](docs/examples.md)** has an example of every operation: the steps, the figure or file it makes, and what to look for, from synthetic data.

#### Record section options

`plot_record_sections` can do what `plot_seismic_enhanced` does, on the full record section (TauP phase curves per trace, land-station and stack panels, EPS/PDF output):

| Argument | Default | Effect |
|---|---|---|
| `agc` | `False` | Automatic gain control: each cable trace is divided by its running RMS and clipped to ±3, so weak arrivals far along the cable show as clearly as strong ones. Applied to copies; `DAS.mseed_stream` keeps its amplitudes |
| `agc_window_s` | `2.0` | Length of the AGC window, in seconds |
| `t_phase` | `False` | Adds the hydroacoustic T phase: 1.5 km/s over each trace's epicentral distance |
| `freqmin`, `freqmax` | 0.5-30 Hz (local), 0.01-0.1 Hz (otherwise) | Band-pass of the cable traces. `plot_seismic_enhanced` uses 0.5-20 Hz |

`exec_params["plot_section_colour"]` fills the wiggles (the enhanced plot's heatmap) and `plot_stack` adds stacked traces. The equivalent of the enhanced plot is:

```python
{"operation": "plot_record_sections",
 "params": {"agc": True, "t_phase": True, "freqmin": 0.5, "freqmax": 20}},
```

#### Event map

`plot_record_sections` also draws a location map with cartopy, the Python version of the `plot_GMTmap.sh` GMT script. The GMT script is still run as before (`./plot_GMTmap.sh <lon> <lat> "<magnitude> <depth>km" <event>_map.ps`, from the working folder; its output is logged with `verbose`), so both maps are made when the script is there. The cartopy map shows:

- the epicentre as a star, labelled with magnitude and depth;
- the DAS cable as a red line, taken from the coordinates of the plotted traces;
- `exec_params["station"]` and `["land_station"]` as red diamonds;
- the coastline, and the bathymetry and topography from `path_params["bathymetry_grid"]` with a "Depth/Altitude (m)" colour bar. Without a grid, land and sea are drawn in plain colours.

It is saved as `<figures_path>/<event>_map[_suffix].pdf` and `.png`.

| Setting | Default | Effect |
|---|---|---|
| `exec_params["plot_map"]` | `True` | `False` skips the map |
| `exec_params["map_extent"]` | fitted to the epicentre, stations and cable | `[lon_min, lon_max, lat_min, lat_max]` |
| `path_params["bathymetry_grid"]` | `None` | netCDF elevation grid: GEBCO (netCDF4) or a GMT `.grd` (variables `lon`/`lat`/`elevation` or `x`/`y`/`z`). Only the part inside the map is read |

The first map downloads the Natural Earth coastlines, so it needs internet access once. If cartopy is missing or the map fails, a warning is logged and the record section is still saved. To draw a map on its own:

```python
from das_processor import plot_event_map
plot_event_map("FIGURES/EQ_map", {"latitude": 31.51, "longitude": -16.21, "depth": 10, "magnitude": 2.7},
               stations={"FIMU": (32.299, -16.627)}, grid_path="/data/GEBCO_2023_sub_ice_topo.nc")
```

#### Seismic Unix and SEG-Y output

`dfdas_to_su` writes the loaded `dfdas` as a Seismic Unix (SU) file, one trace per channel, to `<SGY_path>/<event><suffix>.su` (or `filename`). For a `time_lapse` event every window gets its own file. The data are float32, little-endian by default (`byte_order=">"` for big-endian); xzplot and ObsPy detect the byte order.

| Header words | Contents |
|---|---|
| `offset` | distance along the cable: channel x `dx`, in whole metres |
| `f2`, `d2` | first cable distance and channel spacing, in metres (used by `suximage`, `suxwigb`...). `d2` is 0 when the channels are not evenly spaced |
| `tracf`, `cdp` | DAS channel number |
| `tracl`, `tracr` | 1, 2, ... n; `ntr` = n |
| `fldr`, `ep` | the `fldr` argument (default 1) |
| `ns`, `dt`, `d1` | samples per trace, sample interval in microseconds and in seconds |
| `year`, `day`, `hour`, `minute`, `sec`, `timbas` | start of the window (UTC, `timbas` = 4), to the whole second |
| `delrt`, `f1` | the milliseconds of the start time (in ms and in s), as `sac2su` does |
| `gx`, `gy`, `gelev` | channel longitude and latitude in 0.01 arc seconds (`counit` = 2, `scalco` = -100) and elevation in metres (`scalel` = 1), from the coordinates CSV (`coords_path`/`coords_DAS`). 0 for channels not in the file |
| `sx`, `sy`, `sdepth` | for an earthquake: epicentre (0.01 arc seconds) and depth in metres |
| `trid`, `duse` | 1 (seismic data, production) |

`ns` and `dt` are 16-bit words: a trace holds at most 65535 samples (cut a shorter window, decimate, or use a `time_lapse` event), and a sample interval above 65.535 ms is written as `dt` = 0 with the value in `d1`.

With `segy=True` the file is SEG-Y rev 1, `<SGY_path>/<event><suffix>.sgy`:

- a 3200-byte EBCDIC textual header with the event, start time, channels, cable distance, sampling and the meaning of the header words (and the earthquake, if any);
- a 400-byte binary header: sample interval, samples per trace, data format 5 (32-bit IEEE float), metres, revision 1, fixed-length traces;
- the traces, big-endian, with the same header words as the SU file except the SU-only ones (`d1`, `f1`, `d2`, `f2`, `ntr`), which are 0 because SEG-Y uses those bytes for other words. The cable distance is in `offset`.

`das_processor.su` has `write_su`, `read_su`, `write_segy` and `read_segy` for other uses.

```python
{"operation": "decimate_dfdas", "params": {"factors": [5]}},
{"operation": "dfdas_to_su", "params": {}},          # SGY/<event>.su
{"operation": "dfdas_to_su", "params": {"segy": True}},   # SGY/<event>.sgy
```

#### Spectrogram of a channel

`plot_channel_spectrogram(channel, ...)` draws the waveform of one channel and, below it, its spectrogram: the power spectral density of overlapping segments (`scipy.signal.spectrogram`) in dB relative to 1 (data unit)²/Hz, against UTC time. It works for any loaded channel (the nearest one, with a warning, if `channel` is not loaded; without `channel`, the first loaded one).

- **Resolution:** `segment_s` sets the segment length, and so the frequency resolution (1/`segment_s`) against the time resolution. The default gives about 200 segments over the record (a power of two of at least 64 samples). `overlap` (0.5) and `window` (`"hann"`) as usual.
- **Display:** `fmin`/`fmax` limit the frequency axis (default up to Nyquist), `log_frequency=True` makes it logarithmic, and the colours span the 2nd to 99.8th percentiles of the dB values shown unless `vmin`/`vmax` are given.
- **Filtering:** `freqmin`/`freqmax` band-pass the record (zero phase, after detrending and tapering) before the waveform and the spectrogram are drawn.
- **Named bands:** `band` names an entry of `exec_params["spectrogram_freq_params"]`, e.g. `{"whales": {"fmin": 10, "fmax": 40}, "all": {"fmin": 0.01, "fmax": "nyquist"}}`; its limits become the band-pass and the frequency axis unless `freqmin`/`freqmax` or `fmin`/`fmax` are given.
- **MiniSEED input:** `stream="mseed"` uses `self.mseed_stream` (built by `dfdas_to_mseed`, possibly decimated) instead of `self.dfdas`; an ObsPy `Stream` or `Trace`, or the path of a MiniSEED file, can also be given. Without a loaded DataFrame, `self.mseed_stream` is used automatically. The trace of `channel` is found from `stats.distance` (or the numeric station code, for a file read back) and the channel spacing, the nearest one with a warning; without `channel`, the first trace. The sampling rate and start time come from the trace, and integer (scaled) data are labelled counts. The file name gets `_mseed` before `_ch<channel>`, and `self.channel_spectrogram["trace"]` holds the trace id.

`plot_spectrogram` was removed in 0.4.11. `das-processor convert-sources` rewrites its process-chain steps as `plot_channel_spectrogram`, with `freq_type` renamed `band` (see [Converting an older `sources.py`](#converting-an-older-sourcespy)).

The figure goes to `<figures_path>/<event><suffix>_spectrogram_ch<channel>.png` and `.pdf`; the frequencies, segment times (s) and PSD are kept in `self.channel_spectrogram`. `das_processor.spectrogram` has `compute_spectrogram` and `plot_spectrogram` for any record.

```python
DAS.plot_channel_spectrogram(5000, segment_s=4, fmax=50)
DAS.plot_channel_spectrogram(5000, segment_s=20, fmin=0.05, fmax=5, log_frequency=True, freqmin=0.05)
```

```python
{"operation": "plot_channel_spectrogram", "params": {"channel": 5000, "segment_s": 4}},
```

#### Spectrograms of several channels

`plot_channels_spectrogram(channels, ...)` puts the spectrograms of several channels in one figure, one panel per channel, sharing the time and frequency axes, so a signal can be followed along the cable. By default all panels share one colour scale (and one colour bar), so levels can be compared between channels; `common_scale=False` gives each panel its own. `waveforms=True` adds each channel's waveform in a small panel above its spectrogram. Without `channels`, `n_channels` (4) channels are taken, evenly spaced over the loaded ones.

All the other options are those of `plot_channel_spectrogram`: `segment_s`, `overlap`, `window`, `fmin`/`fmax`, `log_frequency`, `freqmin`/`freqmax`, `band`, `vmin`/`vmax`, and `stream` to read the MiniSEED stream instead of `self.dfdas`. The figure goes to `<figures_path>/<event><suffix>_spectrogram_ch<first>-ch<last>.png` and `.pdf` (with `_mseed` for a stream), and the spectrograms to `self.channels_spectrogram` (`channels`, `frequencies`, `times`, `psd`, each a list with one item per channel). `das_processor.plot_spectrograms(records, fs, labels=...)` does the same for any list of records.

```python
DAS.plot_channels_spectrogram([4000, 5000, 6000], segment_s=4, fmax=50)
DAS.plot_channels_spectrogram(n_channels=6, band="whales", waveforms=True, stream="mseed")
```

```python
{"operation": "plot_channels_spectrogram", "params": {"channels": [4000, 5000, 6000], "segment_s": 4}},
```

#### Envelope

`calculate_hilbert_envelope()` computes the envelope of every channel: the magnitude of its analytic signal (Hilbert transform along time), divided by the channel's median envelope. A value of 1 is then the channel's typical level and 2 twice it, so channels with different sensitivities or coupling can be compared, and arrivals stand out as they move along the cable. The result has the index and channels of `DAS.dfdas` and is kept in `DAS.hilbert_envelope`.

`plot_hilbert_envelope()` draws it as an image, cable distance (km) against time (s) from the start of the record, on a logarithmic colour scale from `vmin` (0.7) to `vmax` (2) in `cmap` (`"Greys"`). There is no colour bar: the values are ratios to each channel's median, so 1 is the channel's typical level and the scale is the same for every figure with the same `vmin` and `vmax`. The colours can also be set as `params` of `calculate_hilbert_envelope` or as `exec_params["envelope_cmap"]`, `["envelope_vmin"]` and `["envelope_vmax"]`. The figure goes to `<figures_path>/Envelopes/env_<event><suffix>.png` and `.pdf`.

The envelope follows whatever energy is in the data, so filter first to look at one kind of wave. The template event `EQ_FK_ENVELOPE` removes waves slower than 1400 m/s along the cable with `fk_filter` (cable noise, slow surface and water waves) before the envelope:

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
    {"operation": "calculate_hilbert_envelope", "params": {}},
    {"operation": "plot_hilbert_envelope", "params": {"vmin": 0.7, "vmax": 2, "cmap": "Greys"}},
],
```

Note: the f-k filter acts on the apparent (phase) velocity along the cable; `vmax` adds an upper limit, and `taper` reduces the leakage from the edges of the record.

To select a frequency band instead, put `bandpass_filter` before the envelope, as in the template event `EQ_BANDPASS_ENVELOPE`:

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "bandpass_filter", "params": {"freqmin": 2, "freqmax": 10, "order": 4, "taper": 0.05}},
    {"operation": "calculate_hilbert_envelope", "params": {}},
    {"operation": "plot_hilbert_envelope", "params": {"vmin": 0.7, "vmax": 2, "cmap": "Greys"}},
],
```

`bandpass_filter` is a zero-phase Butterworth filter (`scipy.signal.sosfiltfilt`, so the effective order is twice `order`), applied after removing each channel's mean and tapering `taper` of the record at each end. With only `freqmin` it is a high-pass, with only `freqmax` a low-pass. It changes `DAS.dfdas`, so every later step of the chain sees the filtered data.

The two filters can be combined. In the template event `EQ_FK_BANDPASS_ENVELOPE`, `fk_filter` removes the waves slower than 1400 m/s, then `bandpass_filter` keeps the 2-10 Hz band of what is left, so the envelope shows only the fast waves in that band:

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [5]}},
    {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
    {"operation": "bandpass_filter", "params": {"freqmin": 2, "freqmax": 10, "order": 4, "taper": 0.05}},
    {"operation": "calculate_hilbert_envelope", "params": {}},
    {"operation": "plot_hilbert_envelope", "params": {"vmin": 0.7, "vmax": 2, "cmap": "Greys"}},
],
```

Both filters are linear, so their order matters little: only the tapers at the edges of the record differ.

#### Noise spectral density

`calculate_nsd` computes the noise spectral density (NSD) of every loaded channel: the square root of its power spectral density (Welch's method, `segment_s`-long segments, frequency resolution 1/`segment_s`), in data units/sqrt(Hz).

The channels are split into sets by a `channel_ranges` entry of `defaults.py`, given as `channel_range` (default: the event's `channel_ranges`). Each `channel_min`/`channel_max`/`channel_step` triplet is one set: the loaded channels between its min and max, thinned to its step when the data are denser. For example, with

```python
"spectrogram": {"channel_min":  [200, 1200, 2200],
                "channel_max":  [305, 1205, 2205],
                "channel_step": [10,  1,    1   ]},
```

`calculate_nsd(channel_range="spectrogram")` writes three files. Each file is `<nsd_path>/<event><suffix>_NSD_<channel_range>_<min>-<max>.csv` (`path_params["nsd_path"]`, default `./NSD/`; `output_dir` overrides it). It holds, at each frequency, the `median` and `mean` NSD (the mean is the square root of the mean PSD) and the two `percentiles` across the channels of the set. Comment lines at the top (`#`) record the label, event, channels, start, sampling, segment length and units. Channels with NaN samples are left out, with a warning. `read_nsd(path)` returns the table and the metadata.

`calculate_nsd` returns the list of files it wrote. The tables themselves are kept in `self.nsd_tables`, with the metadata in each DataFrame's `attrs`. With `write=False` no files are written and it returns the tables instead.

`plot_nsd` draws any number of NSDs in one log-log figure, one colour each, with the percentiles shaded (`band=False` turns them off). Its first argument, `nsd`, takes what `calculate_nsd` returns (files or tables), or any mix of file names, glob patterns, DataFrames and (DataFrame, metadata) pairs, so different channel ranges, events or time windows can share a plot. Without it, `plot_nsd` plots the sets of the last `calculate_nsd`. The figure goes to `<figures_path>/<event><suffix>_NSD.png` and `.pdf`. The module function `das_processor.plot_nsd(files, ...)` does the same without a processor.

```python
{"operation": "calculate_nsd", "params": {"channel_range": "spectrogram", "segment_s": 20}},
{"operation": "plot_nsd", "params": {}},              # the sets just calculated
```

```python
files = DAS.calculate_nsd(channel_range="spectrogram")
DAS.plot_nsd(files)

tables = DAS.calculate_nsd(channel_range="land", write=False)   # no files
DAS.plot_nsd(files + tables)                                     # both ranges in one figure

from das_processor import plot_nsd
plot_nsd(["NSD/EV1_NSD_spectrogram_*.csv", "NSD/EV2_NSD_land_0-800.csv"],
         filename="FIGURES/NSD_comparison", ylim=(1e-12, 1e-8))
```

#### Coherence matrix

`calculate_coherence_matrix` computes the magnitude-squared coherence between every pair of channels, C = |S_ij|^2 / (S_ii S_jj), from Welch cross-spectra (`segment_s`-long segments, `overlap`, `window`), averaged over the frequencies from `freqmin` to `freqmax` (default: the whole band above 0 Hz). C is 0 for unrelated channels and 1 when one channel is a linearly filtered copy of the other; the diagonal is 1. For one pair it equals `scipy.signal.coherence` averaged over the band.

- **Channels:** all loaded channels, or those of a `channel_ranges` entry (`channel_range`, all its triplets together), thinned with `channel_step`. The matrix grows as the square of the number of channels, so thin long cables. Channels with NaN samples are left out.
- **Segments:** the data must hold at least two segments; coherence from a single segment is 1 everywhere.
- **Output:** it returns the matrix as a DataFrame (rows and columns labelled by channel, metadata in `.attrs`) and keeps it in `self.coherence_matrix`. With `write=True` (default) it also writes `<coherence_path>/<event><suffix>_coherence_<fmin>-<fmax>Hz.csv` (`path_params["coherence_path"]`, default `./COHERENCE/`); `read_coherence(path)` reads it back.

`plot_coherence_matrix` draws the matrix as an image, with the cable distance in km on both axes (`distance=False` for channel numbers) and the event and band as the title. It takes the DataFrame or a matrix file, and by default the last calculation; the figure goes to `<figures_path>/<event><suffix>_coherence.png` and `.pdf`. Channels are drawn one cell each, so a gap between channel ranges is not to scale; the tick labels give the real positions.

```python
{"operation": "calculate_coherence_matrix", "params": {"channel_step": 10, "freqmin": 1, "freqmax": 20}},
{"operation": "plot_coherence_matrix", "params": {}},
```

```python
m = DAS.calculate_coherence_matrix(channel_range="coastal", freqmin=2, freqmax=10, segment_s=5)
DAS.plot_coherence_matrix(m)
m.loc[500, 600]            # coherence between channels 500 and 600
```

##### Coherence against frequency between two channels

`calculate_coherence_spectrum(channel_a, channel_b, ...)` keeps the frequency dependence for one pair: the magnitude-squared coherence C(f) (as `scipy.signal.coherence`, with `segment_s`, `overlap`, `window`) and the phase of the cross-spectrum. For channel B recording the same signal tau seconds after channel A the phase is -2 pi f tau, so a straight, falling phase gives the delay between the channels. A channel that is not loaded is replaced by the nearest loaded one, with a warning.

The significance level is the coherence that unrelated signals exceed with probability 1 - `confidence`: 1 - (1 - `confidence`)^(1/(n - 1)) for n segments. Overlapping segments are not fully independent, so the level is somewhat optimistic for them.

It returns a DataFrame indexed by `frequency_hz` with `coherence` and `phase_rad`; `attrs` holds the channels, their separation along the cable, the number of segments, the significance level and a label such as `101 - 104 (30 m)`. It is kept in `self.coherence_spectrum` and written to `<coherence_path>/<event><suffix>_coherence_ch<a>-ch<b>.csv` (`write=False` skips it; `das_processor.correlation.read_table` reads it back).

`plot_coherence_spectrum` draws one or more spectra (DataFrames or files, mixed) in one figure, one colour each, with each pair's significance level dashed, and below it the phase where the coherence is above that level. The frequency axis is logarithmic unless `log_frequency=False`; `phase=False` leaves out the phase panel. The figure goes to `<figures_path>/<event><suffix>_coherence_spectrum.png` and `.pdf`.

```python
near = DAS.calculate_coherence_spectrum(5000, 5005)
far = DAS.calculate_coherence_spectrum(5000, 5100, write=False)
DAS.plot_coherence_spectrum([near, far])
```

```python
{"operation": "calculate_coherence_spectrum", "params": {"channel_a": 5000, "channel_b": 5005, "segment_s": 5}},
{"operation": "plot_coherence_spectrum", "params": {}},
```

#### Correlation with an external signal

`correlate_external` correlates DAS channels with a record from another sensor (a hydrophone, seismometer, tide gauge, ...) and finds the channel that matches it best. It tries `channel` and `n_neighbours` loaded channels on each side of it.

- **External signal:** an ObsPy Trace or Stream, a file ObsPy can read (`trace_id` picks the trace), a pandas Series with a DatetimeIndex, or an array with `fs` and `starttime`. Times are UTC.
- **Alignment:** both records are cut to the time they overlap and put on the sample times of the slower one; the faster one is low-pass filtered (zero phase, 0.4 x the lower rate) and interpolated, so different rates and sub-sample start offsets are handled. Both are then detrended, tapered and, with `freqmin`/`freqmax`, band-passed.
- **Correlation:** the normalised cross-correlation (from -1 to 1) within +-`max_lag_s`. Each channel gets its peak value and lag; a positive lag means the DAS records the signal later. Channels are ranked by the absolute peak, so a polarity flip (strain rate against pressure, say) still counts; `absolute=False` ranks by the signed value.
- **Result:** an `ExternalCorrelation` with `best_channel`, `correlation`, `lag_s` and `table` (per channel: `distance_m`, `correlation`, `lag_s`, `zero_lag`), kept in `self.external_correlation`. The table is also written to `<correlation_path>/<event><suffix>_xcorr_<trace>_ch<channel>.csv` (`path_params["correlation_path"]`, default `./CORRELATION/`; `write=False` skips it).

`plot_external_correlation` draws the peak correlation along the cable with the best channel marked, the cross-correlation function of the best channel, and the two records over time, with the DAS shifted by the lag (and inverted when the correlation is negative). The figure goes to `<figures_path>/<event><suffix>_xcorr_<channel>.png` and `.pdf`.

```python
r = DAS.correlate_external("HYD/XX.HYD..HDH.mseed", channel=5000, n_neighbours=50,
                           max_lag_s=2, freqmin=2, freqmax=20)
r.best_channel, r.correlation, r.lag_s
DAS.plot_external_correlation()
```

```python
{"operation": "correlate_external", "params": {"signal": "HYD/XX.HYD..HDH.mseed", "channel": 5000, "n_neighbours": 50}},
{"operation": "plot_external_correlation", "params": {}},
```

#### Autocorrelation

`calculate_autocorrelation(max_lag_s, ...)` computes the autocorrelation of each channel for lags from 0 to `max_lag_s` seconds, normalised to 1 at lag 0. The records are detrended, tapered and, with `freqmin`/`freqmax`, band-passed first. With `segment_s` the autocorrelations of consecutive segments of that length are averaged, which is steadier for noise; otherwise the whole record is used. `max_lag_s` is cut to the record (or segment) length, with a warning.

The channels are all the loaded ones, or those of a `channel_ranges` entry (`channel_range`), thinned with `channel_step`; channels with NaN samples are left out. The result is a DataFrame indexed by `lag_s` with one column per channel, kept in `self.autocorrelation`, and written to `<correlation_path>/<event><suffix>_autocorr_<channel_range>.csv` (`write=False` skips it). `das_processor.correlation.read_table` reads it back.

`plot_autocorrelation` draws lag against cable distance (`distance=False` for channel numbers) from -1 to 1, with the mean over the channels above. It takes the DataFrame or its file, by default the last calculation, and writes `<figures_path>/<event><suffix>_autocorr.png` and `.pdf`. Repeating features, such as reverberations in a water layer, show as bands at constant or slowly changing lag.

```python
acf = DAS.calculate_autocorrelation(5.0, channel_range="coastal", freqmin=1, freqmax=20, segment_s=60)
DAS.plot_autocorrelation(acf)
```

```python
{"operation": "calculate_autocorrelation", "params": {"max_lag_s": 5, "segment_s": 60}},
{"operation": "plot_autocorrelation", "params": {}},
```

#### Beamforming

`beamform(freqmin, freqmax, ...)` runs sliding-window frequency-wavenumber (f-k) beamforming on the loaded channels. It wraps ObsPy's [`array_processing`](https://docs.obspy.org/packages/autogen/obspy.signal.array_analysis.array_processing.html) (LGPL-3.0, already a dependency, so nothing is copied): in each window of `win_len_s` seconds (stepping by `win_frac` of it), the channels are Fourier transformed, steered over a grid of horizontal slowness vectors (from -`slowness_max` to +`slowness_max` s/km, every `slowness_step`) and summed over `freqmin`-`freqmax`. The slowness with the most power gives the apparent slowness and back azimuth of the dominant plane wave.

- **Geometry:** `geometry="coords"` places the channels at their positions from the coordinates CSV (channels missing from it are left out) and searches a 2-D slowness grid: back azimuth and slowness, as for a seismic array. `geometry="line"` takes the cable as straight (channel x `dx`) and searches the slowness along it only; `cable_slowness` is signed, positive for waves travelling towards larger cable distance.
- **Method:** `"bartlett"` (conventional beamforming; default) or `"capon"` (minimum variance). ObsPy's Capon estimates the cross-spectral matrix from the single window being processed, so it is rank one and is pseudo-inverted; with many channels its estimates are much less stable than Bartlett's, and its relative power is not between 0 and 1. Prefer Bartlett for DAS.
- **DAS limits:** a straight cable cannot tell waves arriving from either side of it apart (the back azimuth is mirrored about the cable); bends resolve this. DAS measures strain along the cable, so waves crossing it broadside are recorded weakly, and the response depends on the wave type (van den Ende & Ampuero, 2021).
- **Cost:** ObsPy builds a table of frequencies x grid points x channels complex numbers; above 2 GB `beamform` warns. Thin the channels (`channel_step`, `channel_range`), coarsen or shrink the slowness grid, or narrow the band.
- **Result:** a DataFrame indexed by window start (UTC) with `rel_power` (beam power relative to the channels' power, 0-1 for Bartlett), `abs_power`, `backazimuth` (degrees), `slowness` (s/km), `velocity` (km/s) and, for `"line"`, `cable_slowness`; kept in `self.beamforming` and written to `<beamforming_path>/<event><suffix>_beam_<method>_<fmin>-<fmax>Hz.csv` (`path_params["beamforming_path"]`, default `./BEAMFORMING/`). `read_beamforming(path)` reads it back.

`plot_beamforming` draws relative and absolute power, back azimuth (or slowness along the cable) and apparent velocity against time, each point coloured by its relative power, to `<figures_path>/<event><suffix>_beam.png` and `.pdf`.

With `keep_maps=True` (default) `beamform` also keeps the relative power over the whole slowness grid of every window, as a `BeamMaps` in `self.beamforming_maps` (`power` with shape windows x east slowness x north slowness, `slowness_x`, `slowness_y`, `times`), and saves it next to the table as `.npz` (`BeamMaps.load(path)` reads it). The maps are skipped, with a warning, when they would need more than 1 GB. `plot_beamforming_map` draws them in 2-D, to `<figures_path>/<event><suffix>_beam_map.png` and `.pdf`:

- **`"coords"` geometry:** the slowness plane, for one `window` (a number or a time; the nearest window is used) or averaged over all windows (default). The axes point towards the source, so the peak (red cross) lies in the direction of the back azimuth; circles mark apparent `velocities` (default 1.5, 3 and 6 km/s). The legend gives the peak's back azimuth, slowness and velocity. The shape of the peak shows the array response of the cable: a straight stretch smears it at right angles to the cable.
- **`"line"` geometry:** relative power against time and slowness along the cable (positive: towards the far end), with the peak of each window marked, like a vespagram.

```python
beams = DAS.beamform(2, 10, win_len_s=4, slowness_max=1.0, channel_range="seismic10")
DAS.plot_beamforming()
DAS.plot_beamforming_map()                     # mean slowness plane
DAS.plot_beamforming_map(window="2026-04-13T08:30:12")
beams.loc[beams["rel_power"] > 0.5, ["backazimuth", "velocity"]]
```

```python
{"operation": "beamform", "params": {"freqmin": 2, "freqmax": 10, "win_len_s": 4, "channel_step": 10}},
{"operation": "plot_beamforming", "params": {}},
{"operation": "plot_beamforming_map", "params": {}},
```

References: Beyreuther et al. (2010) and Krischer et al. (2015) for ObsPy; Capon (1969) for the minimum-variance method; Rost & Thomas (2002) for array methods; van den Ende & Ampuero (2021) for beamforming with DAS. See [References](#references).

## Running events

Save as `run.py` in the folder that contains `defaults.py` and `sources.py`:

```python
from das_processor import *
init_config()                 # if the sources.py and defailts.py files are missing, it will create them 

import sources
import defaults

events_to_process = ["EQ_20260413"]

exec_params = {
    "events_to_process": events_to_process,
    "station": "FIMU",          # key of station_coordinates, used for epicentral distance
    "land_station": "PMAR",
    "network": "5V",            # key of trace_header
    "clock_offset": defaults.clock_offset,   # seconds, used when an event has "GPS": False

    "save_DFDAS": True,         # cache the cut window as <events_path>/<event>.hdf5
    "save_figures": True,
    "replace_figures": False,
    "stationXML": True,
    "encode_station_name": True,
    "julian_date": True,
    "degrade_coordinates": False,
    "verbose": True,
}

global_params = create_global_params(defaults, sources, exec_params)

DAS=process_events(events_to_process, global_params)

print(DAS.dfdas.shape)        # (samples, channels)
```

What `process_events` does for every event in the list:

1. Looks up the event in `sources` (unknown names are reported and skipped).
2. Works out the time window (TauP travel times for earthquakes, clock offset when `GPS` is `False`).
3. Reads the channels selected by `channel_ranges`, either from the cached event HDF5 in `events_path` (if present) or from the raw files in `DAS_data_path`, and writes that HDF5 when `save_DFDAS` is on.
4. Runs the event's `process_chain`, if it has one.
5. Logs what it does (see [Logging and verbosity](#logging-and-verbosity)).

`process_events` returns a DAS object with DAS.dfdas holding the DAS data.

Run it with `python run.py`, or paste it into a notebook.

> `exec_params["station"]` must be a key of `station_coordinates` when an earthquake is processed, and `exec_params["network"]` a key of `trace_header`.

## Other event modes

Set `"mode"` in the event to change what `process_events` does.

### `time_lapse`: many consecutive windows

Cuts the interval `start_time` to `end_time` into windows of `window_duration` seconds and runs the process chain on every window. Each window's outputs get a unique suffix such as `_20260413_0000`.

Each window is first looked for as `<events_path>/<event>_<YYYYmmdd_HHMM>.hdf5`. If it was already exported, it is loaded from that file and the raw data is not read. Otherwise it is cut from the raw files and, when `save_DFDAS` (or the event's `save_DAS_event`) is `True`, exported to that file, so a later run with a different process chain starts from the exported windows. Exporting long windows of many channels takes a lot of disk space; set `"save_DAS_event": False` to skip it.

```python
"TIMELAPSE_20260413": {
    "mode": "time_lapse",
    "start_time": "2026-04-13T00:00:00",
    "end_time": "2026-04-13T01:00:00",
    "window_duration": 30,
    "window_in": 0,
    "GPS": True,
    "channel_ranges": "mseed_A",
    "DAS_data_path": "/mnt/DATA_dphi",
    "mseed_output_path": "/tmp/mseed",
    "process_chain": [
        {"operation": "decimate_dfdas", "params": {"factors": [2]}},
        {"operation": "dfdas_to_mseed", "params": {"write": "channels"}},
    ],
},
```

Data is released after each window, so `DAS.dfdas` is `None` for time-lapse events.

### `s3_download`: fetch raw files from S3

Uses `boto3` (installed with the package). Downloads the files covering `start_time` to `end_time` into `DAS_data_path`. Set `"unsigned": True` for anonymous access; a failed download is logged as an error:

```python
"S3_20260413": {
    "mode": "s3_download",
    "s3_bucket": "my-bucket",
    "endpoint_url": "https://s3.example.org",
    "unsigned": True,                 # anonymous access
    "start_time": "2026-04-13T00:00:00",
    "end_time": "2026-04-13T01:00:00",
    "DAS_data_path": "/mnt/DATA_dphi",
},
```

### `delete_data`: remove raw files

Lists the raw DAS files that overlap `start_time` to `end_time` (or `start_time` plus `duration` seconds; `window_duration` is accepted too). `process_events` only ever does a **dry run**: it logs the files and removes nothing. To delete them, call the method yourself, inside the event's path settings so that its `DAS_data_path` is used:

```python
"DELETE_20260413": {
    "mode": "delete_data",
    "start_time": "2026-04-13T00:00:00",
    "end_time": "2026-04-13T01:00:00",
    "DAS_data_path": "/mnt/DATA_dphi",
},
```

```python
DAS = process_events(["DELETE_20260413"], global_params)     # dry run: lists the files
with DAS.temporary_event_paths("DELETE_20260413"):
    DAS.delete_event_data("DELETE_20260413", dry_run=False)  # removes them
```

## Processing without a process chain

The process chain is a convenience. Everything it does is a normal method call, so you can load data and decide what to do next interactively. There are two levels.

### A. Load an event, then call the methods yourself

Define the event in `sources.py` **without** a `process_chain` (it still provides the time window, channels and paths), then work on the result:

```python
DAS = process_events(["STATIONXML_20260413"], global_params)

DAS.dfdas                              # DASDataFrame: rows = time samples, columns = channels
DAS.dfdas.meta                         # metadata, e.g. meta["dt"] (sample interval) and meta["time"]

DAS.decimate_dfdas(factors=[2])        # same as the "decimate_dfdas" step. Replaces DAS.dfdas with the decimated data
DAS.plot_seismic_section(channel_step=10, max_time_s=30)
DAS.dfdas_to_mseed("STATIONXML_20260413", write="channels") # builds DAS.mseed_stream and writes one MiniSEED file per channel
```

You see the data between steps, repeat a step with other arguments, or stop after any step. The arguments are exactly the `params` you would put in a chain.

Without `process_events`, build the processor yourself:

```python
event = "STATIONXML_20260413"

DAS = DASProcessor(global_params)
DAS.event_info = sources[event]

with DAS.temporary_event_paths(event):      # applies the event's path overrides
    ok = DAS.load_event_data(event)         # True when data was found and loaded
    if ok:
        DAS.decimate_dfdas(factors=[2])
        DAS.dfdas_to_mseed(event, write="channels")
```

### B. Read the files directly, with no event definition

If you only want the data as a table, bypass `sources` completely and use the low-level readers:

```python
import datetime
import numpy as np
from das_processor import find_DAS_files, load_DAS_files

# 1. Locate the files overlapping a time window.
files, chIndex, samples = find_DAS_files(
    "/mnt/DATA_dphi",                      # folder with YYYYMMDD sub-folders
    start=datetime.datetime(2026, 4, 13, 0, 0, 0),
    duration=datetime.timedelta(seconds=30),
    channels=np.arange(2000, 8000, 50),            # channel numbers as in the file header
)

# 2. Load them.
dfdas = load_DAS_files(files, chIndex, samples, integrate=False)

print(dfdas.shape)           # (samples, channels)
print(dfdas.meta["dt"])      # sample interval in seconds
```

`dfdas` is a pandas DataFrame, so you can use any scientific Python tool on it:

```python
import pandas as pd
from scipy import signal

fs = 1 / dfdas.meta["dt"]
sos = signal.butter(4, [1, 20], btype="bandpass", fs=fs, output="sos")

filtered = pd.DataFrame(
    signal.sosfiltfilt(sos, dfdas.to_numpy(), axis=0),
    index=dfdas.index, columns=dfdas.columns,
)
rms_per_channel = filtered.pow(2).mean().pow(0.5)
```

To reuse the package's own steps on this data, attach it to a processor. Steps that only need the data and its metadata, such as decimation or FK-filtering, then work directly:

```python
DAS = DASProcessor(global_params)
DAS.dfdas = dfdas
DAS.decimate_dfdas(factors=[2])
DAS.fk_filter(vmin=1400, vmax=99999)
```

Steps that need event information (station coordinates, travel times, MiniSEED/StationXML headers, plots with phases) also need `DAS.event_info`, `DAS.filemeta`, `DAS.datetime_start`, `DAS.duration` and `DAS.channels`. For those, use approach A.

### Other module-level tools

These do not need a processor or an event, and can be imported from `das_processor`:

| Function | Purpose |
|---|---|
| `save_to_DAS_file(dfdas, filepath)` | Write a `DASDataFrame` to an HDF5 file |
| `detect_baleen_whales(stream, ...)` | Baleen whale call detector on an ObsPy `Stream` (see [Whale call detection](#whale-call-detection)) |
| `get_coordinates(channel, global_params)`, `get_azimuth_dip(...)`, `clear_coords_cache()` | Channel coordinates from the coordinates CSV (read once and cached; edits to the file are noticed) |
| `station_xml_creation(stream, global_params)` | Write a StationXML file for a `Stream` |
| `plot_nsd(files, ...)`, `read_nsd(path)`, `compute_nsd(data, fs, ...)`, `write_nsd(...)` | Noise spectral density files and plots (see [Noise spectral density](#noise-spectral-density)) |
| `compute_coherence_matrix(data, fs, ...)`, `plot_coherence_matrix(matrix, ...)`, `read_coherence(path)`, `write_coherence(...)`, `compute_coherence_spectrum(x, y, fs, ...)`, `plot_coherence_spectrum(spectra, ...)` | Coherence matrices on any array, their files and plots (see [Coherence matrix](#coherence-matrix)) |
| `plot_external_correlation(result, ...)`, `ExternalCorrelation` | Plot and result type of `correlate_external`; `das_processor.correlation` also has `align`, `xcorr` and `read_table` |
| `autocorrelation(data, fs, max_lag_s, ...)`, `plot_autocorrelation(acf, ...)` | Autocorrelations of any array and their plot (see [Autocorrelation](#autocorrelation)) |
| `plot_beamforming(table, ...)`, `plot_beamforming_map(maps, ...)`, `read_beamforming(path)`, `BeamMaps` | Beamforming plot and files; `das_processor.beamforming.array_processing(stream, ...)` beamforms any ObsPy Stream with coordinates (see [Beamforming](#beamforming)) |

## Whale call detection

The detector finds baleen whale calls by smoothing the band-passed amplitude, taking peaks above a threshold, and confirming each peak by cross-correlating it with a call template. It works on an ObsPy `Stream` and can be used three ways.

### As a process-chain step

```python
"WHALES_20260413": {
    "start_time": "2026-04-13T06:00:00", "type": "whales", "window_in": 0, "window_duration": 600,
    "GPS": True, "channel_ranges": "mseed_A", "DAS_data_path": "/mnt/DATA_dphi",
    "process_chain": [
        {"operation": "decimate_dfdas", "params": {"factors": [10]}},   # keep the rate well above 50 Hz
        {"operation": "detect_whales", "params": {
            "species": "fin",
            "detection_mode": "auto",
            "detection": {"band_detect": [15, 25], "thresh": 4.5},
            "spectrogram": {"fmax": 40},
        }},
    ],
},
```

The step uses the `Stream` that is already loaded (for example by an earlier `dfdas_to_mseed` step); otherwise it converts `DAS.dfdas` with `dfdas_to_mseed` first. With no data it logs a warning and does nothing. Settings are checked before any data is converted, so a mistake fails immediately; `detection` and `spectrogram` are dictionaries whose unknown keys raise an error that lists the valid ones.

| Parameter | Meaning |
|---|---|
| `species` | `"blue"`, `"fin"`, `"humpback"`, `"sei"` or `"minke"`: selects the template file `<SPECIES>_<template_fs>Hz.txt` in the current folder |
| `template`, `template_fs` | Path to a template file (one amplitude per line) instead of `species`, and its sampling rate in Hz (default 100). It is resampled to the data rate |
| `detection_mode` | `"auto"` (default): the channel with the largest filtered peak. `"single"`: the channel `channel_idx`, a zero-based position in the stream. `"all"`: every channel (slow on a full cable) |
| `detection` | `band_detect` (default `[15, 25]` Hz), `env_win` (0.2 s), `thresh` (4.5 times the median envelope), `min_dist` (8 s between peaks), `search_win_sec` (1 s), `corr_thresh` (0.15) |
| `spectrogram` | `source` (`"raw"`), `fmin` (10), `fmax` (40), `nperseg`, `noverlap`, `nfft`, `dr`, `cmap` |
| `report`, `plot`, `show`, `save_detections` | Log the summary (default on), draw and save the figure (on), display it (off, so batch runs do not stop), write the CSV (on) |

Outputs, named per event and per window suffix (spaces in the event name become `_`):

- `figures_path/<event>_whale-detections<suffix>.png`: the detection figure.
- `csv_out_path/<event>_whale-detections<suffix>.csv`: one row per detection, with the columns `channel_idx, channel_label, time_s, datetime, sample, corr, shift_s, amp_max, signal_rms, noise_rms, snr`. The file is written, with only the header, even when nothing is detected.
- The summary is written to the log (INFO).

The result of the last run is kept as `DAS.whale_result`.

#### Detections on the envelope

`plot_whale_envelope` puts the detections in their context along the cable: on the left, the envelope image of `plot_hilbert_envelope` (distance against time); on the right, on the same time axis, the spectrogram of the channel the detection figure shows, with frequency decreasing to the right. Run `detect_whales` and `calculate_hilbert_envelope` first, in either order; the step uses `DAS.whale_result` and `DAS.hilbert_envelope`. The template event `WHALES_ENVELOPE` detects on the unfiltered data, then filters for the envelope:

```python
"process_chain": [
    {"operation": "decimate_dfdas", "params": {"factors": [10]}},
    {"operation": "detect_whales", "params": {"species": "fin", "detection_mode": "auto",
                                              "detection": {"band_detect": [15, 25]},
                                              "spectrogram": {"fmin": 10, "fmax": 40}}},
    {"operation": "bandpass_filter", "params": {"freqmin": 10, "freqmax": 40}},
    {"operation": "fk_filter", "params": {"vmin": 1400, "taper": 0.1}},
    {"operation": "calculate_hilbert_envelope", "params": {}},
    {"operation": "plot_whale_envelope", "params": {"vmin": 0.7, "vmax": 2, "cmap": "Greys"}},
],
```

- With one detection channel (`"auto"` or `"single"`), each detection is a dashed red line across both panels. With `"all"`, each is a short red mark on its own channel in the envelope, so a call's moveout along the cable shows, and the spectrogram has only its own channel's lines.
- A dotted blue line marks the spectrogram channel on the envelope (`mark_channel=False` hides it).
- Detections are placed by their absolute time, so the stream may start later than the envelope.
- `cmap`, `vmin`, `vmax` and `log` are the envelope colours, as for `plot_hilbert_envelope`; the spectrogram uses the `spectrogram` settings of `detect_whales`.
- The envelope has no colour bar, as in `plot_hilbert_envelope`. The spectrogram's colour bar is the magnitude in dB re 1 data unit: `dfdas.meta["unit"]` (e.g. "dB re 1 rad"), counts for an integer stream, or "dB, normalized data" after `normalize_traces`. The colour range is `dr` dB below the 99.9th percentile.
- The figure goes to `<figures_path>/Envelopes/env_whales_<event><suffix>.png` and `.pdf`.

Filtering after `detect_whales` does not change the detections. `bandpass_filter` and `fk_filter` drop the stored stream, so a `detect_whales` after them converts the filtered data.

### Interactively, on a processor

```python
DAS.baleen_whale_detector(species="fin", detection_mode="auto")
```

This uses or builds the stream in the same way, prints the summary, shows the figure and saves it as `Whale_detector.png` in the current folder. It is meant for exploring; use `detect_whales` in process chains, which names its files per event.

### On any Stream

```python
from das_processor import detect_baleen_whales, DetectionParams

result = detect_baleen_whales(
    stream,                                   # an obspy Stream (or one Trace), without gaps
    species="fin", detection_mode="all",
    params=DetectionParams(band_detect=(15, 25), thresh=4.5),
    plot=False, report=False,
)
for d in result.detections:
    print(d["datetime"], d["channel_label"], f"corr={d['corr']:.2f}", f"snr={d['snr']:.1f}")
```

`result` is a `WhaleResult` with `detections` (dictionaries with `sample`, `time_s`, `datetime`, `corr`, `shift_s`, `amp_max`, `signal_rms`, `noise_rms`, `snr`, `channel_idx`, `channel_label`), `processed` (the per-channel working data) and `figure`. The stream is not modified.

### Templates

Only `FIN_100Hz.txt` is bundled. Copy it next to your script with:

```python
from das_processor import init_whale_templates
init_whale_templates()                     # or init_whale_templates(prefixes="FIN")
```

For another species or sampling rate, pass your own file with `template="my_template.txt"`.

## Output files and logs

| What | Where |
|---|---|
| Cut event window (cache) | `<events_path>/<event>.hdf5`, or `<events_path>/<event>_<YYYYmmdd_HHMM>.hdf5` for each `time_lapse` window, written when `save_DFDAS` is `True`. On later runs this file is loaded instead of the raw data. To force a reload from raw data, call `DAS.load_event_data(event, replace_DAS=True)` |
| MiniSEED | `path_params["MSEED_path"]`, or the event's `mseed_output_path` |
| Seismic Unix | `path_params["SGY_path"]/<event><suffix>.su` (`dfdas_to_su`) |
| SEG-Y | `path_params["SGY_path"]/<event><suffix>.sgy` (`dfdas_to_su` with `segy=True`) |
| Noise spectral density | `path_params["nsd_path"]/<event><suffix>_NSD_<channel_range>_<min>-<max>.csv` (`calculate_nsd`); plot `path_params["figures_path"]/<event><suffix>_NSD.png/.pdf` (`plot_nsd`) |
| Coherence matrix | `path_params["coherence_path"]/<event><suffix>_coherence_<fmin>-<fmax>Hz.csv` (`calculate_coherence_matrix`); plot `path_params["figures_path"]/<event><suffix>_coherence.png/.pdf` |
| Coherence spectrum | `path_params["coherence_path"]/<event><suffix>_coherence_ch<a>-ch<b>.csv` (`calculate_coherence_spectrum`); plot `path_params["figures_path"]/<event><suffix>_coherence_spectrum.png/.pdf` |
| Channel spectrogram | `path_params["figures_path"]/<event><suffix>_spectrogram_ch<channel>.png/.pdf` (`plot_channel_spectrogram`) |
| External correlation | `path_params["correlation_path"]/<event><suffix>_xcorr_<trace>_ch<channel>.csv` (`correlate_external`); plot `path_params["figures_path"]/<event><suffix>_xcorr_<channel>.png/.pdf` |
| Autocorrelation | `path_params["correlation_path"]/<event><suffix>_autocorr_<channel_range>.csv` (`calculate_autocorrelation`); plot `path_params["figures_path"]/<event><suffix>_autocorr.png/.pdf` |
| Beamforming | `path_params["beamforming_path"]/<event><suffix>_beam_<method>_<fmin>-<fmax>Hz.csv` (`beamform`), power maps `.npz` beside it; plots `path_params["figures_path"]/<event><suffix>_beam.png/.pdf` and `_beam_map.png/.pdf` |
| Figures | `path_params["figures_path"]`. The seismic sections go to `Seismic_Plots/` inside it, and the file names carry the window suffix. The record sections write `<event>_record-section...eps/.pdf` and the event map `<event>_map.pdf/.png` |
| Whale detections | `figures_path` (figure) and `csv_out_path` (CSV), see [Whale call detection](#whale-call-detection) |
| Log | `DAS_processor_<YYYYmmdd_HHMMSS>.log` in the current folder, one per Python session. See [Logging and verbosity](#logging-and-verbosity) |

## Logging and verbosity

All messages go through Python's `logging`. What you see on the console depends on `exec_params["verbose"]`:

| `verbose` | Console shows |
|---|---|
| `False` / `0` (default) | progress, warnings and errors |
| `True` / `1` | plus debug detail (parameters, per-step diagnostics) |
| `2` | plus trace detail (for example one line per channel for coordinate lookups) |

Warnings and errors are prefixed with their level. A log file, `DAS_processor_<YYYYmmdd_HHMMSS>.log`, is created in the current folder once per Python session and always receives debug-level messages from this package (not trace, and not other libraries' debug output).

To integrate with your own logging, configure the logger named `das_processor`. If your application already has a console handler on the root logger, the package uses it instead of adding its own.

## Command line

The package installs one command, `das-processor`:

| Command | What it does |
|---|---|
| `das-processor init [FOLDER] [--overwrite]` | Copies the templates `defaults.py` and `sources.py` to `FOLDER` (default: the current folder). Existing files are kept unless `--overwrite` |
| `das-processor convert-sources [FILE] [-o OUTPUT] [--dry-run] [--no-backup]` | Converts an older `sources.py` (default: `./sources.py`) to the current layout; see [Converting an older `sources.py`](#converting-an-older-sourcespy) |

`das-processor <command> --help` lists the options. Neither command needs obspy, h5py or matplotlib.

## Troubleshooting

**Warnings "type 'seismic' with top-level coordinates is deprecated" or "mode 'seismic' is deprecated"**: the `sources.py` predates version 0.4.0. Run `das-processor convert-sources sources.py` (since 0.4.12, `load_config` and `create_global_params` do this automatically).

**Warning "Method plot_spectrogram not found in DASProcessor"**: `plot_spectrogram` was removed in 0.4.11. Run `das-processor convert-sources sources.py` to switch the steps to `plot_channel_spectrogram`.

**`ModuleNotFoundError: No module named 'sources'`**: the configuration files are not in the current folder. Run `das-processor init` there, or start Python from the folder that contains them.

**`<event>: '<name>' does not exist in the defined channel_ranges`**: the event's `channel_ranges` value is not a key in `channel_ranges` in `defaults.py`.

**`KeyError: "<event>: exec_params['station'] = ... is not a key of station_coordinates"`**: earthquakes need `exec_params["station"]` in `station_coordinates` to compute the P arrival.

**No files found / "Skipping event due to missing directories"**: the raw data folder must contain `YYYYMMDD` sub-folders. Check `DAS_data_path` in the event, or `experiment_path` in `path_params`, and that the dates cover the window.

**`from das_processor import *` or `das-processor init` fails**: use a current version of the package; both had bugs in earlier versions (an unresolvable name in `__all__`, and a template file that was listed but not shipped).

**`FileNotFoundError: Template file FIN_100Hz.txt not found`**: the whale template must be in the folder you run from. Run `init_whale_templates()` there, or pass `template="path/to/file.txt"`. Only the fin template is bundled; other species need your own file.

**`ValueError: Unknown detection setting(s) ...`** (from `detect_whales`): a key in `detection` or `spectrogram` is misspelled; the message lists the valid ones.

**The phase curves in a record section are in the wrong place**: in these sections distance is always the horizontal axis and time always the vertical one (increasing downwards), and the phase curves are drawn the same way, on the axes ObsPy drew the traces on (offsets in metres are scaled to match). Set `exec_params["verbose"] = 1` and look for the line `Section drawn on ... axes (xlabel=..., ylabel=...)`: it shows which axes were used and the offset scale. If the curves are still wrong, send that line together with a picture of the figure.

**A step does nothing**: parameters that the method does not accept are dropped without warning. Run the step by hand (approach A) to see its signature, or use `help(DASProcessor.<method>)`.

## Development

### Package layout

```
src/das_processor/
    das_processor.py   DASProcessor (the processing pipeline) and process_events
    das_io.py          HDF5 / DAS file I/O: DictFile, DASDataFrame, find_DAS_files, load_DAS_files
    plotting.py        PlottingMixin: every plot_* method of DASProcessor
    whale.py           baleen whale detection on ObsPy streams (usable without a processor)
    coords.py          channel coordinates (cached CSV), geometry, station names, travel times,
                       earthquake parameters of an event (get_earthquake)
    maps.py            event location map (cartopy)
    su.py              Seismic Unix and SEG-Y files (write_su, read_su, write_segy, read_segy)
    nsd.py             noise spectral density (compute_nsd, write_nsd, read_nsd, plot_nsd)
    coherence.py       coherence matrix between channels, coherence spectrum of a pair
    spectrogram.py     spectrograms of one or several channels
    correlation.py     correlation with an external signal, autocorrelations, their plots
    beamforming.py     f-k beamforming (wrapper around ObsPy array_processing)
    convert.py         converts older sources.py files (das-processor convert-sources)
    stationxml.py      StationXML creation
    filters.py         decimation and anti-alias filters
    scaling.py         int32 scaling for MiniSEED output
    s3.py              download from S3
    _log.py            logging setup
    config.py, cli.py  the `das-processor` command and the configuration helpers
    templates/         defaults.py, sources.py and the bundled whale template
tests/                 unit tests (not installed with the package)
docs/examples.md       an example of every process-chain operation, with figures
docs/examples/         make_examples.py, which makes those figures from synthetic data
TODO.md                open problems, and the examples that still need real data
```

`das_processor.das_processor` re-exports the names that used to be defined there, so existing imports keep working. `import das_processor` loads each module on first use, so `das-processor init` works without obspy or matplotlib installed.

### Tests

```bash
python -m unittest discover -s tests      # about 6 seconds
pytest tests                              # also works
```

The tests need numpy, scipy, pandas, matplotlib and sympy, but not obspy or h5py: the I/O boundaries are replaced by fakes, so they run quickly and without data files. See [`tests/README.md`](tests/README.md) for what is covered and how to add tests.

## Version history

The version comes from the git tag (`git describe`); `das_processor.__version__` shows it.

**0.4.39** (December 2026)

- New process-chain step `decimate_channels` (`factor`, `first`): spatial decimation that keeps every n-th trace of `dfdas`. The channel numbers and `meta["dx"]` are kept, so distances, `cross_correlate`'s reference and the f-k filter's trace spacing stay right; `meta["channel_decimation"]` records the total factor. Example and figure in [docs/examples.md](docs/examples.md#decimate_channels).

**0.4.38** (December 2026)

- `fk_filter`: the wavenumbers use the distance between adjacent columns, `meta["dx"]` times the step between their channel numbers. It used `meta["dx"]` alone, the spacing of fibre channels, so with channels loaded every `roi_step × channel_step` (e.g. 20) apart the apparent velocities were that many times too low and `vmin` removed much faster waves than intended. Uneven steps are logged and their median is used. The f-k, envelope and whale-envelope examples were regenerated.

**0.4.37** (December 2026)

- New [TODO.md](TODO.md): the open problems (terminal prompts in `download_waveform_data` and the land-station download fallback, the `reference` of the `cross_correlation` template) and the examples in docs/examples.md that still need real data (event map, land-station panel, `save_dfdas_file`, `download_waveform_data`).

**0.4.36** (December 2026)

- `plot_cross_correlation_heatmap`, `plot_cross_correlation_lines` and `plot_channel_map` save their figures as PNG and PDF, like the other plots: `<figures_path>/<event><suffix>_crosscorr`, `_crosscorr_lines` and, from `extract_channel_subset`, `<event>_<offset_range_key>_channel_map` (spaces become underscores). They take `filename`, `title` (the cross-correlation plots), `event`, `suffix` and `show`, and return the figure.

**0.4.35** (December 2026)

- `dfdas_to_mseed`: with `write` True, `"stream"` or `"channels"`, `path_params["MSEED_path"]` is created when it does not exist. When it cannot be created, or is not set, the step stops with an error before converting anything.

**0.4.34** (December 2026)

- `plot_record_sections`: `exec_params["land_station"]` is optional. Without it, or without its coordinates, the time window starts `window_in` before the first P at the cable station (`exec_params["station"]`), and with `plot_land_station` on the land-station panel is skipped with a warning. The 1200 dpi is set on the record-section figure only: `plt.rcParams["figure.dpi"]` is no longer changed for every later figure.

**0.4.33** (December 2026)

- `cross_correlate`: `reference` is the fibre channel number of the reference channel, as in the `dfdas` column labels (its position along the cable, `reference × dx` metres), and is found among the loaded channels, the nearest one when it is not loaded. It was divided by `roi_step` and used as a column index, which was only right when the loaded channels started at channel 0. The `cross_correlation` template now gives `reference: 35000` (ROI channel 7000 × 5).

**0.4.32** (December 2026)

- New page [docs/examples.md](docs/examples.md): an example of every process-chain operation, with its figure or output, made from a synthetic event (an earthquake, whale calls, a slow wave along the fibre, a tone, channel gains) by `docs/examples/make_examples.py`, which runs the chains shown. Figures that need real data (the event map, the land-station panel) are placeholders.

**0.4.31** (December 2026)

- `plot_seismic_2d` and `plot_seismic_zoom` had the same swapped image as `plot_seismic_enhanced` (fixed in 0.4.30): they now show distance across and time down. The stacked trace of `plot_seismic_zoom` has time down too, like the image beside it.

**0.4.30** (December 2026)

- `plot_seismic_enhanced`: the heatmap had time and distance swapped (the samples x channels array was drawn transposed against a distance x time extent); it now shows distance across and time down, like the other two panels.

**0.4.29** (December 2026)

- `plot_hilbert_envelope` and `plot_whale_envelope` draw the envelope without a colour bar (it is a ratio to the channel median).
- The spectrogram colour bar of `plot_whale_envelope` gives the dB reference: dB re 1 data unit (`dfdas.meta["unit"]`, or counts for an integer stream).

**0.4.28** (December 2026)

- `plot_whale_envelope`: the envelope image beside the spectrogram of the whale-detection channel, on one time axis, with the detections (lines with one channel, a mark per channel with `detection_mode="all"`).
- New template event `WHALES_ENVELOPE`: `detect_whales`, `bandpass_filter`, `fk_filter`, `calculate_hilbert_envelope`, `plot_whale_envelope`.
- `bandpass_filter` drops the stored MiniSEED stream, as `fk_filter` does, so a later step does not use the unfiltered stream.
- `detect_whales` records the DAS channel of each processed trace; `WhaleResult.spectrogram` keeps the spectrogram settings.

**0.4.27** (December 2026)

- New template event `EQ_FK_BANDPASS_ENVELOPE`: `fk_filter` (above 1400 m/s), `bandpass_filter` (2-10 Hz), `calculate_hilbert_envelope`, `plot_hilbert_envelope`.

**0.4.26** (December 2026)

- `bandpass_filter`: zero-phase Butterworth band-pass (or high/low-pass) of `dfdas`, in place, as a process-chain step; recorded in `dfdas.meta["filters"]`.
- New template event `EQ_BANDPASS_ENVELOPE`: `bandpass_filter` (2-10 Hz), `calculate_hilbert_envelope`, `plot_hilbert_envelope`.

**0.4.25** (December 2026)

- `calculate_hilbert_envelope` takes the Hilbert transform along time on each channel (it ran across the channels) and normalises each channel by its own median; it returns the envelope as a DataFrame and keeps it in `DAS.hilbert_envelope`, so a later step can plot it.
- `plot_hilbert_envelope` plots that envelope by default (as a process-chain step too), with the distances of the loaded channels, a colour bar, `cmap`/`vmin`/`vmax`/`log`, PNG and PDF.
- New template event `EQ_FK_ENVELOPE`: `fk_filter`, `calculate_hilbert_envelope`, `plot_hilbert_envelope`. The README describes every template event.

**0.4.24** (December 2026)

- The `sources.py` template now shows every process-chain step: `EQ_RECORD_SECTION` adds `plot_seismic_enhanced`, `plot_seismic_zoom`, `plot_seismic_2d`, `calculate_hilbert_envelope`, and `fk_filter` followed by `plot_seismic_section`; `cross_correlation` adds `plot_cross_correlation_heatmap` and `plot_cross_correlation_lines`; `SUBSET` saves the subset with `save_dfdas_file` and `dfdas_to_csv`.

**0.4.23** (December 2026)

- The `sources.py` template has a new example event, `WHALES`: fin whale calls with `detect_whales` (automatic channel choice, 15-25 Hz detection band) after decimation. The call template must be in the working folder (`init_whale_templates()`).

**0.4.22** (December 2026)

- The `sources.py` template now uses every analysis added in 0.4.x: `EQ_20260413` also writes the record as Seismic Unix and SEG-Y (`dfdas_to_su`), and a new `NOISE` event calculates and plots the noise spectral density (`calculate_nsd`, `plot_nsd`), then normalises the traces (`normalize_traces`) and plots their spectrograms.
- A test checks that the template's process chains name existing methods and parameters.

**0.4.21** (December 2026)

- The `sources.py` template's `EQ_20260413` event also beamforms the loaded channels along the cable in 2-10 Hz (`beamform` with `geometry="line"`) and plots the result against time and the power against slowness (`plot_beamforming`, `plot_beamforming_map`).

**0.4.20** (December 2026)

- The `sources.py` template has a new example event, `EXTERNAL_CORRELATION`: `correlate_external` with an external MiniSEED file (a channel and 20 neighbours on each side, 2-10 Hz, lags up to 2 s), then `plot_external_correlation`. It is a separate event because it needs a file of your own.

**0.4.19** (December 2026)

- The `sources.py` template's `EQ_20260413` event also calculates and plots the autocorrelation of each loaded channel, lags up to 5 s in 2-10 Hz (`calculate_autocorrelation`, `plot_autocorrelation`).

**0.4.18** (December 2026)

- The `sources.py` template's `EQ_20260413` event also calculates and plots the coherence matrix of the loaded channels in 2-10 Hz (`calculate_coherence_matrix`, `plot_coherence_matrix`).

**0.4.17** (December 2026)

- The `sources.py` template's `EQ_20260413` event also calculates and plots the coherence spectrum between two channels (`calculate_coherence_spectrum`, `plot_coherence_spectrum`).

**0.4.16** (December 2026)

- The `sources.py` template's `EQ_20260413` event also plots the spectrogram of one channel (`plot_channel_spectrogram`).

**0.4.15** (December 2026)

- The `sources.py` template's `EQ_20260413` event plots the spectrograms of four channels (`plot_channels_spectrogram`) after the seismic section.

**0.4.14** (December 2026)

- `plot_channels_spectrogram`: spectrograms of several channels in one figure, sharing the time axis and (by default) one colour scale, optionally with their waveforms; from `self.dfdas` or the MiniSEED stream. `plot_spectrograms` does the same for any records.

**0.4.13** (December 2026)

- `plot_channel_spectrogram` also reads the MiniSEED stream: `stream="mseed"` (`self.mseed_stream`), an ObsPy Stream or Trace, or a MiniSEED file; the trace of the channel is found from its distance or station code.

**0.4.12** (December 2026)

- An outdated `sources.py` is updated automatically: `load_config` and `create_global_params` convert it in place, print a warning with the changes and keep a backup (`sources.py.bak`, time-stamped if one exists). `update_sources` does the same on request.

**0.4.11** (December 2026)

- `plot_spectrogram` removed: use `plot_channel_spectrogram`, which now takes `band` (a band of `exec_params["spectrogram_freq_params"]`, as `freq_type` did) and defaults to the first loaded channel. `das-processor convert-sources` updates process chains.

**0.4.10** (December 2026)

- `plot_channel_spectrogram`: spectrogram of any loaded channel under its waveform, with a chosen segment length, frequency range (linear or logarithmic) and optional band-pass.

**0.4.9** (December 2026)

- `calculate_coherence_spectrum` and `plot_coherence_spectrum`: coherence between two channels against frequency, with the cross-spectral phase and a significance level; several pairs can share a plot.

**0.4.8** (December 2026)

- `plot_beamforming_map`: 2-D beamforming plot, the slowness plane (one window or the mean) or slowness along the cable against time. `beamform` keeps the power maps of every window (`keep_maps`, `BeamMaps`, saved as `.npz`).

**0.4.7** (December 2026)

- `beamform` and `plot_beamforming`: sliding-window f-k beamforming (Bartlett or Capon) of DAS channels with ObsPy's `array_processing`, using the channel coordinates or a straight-cable geometry. New `path_params["beamforming_path"]`.

**0.4.6** (December 2026)

- `calculate_autocorrelation` and `plot_autocorrelation`: autocorrelation of each channel up to a maximum lag, optionally band-passed and averaged over segments.

**0.4.5** (December 2026)

- `correlate_external` and `plot_external_correlation`: correlation of DAS channels with an external record (Trace, Stream, file, Series or array), with time alignment across sampling rates, and the best channel around a given one. New `path_params["correlation_path"]`.

**0.4.4** (December 2026)

- `calculate_coherence_matrix` and `plot_coherence_matrix`: band-averaged magnitude-squared coherence between all pairs of channels. New `path_params["coherence_path"]`.

**0.4.3** (December 2026)

- `calculate_nsd`: noise spectral density per channel set of a `channel_ranges` entry, one CSV file per set; `plot_nsd`: several NSD files in one figure, one colour each. New `path_params["nsd_path"]`.

**0.4.2** (December 2026)

- `normalize_traces`: per-channel normalisation by RMS or standard deviation (`normalization_strategy`).

**0.4.1** (December 2026)

- `dfdas_to_su`: Seismic Unix output with the cable distance (`offset`, `f2`, `d2`), channel numbers, start time, receiver coordinates and, for earthquakes, the source in the trace headers.
- `dfdas_to_su(segy=True)`: the same as SEG-Y rev 1, with a textual header describing the record.

**0.4.0** (December 2026)

- Earthquakes are described by an `"earthquake"` dict (latitude, longitude, depth, magnitude, optional `local`). `"seismic"` is no longer a type or a mode; `mode` defaults to `"load"`. Older files still run with a warning, and `das-processor convert-sources` converts them.
- `validate_sources` accepts the dict or the module and checks modes and the fields each mode needs; `process_events` checks the selected events before running.
- `time_lapse` windows are exported to `<event>_<YYYYmmdd_HHMM>.hdf5` (with `save_DFDAS`) and loaded from there on later runs.
- `plot_record_sections`: `agc`, `agc_window_s`, `t_phase`, `freqmin`, `freqmax`, and a cartopy location map beside the GMT script (`plot_map`, `map_extent`, `bathymetry_grid`; cartopy via the `maps` extra).
- `plot_seismic_enhanced` is titled with the event name.
- Fixes: the file header's GPS status (0 = locked) was read the wrong way round; a missing `exec_params["station"]` crashed every event; a missing `window_in` crashed; trim times no longer change `sources`; `delete_event_data` returns the file list.

Earlier versions: see the git history (`git log v0.3.0`).

## License and credits

**Copyright © 2026 Afonso Loureiro / ARDITI** - Tools and Framework

This project is licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)** - see the [LICENSE](LICENSE) file for details.

The DAS file reading code is derived from [simpleDAS](https://github.com/ASN-Norway/simpleDAS) by ASN (GPL-3.0). The package also builds on [ObsPy](https://docs.obspy.org/) (LGPL-3.0; `beamform` calls its `array_processing`), NumPy, SciPy, pandas and Matplotlib.

### References

- Beyreuther, M., Barsch, R., Krischer, L., Megies, T., Behr, Y. & Wassermann, J. (2010). ObsPy: A Python toolbox for seismology. *Seismological Research Letters*, 81(3), 530-533.
- Capon, J. (1969). High-resolution frequency-wavenumber spectrum analysis. *Proceedings of the IEEE*, 57(8), 1408-1418.
- Krischer, L., Megies, T., Barsch, R., Beyreuther, M., Lecocq, T., Caudron, C. & Wassermann, J. (2015). ObsPy: a bridge for seismology into the scientific Python ecosystem. *Computational Science & Discovery*, 8, 014003.
- Rost, S. & Thomas, C. (2002). Array seismology: methods and applications. *Reviews of Geophysics*, 40(3), 1008.
- van den Ende, M. P. A. & Ampuero, J.-P. (2021). Evaluating seismic beamforming capabilities of distributed acoustic sensing arrays. *Solid Earth*, 12, 915-934.

## Funding
This development was supported by the European Commission under the Horizon Europe programme, through the project SUBMERSE (https://submerse.eu/) (Grant Agreement No. 101095055), funded within the HORIZON-INFRA-2022-TECH-01 call.
