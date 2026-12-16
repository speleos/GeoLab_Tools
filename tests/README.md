# Tests

457 unit tests, about 6 seconds, standard library `unittest` only. They live here, outside
`src/`, so they are not installed with the package (they are included in the source
distribution).

```bash
python -m unittest discover -s tests          # from the repository root
pytest tests                                  # also works: pytest collects unittest classes
python tests/test_whale.py                    # one file
```

The package is found automatically (`src/das_processor`, next to this folder). To test another
copy, or an installed one: `DAS_PACKAGE_DIR=/path/to/das_processor`. A source tree next to
`tests/` always wins over an installed copy.

Needs: Python 3.10+, numpy, scipy, pandas, matplotlib, sympy. `obspy`, `h5py` and `tqdm`
are **not** needed: if they are missing, empty stand-ins are installed; if they are present they
are simply not used by the tests (see below).

## What is covered

| File | Tests | Covers |
|---|---:|---|
| `test_das_io.py` | 48 | `load_DAS_files` (values, joining files, sample/channel selection, every sensitivity mode, integration, spikes, column labels, errors), legacy-metadata repair, `find_DAS_files` on real directory trees |
| `test_whale.py` | 47 | detector on synthetic data with planted calls (all modes), settings and input validation, template cache, report and figure handling, `detect_whales` chain step; `plot_whale_envelope` (detections on both panels, colour bar and dB reference, a later stream placed by absolute time, missing inputs) |
| `test_plotting.py` | 69 | numeric plot helpers, `plot_record_sections` (including the optional land station, the figure dpi, where the phase curves are drawn, AGC, T phase, band-pass, GMT script and event map calls), `plot_seismic_section`, `plot_seismic_enhanced`, `plot_seismic_2d` and `plot_seismic_zoom` (file names, image orientation) |
| `test_processor_methods.py` | 34 | the real `DASProcessor` with only file access replaced: decimation history, `load_event_data` (including the GPS header status), `calculate_trim_times`, `delete_event_data`, time-lapse windows loaded from or exported to HDF5 |
| `test_process_events.py` | 28 | event modes, skipped events, S3 download, `run_process_chain` parameter injection, duplicate log lines, `validate_sources` and the checks before a run |
| `test_convert_sources.py` | 28 | converting an older `sources.py`: fields moved into `earthquake`, renamed process-chain operations, comments and layout kept, warnings, files, backups and the `convert-sources` command, the automatic update in `load_config` and `create_global_params` |
| `test_maps.py` | 16 | event map: extent, reading netCDF-3 and netCDF4 grids (subset, decimation, 0-360 longitudes, fill values), colours; the drawing itself when cartopy is installed |
| `test_mseed.py` | 18 | `dfdas_to_mseed`: trace fields, int32 scaling and overflow, the three write modes, the output folder (created, or an error) |
| `test_su.py` | 15 | Seismic Unix and SEG-Y: header byte offsets (SU's `segy.h`, SEG-Y rev 1 binary header), both SU byte orders, the SEG-Y file layout, limits, and every header word `dfdas_to_su` sets |
| `test_decimate_channels.py` | 4 | `decimate_channels`: every n-th trace with its channel number and data, metadata, the first channel (also the nearest one), repeated decimation, the f-k filter's new spacing, errors |
| `test_normalize.py` | 4 | `normalize_traces`: RMS and standard deviation per channel (as pandas), dead and NaN traces, unknown strategy, metadata kept |
| `test_nsd.py` | 11 | noise spectral density: level of white noise, a tone at its frequency, files and metadata, globs, channel-range sets (step, NaN channels, empty sets), tables without files, the plot from files, tables or both |
| `test_coherence.py` | 11 | coherence matrix (a pair equals `scipy.signal.coherence` averaged over the band, filtered copies and independent noise, dead channels, errors, channel selection, files, the plot) and the coherence spectrum of a pair (equal to scipy, phase gives the delay, significance level, files, multi-pair plot) |
| `test_spectrogram.py` | 12 | spectrograms: a tone at its frequency, the noise level, a rising chirp, default segment length, the plot and its options, MiniSEED streams, traces and channel look-up, several channels in one figure |
| `test_envelope.py` | 9 | Hilbert envelope: along time on each channel (the moveout of a burst), normalised by the channel median, kept for the plot step; the plot, its colour settings and file names; `bandpass_filter`: band, high- and low-pass amplitudes, the Nyquist limit, NaN channels, errors, the record in meta, band-pass then envelope; f-k filter and band-pass together, each removing what the other keeps; the f-k trace spacing from the channel step (the same velocities for any step, uneven steps) |
| `test_correlation.py` | 16 | correlation with an external signal (time conversion, input types, lag sign, alignment across sampling rates and start times, polarity, ranking, band and lag window, files, the plot), autocorrelations (tones, noise, echoes, segments, channel ranges, files, the plot), and `cross_correlate` (the reference as a fibre channel number: nearest, outside the loaded channels, after a channel subset), the saved cross-correlation plots and channel map |
| `test_beamforming.py` | 9 | beamforming: a synthetic plane wave recovered on a bent cable (back azimuth, slowness) and on a straight one (signed slowness along it), Capon output, missing coordinates, files, power maps and the 2-D plots, errors (mostly skipped without ObsPy) |
| `test_stationxml.py` | 15 | response stages, shared objects, decimation stages, error cases |
| `test_api.py` | 15 | the package root (`__all__` resolves, lazy loading, `import *`), names re-exported from `das_processor.das_processor`, signatures chain steps rely on, and source-level checks that every `self.<name>` is defined and every call matches its definition |
| `test_config.py` | 15 | `das-processor init`, template loading (and that the template events validate and their process chains name existing methods and parameters), whale templates, what the wheel will contain |
| `test_coords.py` | 16 | coordinate cache (read once, edits noticed), azimuth, station names, coordinate degrading, the `earthquake` dict and the old layout |
| `test_filters_scaling.py` | 9 | int32 checks, FIR and Chebyshev design, zero-phase low-pass |
| `test_logging.py` | 9 | console/file levels from `verbose`, TRACE level, handlers |

## How they work

The tests exercise the package's own logic and replace only what sits at the edge of the
process. `fakes.py` provides stand-ins for ObsPy streams and traces (with a working
cross-correlation), HDF5 files, recording matplotlib objects, TauP, and the StationXML classes.
Each test patches the names the package module uses (`mock.patch.multiple(module, Stream=...)`),
so the result is the same whether or not the real libraries are installed. Numerics (scipy
filters, numpy, pandas) are always the real ones. `_support.py` finds the package and installs
the stand-ins for missing third-party modules.

## Why some tests use the real processor

`test_process_events.py` and the plot tests replace `DASProcessor` or its helpers with fakes, which
is fast but can hide a missing method. `test_processor_methods.py` and `test_mseed.py` run the real
methods, and the static checks in `test_api.py` read the source: a method that is called but never
defined (as `_reset_decimation_history` once was) fails them immediately.

## Known issue pinned by a test

`test_config.py` records that the template `sources.py` event `SUBSET` asks for the channel
range `mseed_IRIS_ALL`, which the template `defaults.py` does not define
(`KNOWN_UNDEFINED_RANGES`). Add the range or change the event, then empty that dictionary.

## What they do not cover

- Behaviour of the real `obspy`, `h5py`, TauP and S3: for that, add a few integration tests with
  small real files (one HDF5 file, one MiniSEED round trip, one StationXML validation).
- How the figures look. The plotting tests check what is drawn and saved, not the pixels.

## Adding a test

Put it in the file for the module, derive from the `...Case` base class there (it sets up the
fakes), and prefer asserting a property of the result (a value, a file name, a call that was or was
not made) over comparing against a stored output.
