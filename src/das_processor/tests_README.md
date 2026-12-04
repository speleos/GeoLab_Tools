# Tests

216 unit tests, about 6 seconds, standard library `unittest` only.

```bash
python -m unittest discover -s tests          # from the repository root
pytest tests                                  # also works: pytest collects unittest classes
python tests/test_whale.py                    # one file
```

The package is found automatically (the directory containing `das_processor.py`, next to or
below the folder that holds `tests/`). To point at another copy: `DAS_PACKAGE_DIR=/path/to/package`.

Needs: Python 3.9+, numpy, scipy, pandas, matplotlib, sympy. `obspy`, `h5py` and `tqdm` are
**not** needed: if they are missing, empty stand-ins are installed; if they are present they are
simply not used by the tests (see below).

## What is covered

| File | Tests | Covers |
|---|---:|---|
| `test_das_io.py` | 48 | `load_DAS_files` (values, joining files, sample/channel selection, every sensitivity mode, integration, spikes, column labels, errors), legacy-metadata repair, `find_DAS_files` on real directory trees |
| `test_whale.py` | 44 | detector on synthetic data with planted calls (all modes), settings and input validation, template cache, report and figure handling, `detect_whales` chain step |
| `test_plotting.py` | 39 | numeric plot helpers, `plot_record_sections`, `plot_seismic_section`, `plot_seismic_enhanced` |
| `test_process_events.py` | 20 | event modes, skipped events, S3 download, `run_process_chain` parameter injection, duplicate log lines |
| `test_mseed.py` | 16 | `dfdas_to_mseed`: trace fields, int32 scaling and overflow, the three write modes |
| `test_stationxml.py` | 15 | response stages, shared objects, decimation stages, error cases |
| `test_coords.py` | 11 | coordinate cache (read once, edits noticed), azimuth, station names, coordinate degrading |
| `test_filters_scaling.py` | 9 | int32 checks, FIR and Chebyshev design, zero-phase low-pass |
| `test_logging.py` | 9 | console/file levels from `verbose`, TRACE level, handlers |
| `test_api.py` | 5 | names re-exported from `das_processor`, signatures chain steps rely on |

## How they work

The tests exercise the package's own logic and replace only what sits at the edge of the
process. `fakes.py` provides stand-ins for ObsPy streams and traces (with a working
cross-correlation), HDF5 files, recording matplotlib objects, TauP, and the StationXML classes.
Each test patches the names the package module uses (`mock.patch.multiple(module, Stream=...)`),
so the result is the same whether or not the real libraries are installed. Numerics (scipy
filters, numpy, pandas) are always the real ones.

## What they do not cover

- Behaviour of the real `obspy`, `h5py`, TauP and S3: for that, add a few integration tests with
  small real files (one HDF5 file, one MiniSEED round trip, one StationXML validation).
- How the figures look. The plotting tests check what is drawn and saved, not the pixels.

## Adding a test

Put it in the file for the module, derive from the `...Case` base class there (it sets up the
fakes), and prefer asserting a property of the result (a value, a file name, a call that was or was
not made) over comparing against a stored output.
