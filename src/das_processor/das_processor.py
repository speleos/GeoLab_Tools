"""DAS processing pipeline: the ``DASProcessor`` class and ``process_events``.

Supporting code lives in sibling modules (``das_io``, ``coords``, ``stationxml``, ``filters``,
``scaling``, ``s3``, ``whale``, ``plotting``, ``_log``). Their public names are re-exported here, so
``from .das_processor import get_coordinates`` and similar imports keep working.
"""
from __future__ import annotations

# --- Standard library --------------------------------------------------------
import datetime
import inspect
import logging
import os
import time
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# --- Third party -------------------------------------------------------------
import h5py
import numpy as np
import pandas as pd
import scipy.fft as sfft
import scipy.signal as sps
from obspy import Stream, Trace, UTCDateTime
from obspy.core.util import AttribDict
from scipy import ndimage
from tqdm.auto import tqdm

# --- Local -------------------------------------------------------------------
# Names moved to sibling modules are re-exported here for backwards compatibility.
from ._log import _setup_logging, TRACE
from .coords import (  # noqa: F401
    clear_coords_cache, degrade_coordinates, encode_station_name, get_azimuth_dip,
    get_coordinates, get_earthquake, get_travel_times, is_legacy_earthquake,
    missing_earthquake_fields,
)
from .das_io import (  # noqa: F401
    convert_index_to_rel_time, create_time_axis, DASDataFrame, DictFile, find_DAS_files,
    get_data_indexes, get_filemeta, load, load_DAS_files, load_keys, save, save_to_DAS_file,
    str2datetime, unwrap, wrap,
)
from .filters import (  # noqa: F401
    design_decimation_fir, get_cheby2_coeffs, zerophase_chebyshev_lowpass_filter,
    zerophase_effective_fir,
)
from .plotting import PlottingMixin
from .s3 import get_data_from_S3  # noqa: F401
from .scaling import check_int32_scaling, INT32_MAX, INT32_SCALES  # noqa: F401
from .stationxml import station_xml_creation  # noqa: F401
from . import beamforming, coherence, correlation, nsd, su
from .whale import (
    DetectionParams, SpectrogramParams, WhaleResult, as_params, detect_baleen_whales,
    format_report, resolve_template,
)

logger = logging.getLogger(__name__)


# --- Standard library --------------------------------------------------------

# --- Third party -------------------------------------------------------------

# --- Local -------------------------------------------------------------------
# Names moved to sibling modules are re-exported here for backwards compatibility.



###########################################
############# Helper functions ############
###########################################


def create_global_params(defaults: Any, sources: Any, exec_params: dict[str, Any]) -> dict[str, Any]:
    """Constructs and returns the global configuration dictionary.

    When ``sources`` is the module imported from a ``sources.py`` file in an outdated
    layout, the file is converted first (with a warning and a backup, see
    ``convert.update_sources``) and the converted events are used; the module's
    ``sources`` is replaced by them too.
    """
    _refresh_sources(sources)
    return {
        "freq_params": defaults.freq_params,
        "exec_params": exec_params,
        "path_params": defaults.path_params,
        "trace_header": defaults.trace_header,
        "channel_ranges": defaults.channel_ranges,
        "offset_ranges": defaults.offset_ranges,
        "sources": sources.sources,
        "station_coordinates": defaults.station_coordinates,
        "acquisition_params": defaults.acquisition_params,
        "clock_offset": defaults.clock_offset,
    }

def _refresh_sources(sources: Any) -> None:
    """Update the ``sources.py`` behind an imported module, and reload its events."""
    path = getattr(sources, "__file__", None)
    if not path or Path(path).suffix != ".py":
        return
    from .config import load_module
    from .convert import update_sources
    result = update_sources(path)
    if result is not None and result.modified:
        sources.sources = load_module(path, "user_sources").sources


# Event modes. "load" (the default) cuts the window and loads it into the processor.
LOAD_MODE = "load"
EVENT_MODES = (LOAD_MODE, "time_lapse", "s3_download", "delete_data")
# Modes that act on files rather than loading data into the processor
_NO_LOAD_MODES = ("time_lapse", "s3_download", "delete_data")


def _event_mode(source: Mapping[str, Any]) -> str:
    """The event's mode; a missing or empty mode, and the old ``"seismic"``, mean ``"load"``."""
    mode = source.get("mode") or LOAD_MODE
    return LOAD_MODE if mode == "seismic" else mode


def _source_dict(sources) -> Mapping[str, Any]:
    """Accept the ``sources`` dict or the ``sources`` module that defines it."""
    return sources if isinstance(sources, Mapping) else sources.sources


def _event_field_errors(config: Mapping[str, Any]) -> list[str]:
    """Problems with one event definition (an empty list when it is valid)."""
    errors = []
    mode = _event_mode(config)

    if "start_time" not in config:
        errors.append("Missing required field: 'start_time'")
    if "window_duration" not in config and "end_time" not in config:
        errors.append("Must have either 'window_duration' or 'end_time'")

    if mode not in EVENT_MODES:
        errors.append(f"Unknown mode {config.get('mode')!r}; use one of {', '.join(EVENT_MODES)}")
    if config.get("mode") == "seismic":
        errors.append("mode 'seismic' is deprecated: leave 'mode' out (or use 'load')")

    if mode == "time_lapse":
        for field in ("end_time", "window_duration"):
            if config.get(field) is None:
                errors.append(f"time_lapse events need '{field}'")
    elif mode == "s3_download":
        for field in ("end_time", "s3_bucket", "endpoint_url", "DAS_data_path"):
            if field not in config:
                errors.append(f"s3_download events need '{field}'")

    if mode not in ("s3_download", "delete_data") and "channel_ranges" not in config:
        errors.append("Missing required field: 'channel_ranges'")

    eq = config.get("earthquake")
    if eq is not None and not isinstance(eq, Mapping):
        errors.append("'earthquake' must be a dict")
    elif is_legacy_earthquake(config):
        errors.append("type 'seismic' with top-level coordinates is deprecated: put latitude, "
                      "longitude, depth and magnitude in an 'earthquake' dict")
    if eq is None or isinstance(eq, Mapping):
        for field in missing_earthquake_fields(config):
            errors.append(f"Earthquake missing required field: '{field}'")

    return errors


def validate_sources(sources) -> dict:
    """
    Check every event definition and return ``{event: [error messages]}`` for the
    events with problems (an empty dict when all are valid). ``sources`` is the
    ``sources`` dict or the ``sources`` module.

    Rules:
    1. Each event needs 'start_time' and either 'window_duration' or 'end_time'.
    2. 'mode' is optional (default "load"); otherwise one of EVENT_MODES.
       time_lapse needs 'end_time' and 'window_duration'; s3_download needs
       'end_time', 's3_bucket', 'endpoint_url' and 'DAS_data_path'.
    3. Every event except s3_download and delete_data needs 'channel_ranges'.
    4. An 'earthquake' dict needs 'latitude', 'longitude', 'depth' and 'magnitude'.
    5. The old layout (mode/type "seismic", earthquake fields at the top level) is
       reported as deprecated; it still runs.
    """
    validation_errors = {}
    for name, config in _source_dict(sources).items():
        errors = _event_field_errors(config)
        if errors:
            validation_errors[name] = errors
    return validation_errors

def validate_source_channel_ranges(
    events_to_process: list[str], global_params: dict
) -> None:
    sources = global_params.get("sources", {})
    channel_ranges = global_params.get("channel_ranges", {})

    for event in events_to_process:
        if event not in sources:
            continue
        source = sources[event]
        if _event_mode(source) in _NO_LOAD_MODES:
            continue

        source_type = source.get("channel_ranges")
        if source_type not in channel_ranges:
            raise ValueError(
                f"{event}: '{source_type}' does not exist in the defined channel_ranges."
            )

def _check_station(events_to_process: list[str], global_params: dict) -> None:
    """Earthquakes need ``exec_params["station"]`` in ``station_coordinates`` (for the P arrival)."""
    sources = global_params.get("sources", {})
    station = global_params.get("exec_params", {}).get("station")
    station_coordinates = global_params.get("station_coordinates", {})
    if station in station_coordinates:
        return
    for event in events_to_process:
        source = sources.get(event)
        if source is not None and _event_mode(source) == LOAD_MODE and get_earthquake(source):
            raise KeyError(f"{event}: exec_params['station'] = {station!r} is not a key of "
                           "station_coordinates; earthquakes need it for the P arrival.")


def _validate_event_fields(
    events_to_process: list[str], global_params: dict
) -> None:
    """Check the fields the selected events need before anything runs.

    Raises ValueError for an earthquake without its parameters or a time_lapse event
    without 'end_time'/'window_duration'; warns about the deprecated "seismic" layout.
    """
    sources = global_params.get("sources", {})

    for event in events_to_process:
        source = sources.get(event)
        if source is None:
            continue

        if source.get("mode") == "seismic":
            logger.warning(f"{event}: mode 'seismic' is deprecated; leave 'mode' out (or use 'load').")
        if is_legacy_earthquake(source):
            logger.warning(f"{event}: type 'seismic' with top-level coordinates is deprecated; "
                           "put latitude, longitude, depth and magnitude in an 'earthquake' dict.")

        missing_fields = missing_earthquake_fields(source)
        if missing_fields:
            raise ValueError(f"{event}: earthquakes require {', '.join(missing_fields)}.")

        if _event_mode(source) == "time_lapse":
            missing = [f for f in ("end_time", "window_duration") if source.get(f) is None]
            if missing:
                raise ValueError(f"{event}: time_lapse events require {', '.join(missing)}.")


        


########################################
###### Event processing functions ######
########################################

def _run_event_mode(DAS: DASProcessor, event: str, event_mode: str) -> bool:
    """Run the step selected by the event's ``mode`` and report whether data was loaded.

    Modes: "time_lapse" (processed window by window), "s3_download", "delete_data";
    "load" (and any other value) loads the event's data. The first three load nothing, so they
    always return False.
    """
    success = False
    if event_mode == "time_lapse":
        logger.info(f"Processing time lapse for event: {event}")
        DAS.process_time_lapse(event)

    elif event_mode == "s3_download":
        logger.info(f"Downloading data from S3 for event: {event}")
        downloaded = get_data_from_S3(
            bucket_name=DAS.event_info["s3_bucket"],
            endpoint_url=DAS.event_info["endpoint_url"],
            starttime=UTCDateTime(DAS.event_info.get("start_time")),
            endtime=UTCDateTime(DAS.event_info.get("end_time")),
            local_path=DAS.event_info["DAS_data_path"],
            unsigned=DAS.event_info.get("unsigned", False)
        )
        if downloaded:
            logger.info(f"S3 download for {event} completed successfully.")
        else:
            logger.error(f"S3 download for {event} failed.")
    elif event_mode == "delete_data":
        logger.info(f"Deleting data for event: {event}")
        DAS.delete_event_data(event)
    else:
        if event_mode != LOAD_MODE:
            logger.warning(f"Unknown mode {event_mode!r} for {event}: loading the data as for 'load'.")
        # Load event (check if files exist, load data, populate metadata)
        logger.info(f"Loading event data for event: {event} in mode: {event_mode}")
        success = DAS.load_event_data(event, mode=event_mode)
    return success


def _run_event_chain(DAS: DASProcessor, event: str) -> None:
    """After a successful load: log what was loaded and run the event's process chain."""
    logger.info(f"Event data loaded successfully for event: {event}\n"
                 f"Shape of DAS data (samples x channels): {DAS.dfdas.shape}\n"
                 f"DFDAS start time: {DAS.datetime_start}, duration: {DAS.duration} seconds.")

    event_info = DAS.sources.get(event, {})
    process_chain = event_info.get('process_chain')
    if process_chain: # This evaluates to True if it's a non-empty list
        logger.info(f"Executing process chain for {event}...")
        DAS.run_process_chain()
        logger.info("Process chain completed.")
    else:
        logger.warning(f"No process chain defined for {event}. Skipping automated steps.")


def process_events(events_to_process: list[str], global_params: dict[str, Any]):
    """Process each requested event: load its data (or run its special mode) and run
    its process chain.

    Events not defined in ``global_params["sources"]`` are skipped with a warning.
    Returns the ``DASProcessor`` of the last event processed, or None when none of
    the events is defined.
    """
    _setup_logging(verbose=global_params.get("exec_params", {}).get("verbose"))
    
    sources = global_params.get("sources", {})
    station = global_params.get("exec_params", {}).get("station", "")   
    station_coordinates = global_params.get("station_coordinates", {})
    exec_params = global_params.get("exec_params", {})

    # Execution parameters go to the log file, and to the console when verbose is enabled
    logger.debug("EXEC Parameters are:")
    for key, value in exec_params.items():
        if value:
            logger.debug(f"{key}: {value}")
    logger.debug('#############################')

    validate_source_channel_ranges(events_to_process, global_params)
    _validate_event_fields(events_to_process, global_params)
    _check_station(events_to_process, global_params)

    if not any(event in sources for event in events_to_process):
        logger.error(f"List of events to process ({events_to_process}) did not match any event in sources.py.")
        logger.warning("Nothing to process.")
        return None
    
    logger.info("######################")
    logger.info('»»» Processing event windows.')
    DAS = None
    for event in tqdm(events_to_process, desc="Processing events"):
        if not event in sources:
            valid_events = "\n".join(key for key in sources)
            logger.warning(f'{event} not in list of defined events.\nValid events are:\n{valid_events}')
            continue
        else:
            logger.info(f'Working on event: {event}.')

        logger.info('#########################\n#########################\n\n')
        logger.info(f'Processing event {event}. station: {station}, station_coordinates: {station_coordinates.get(station)}')

        start_time_event = time.time()

        # 1. Initialize
        DAS = DASProcessor(global_params)
        DAS.event_info = sources.get(event, {})

        # Get the operation mode ("load" when not specified)
        event_mode = _event_mode(DAS.event_info)
        logger.info(f"Event mode: {event_mode}")

        with DAS.temporary_event_paths(event):
            # 2. Run the mode (load data, time lapse, S3 download or delete)
            success = _run_event_mode(DAS, event, event_mode)

            # 3. Check result
            if success:
                _run_event_chain(DAS, event)
            elif event_mode not in _NO_LOAD_MODES:
                logger.error(f"Event processing failed or no data was found for event: {event}")

            end_time_event = time.time()
            elapsed_time = end_time_event - start_time_event

        logger.info(f"\n>>> FINISHED: {event}")
        logger.info(f">>> Execution time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        logger.info("#########################\n")

        if event_mode in _NO_LOAD_MODES:
            logger.info(f'Processing mode "{event_mode}" does not require data loading.\nNo data is available for further processing.')
        else:
            logger.info(f"Loaded data for {event} was returned.")

    if DAS is None:
        logger.warning("No data loaded.")
    return DAS

# define class for storing results

class DASProcessor(PlottingMixin):
    def __init__(self, global_params: dict[str, Any]) -> None:
        self.exec_params = global_params.get('exec_params', {})
        self.path_params = global_params.get('path_params', {})
        self.sources = global_params.get('sources', {})
        self.channel_ranges = global_params.get('channel_ranges', {})
        self.offset_ranges = global_params.get('offset_ranges', {})
        self.station_coordinates = global_params.get('station_coordinates', {})
        self.acquisition_params = global_params.get('acquisition_params', {})
        self.trace_header = global_params.get('trace_header', {})
        self.freq_params = global_params.get('freq_params', {})
        self.clock_offset = global_params.get('clock_offset',0)
        self.gps_locked = None   # set per event: the source's "GPS", corrected by the file header

        self.stationxml_params = {}
        self.dfdas_decimation_steps = []    
        self.network = self.exec_params.get("network", "XX")  # Default to '5V' if not specified

        # Internal state
        self.event_info = {}
        self.files = []
        self.dfdas = None
        self.mseed_stream = None
        self.filemeta = None
        self.roi_step = 0
        self.first_chan = 0
        self.last_chan = 0
        self.event= None
        self.filename_suffix = ""
        self.nsd_files = []          # files written by the last calculate_nsd
        self.nsd_tables = []         # and its tables (metadata in DataFrame.attrs)
        self.coherence_matrix = None  # last calculate_coherence_matrix (DataFrame)
        self.coherence_file = None
        self.coherence_spectrum = None  # last calculate_coherence_spectrum (DataFrame)
        self.channel_spectrogram = None  # last plot_channel_spectrogram (dict)
        self.channels_spectrogram = None  # last plot_channels_spectrogram (dict)
        self.hilbert_envelope = None      # last calculate_hilbert_envelope (DataFrame)
        self.external_correlation = None  # last correlate_external (ExternalCorrelation)
        self.autocorrelation = None   # last calculate_autocorrelation (DataFrame)
        self.autocorrelation_file = None
        self.beamforming = None       # last beamform (DataFrame)
        self.beamforming_file = None
        self.beamforming_maps = None  # and its power maps (BeamMaps)
        
        # New attributes to store parameters calculated during processing
        self.datetime_start = None
        self.duration = None
        self.channels = []
        self.figsize = (10, 8) # Default

    # Channel Results
        self.channels = np.array([])
        self.min_channel = []
        self.max_channel = []
        self.channel_step = []
        self.chIndex = []

        self.whale_figure = None   # last figure drawn by baleen_whale_detector / detect_whales
        self.whale_result = None   # last WhaleResult from detect_whales

        # Set up basic logging configuration with execution timestamp
        _setup_logging(verbose=self.exec_params.get("verbose"))


    @staticmethod
    def _make_step(
        factor: int, input_rate: float, *,
        b: np.ndarray | None = None, a: np.ndarray | None = None,
        fir: np.ndarray | None = None, label: str | None = None,
    ) -> dict[str, Any]:
        if (fir is None) == (b is None or a is None):
            raise ValueError("Provide either fir, or both b and a.")
        return {
            "factor": int(factor),
            "input_sampling_rate": float(input_rate),
            "fir": None if fir is None else np.asarray(fir),
            "b": None if b is None else np.asarray(b),
            "a": None if a is None else np.asarray(a),
            "label": label,
        }

    def get_decimation_steps(self) -> list:
        """Steps applied to self.dfdas, then those applied to the current stream."""
        st_steps = (getattr(self.mseed_stream, "decimation_steps", [])
        if self.mseed_stream is not None else [])
        return list(self.dfdas_decimation_steps) + list(st_steps)
    
    def _reset_decimation_history(self, domain: str) -> None:
        """Forget the decimation steps recorded for ``domain``.

        ``"dfdas"``: the steps applied to ``self.dfdas``; they are kept until new data
        is loaded, which is when this is called.
        ``"stream"``: the steps applied to the MiniSEED stream. They are stored on the
        stream itself (``stream.decimation_steps``) and go with it, and
        ``dfdas_to_mseed`` builds a new Stream, so there is nothing to clear: an
        existing stream keeps the history that describes it.
        """
        if domain == "dfdas":
            self.dfdas_decimation_steps = []
        elif domain != "stream":
            raise ValueError(f"domain must be 'dfdas' or 'stream', got {domain!r}")

    def get_current_params(self) -> dict[str, Any]:
        """Returns the internal state in the old dictionary format for compatibility."""
        return {
            'exec_params': self.exec_params,
            'path_params': self.path_params,
            'acquisition_params': self.acquisition_params,
            'sources': self.sources,
            'station_coordinates': self.station_coordinates,
            'freq_params': self.freq_params,
            'netwrk': self.network,
            'trace_header': self.trace_header[self.network],
            'stationxml_params': {**self.stationxml_params,
                                  "decimation_steps": self.get_decimation_steps()},
        }
    
    @contextmanager
    def temporary_event_paths(self, event_name):
        """
        Temporarily overrides paths and execution parameters for a specific event 
        and restores them automatically.
        """
        # 1. Store original values safely from their respective dictionaries
        original_paths = {k: self.path_params.get(k) for k in ["experiment_path", "MSEED_path", "events_path"]}
        original_exec = {"save_DFDAS": self.exec_params.get("save_DFDAS")}


        path_overrides = {
            "experiment_path": self.event_info.get("DAS_data_path"),
            "MSEED_path": self.event_info.get("mseed_output_path"),
            "events_path": self.event_info.get("events_path"),
        }
        exec_overrides = {
            "save_DFDAS": self.event_info.get("save_DAS_event")
        }

        try:
            # 3. Apply path overrides (checking explicitly for None so empty strings/False aren't skipped)
            for key, new_val in path_overrides.items():
                if new_val is not None:
                    logger.info(f"Override: Setting path_params[{key}] to {new_val}")
                    self.path_params[key] = new_val

            # Apply execution overrides (using 'is not None' so False is successfully set!)
            for key, new_val in exec_overrides.items():
                if new_val is not None:
                    logger.info(f"Override: Setting exec_params[{key}] to {new_val}")
                    self.exec_params[key] = new_val

            yield  # <--- Processing runs here

        finally:
            # 4. RESET to original defaults securely
            for key, old_val in original_paths.items():
                self.path_params[key] = old_val

            for key, old_val in original_exec.items():
                self.exec_params[key] = old_val

            logger.info("Paths and execution parameters restored to defaults.")

    def run_process_chain(self, suffix=""):
        """
            Iterates through the 'process_chain' defined in the source
            and executes methods dynamically.
            Passes a suffix (e.g., '_timelapse_1') to methods for unique filenames.
            The stored chain definition is never modified, so this method can be
            called repeatedly with different suffixes.
        """

        chain = self.event_info.get('process_chain', [])

        for step in chain:
            operation = step.get('operation')

            # Work on a copy: the original step['params'] stays untouched
            params = dict(step.get('params') or {})

            logger.info(f"Processing step: {operation} with params: {params}")
            
            if not hasattr(self, operation):
                logger.warning(f"Method {operation} not found in DASProcessor.")
                continue

            method = getattr(self, operation)
            
            # 1. Accepted arguments of the method
            sig = inspect.signature(method)
            accepted_keys = sig.parameters.keys()
            accepts_kwargs = any(
                p.kind is inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )

           # 2. Inject runtime values (only into the copy)
            if 'event' in accepted_keys and 'event' not in params:
                params['event'] = self.event

            # 'suffix' always comes from the current call, so a stale value
            # can never leak in from a previous run
            if 'suffix' in accepted_keys:
                params['suffix'] = suffix

            # 3. Filter to what the method accepts (unless it takes **kwargs)
            if accepts_kwargs:
                call_params = params
            else:
                call_params = {k: v for k, v in params.items() if k in accepted_keys}

            # 4. Call
            method(**call_params)
            logger.info(f"Completed step: {operation}")

    def get_time_lapse_windows(self):
        """Generates start times for continuous windows."""
        start_time = UTCDateTime(self.event_info.get("start_time"))
        end_time = UTCDateTime(self.event_info.get("end_time"))
        duration = self.event_info.get("window_duration")

        start_times = []
        current = start_time
        while current < end_time:
            start_times.append(current)
            current += datetime.timedelta(seconds=duration)

        logger.info(f'{len(start_times)} windows of {duration}s to process')
        return start_times, duration
    
    def process_time_lapse(self, event):
        """Main loop for time-lapse processing."""
        logger.info(f'»»» Working on time lapse: {event}')
        
        # 1. Generate the windows
        start_times, window_duration = self.get_time_lapse_windows()
        self.duration = window_duration # Set window length for the processor

        # 2. Iterate through windows
        for i, start_dt in enumerate(tqdm(start_times, desc="Time lapse windows")):
            # The suffix names this window's files: its HDF5 export and the chain's outputs
            self.filename_suffix = f"_{start_dt.strftime('%Y%m%d_%H%M')}"
            window_hdf5 = self._event_hdf5_path(event)

            logger.info(f"\n--- Processing Window {i+1}/{len(start_times)}: {start_dt} ---")
            if os.path.exists(window_hdf5):
                logger.info(f"Window {i+1}/{len(start_times)} already exported: loading {window_hdf5}")

            # Update the start time for this iteration
            self.datetime_start = start_dt

            # 3. Load data for this specific window: from its HDF5 export if there is one,
            # otherwise from the raw files (and exported when save_DFDAS is on)
            success = self.load_event_data(event, mode="time_lapse")

            if success:
                # 4. Execute the chain for this window
                # We pass a suffix so plots/files are named uniquely
                self.run_process_chain(suffix=self.filename_suffix)
                
                # Clean up memory/cache for next window
                self.mseed_stream = None 
                self.dfdas = None
            else:
                logger.warning(f"Skipping window {i+1} due to loading error.")

        self.filename_suffix = ""
        return False

    def _event_hdf5_path(self, event):
        """Where the event's window is exported: ``<events_path>/<event>.hdf5``, spaces
        replaced by underscores. A time_lapse window adds its suffix (``_YYYYmmdd_HHMM``)."""
        events_path = self.path_params.get("events_path") or "."
        suffix = self.filename_suffix if _event_mode(self.event_info) == "time_lapse" else ""
        return os.path.join(events_path, f'{event.replace(" ", "_")}{suffix}.hdf5')

    def delete_event_data(self, event, dry_run=True):
        """Delete raw DAS files overlapping the event's configured time range.

        The range is ``start_time`` plus either ``end_time`` or a ``duration`` in seconds
        (``window_duration`` is accepted too). With ``dry_run`` (the default) the files are
        only listed. Returns ``[]`` when no file overlaps the range.
        """
        info = self.event_info
        duration_event = info.get("duration", info.get("window_duration"))
        if info.get("start_time") is None or (info.get("end_time") is None and duration_event is None):
            raise ValueError(
                f"Event {event!r} must define both 'start_time' and 'end_time' or 'start_time' and 'duration' "
                "to delete its DAS data."
            )

        start_time = UTCDateTime(info["start_time"])
        if info.get("end_time") is None:
            if not isinstance(duration_event, (int, float)):
                raise ValueError(f"Event {event!r} has an invalid 'duration' value.")
            end_time = start_time + datetime.timedelta(seconds=duration_event)
        else:
            end_time = UTCDateTime(info["end_time"])

        duration = end_time - start_time          # UTCDateTime - UTCDateTime is a float (seconds)
        if duration <= 0:
            raise ValueError(f"Event {event!r} has an invalid time range.")

        experiment_path = self.path_params.get("experiment_path")
        if not experiment_path:
            raise ValueError("The DAS experiment path is not configured.")

        files, _, _ = find_DAS_files(
            experiment_path,
            start=start_time.datetime,       # find_DAS_files works with datetime objects
            duration=duration,
            show_header_info=self.exec_params.get("verbose", False),
            load_file_from_start=False,
        )

        logger.warning(f"WARNING: deleting raw DAS data for event {event}.")
        logger.info(f"Deletion summary:\n"
            f"  Time range: {start_time} to {end_time}\n"
            f"  Experiment path: {experiment_path}\n"
            f"  {len(files)} files selected :")
        for filepath in files:
            logger.info(f"  - {filepath}")

        if not files:
            logger.warning(f"No DAS files found for event {event}; nothing was deleted.")
            return []

        if dry_run:
            logger.info(f"Dry run: no DAS files deleted for event {event}.")
        else:
            for filepath in files:
                os.remove(filepath)
            logger.info(f"Deleted {len(files)} DAS files for event {event}.")

        return files

    def load_event_data(self, event, mode='seismic', replace_DAS=False):
        """
        The main pipeline execution method. 
        """
        logger.info(f'Working on event: {event}.')

        # 1. Initial setup
        self.dfdas = None
        self.dfdas_offsets = None
        self.mseed_stream = None
        self.event = event
        station = self.exec_params.get("station")
        
        # reset decimation history
        self._reset_decimation_history(domain='dfdas')

        # What the event definition says about the clock; the file header may correct it
        self.gps_locked = bool(self.sources.get(event, {}).get("GPS", False))
        
        # 2. Get initial trim times
        if mode != "time_lapse":
            # Standard logic using station files
            self.figsize, self.datetime_start, self.duration = self.calculate_trim_times(event,station)
        else:
            # Time Lapse Logic: 
            # self.datetime_start was already set by process_time_lapse loop.
            # We MUST ensure it is a native datetime object for simpledas compatibility.
            if hasattr(self.datetime_start, 'datetime'):
                self.datetime_start = self.datetime_start.datetime
            self.figsize = (10, 8) # Default for time-lapse

        # 3. Locate files and metadata
        self.locate_event_data(event)
        if not self.files:
            logger.error(f"No files found for {event}. Execution aborted for this event.")
            return False 
        
        # 4. Handle Stale GPS Logic
        # The event says the clock was not GPS-locked, but the file header says it was:
        # the clock offset must not be applied, so recompute the window.
        if not self.gps_locked and self._header_gps_locked() and mode != "time_lapse":
            logger.warning("GPS information was stale. Recalculating start times.")
            self.gps_locked = True
            self.figsize, self.datetime_start, self.duration = self.calculate_trim_times(event, station)
            # Re-locate files with updated time
            self.locate_event_data(event)

        # 5. Check if we found anything
        if not self.files:
            logger.warning(f'No data available for event {event}. Skipping!')
            return False # Signal to the loop to continue

        # 6. Calculate Channels
        self.channels, min_ch, max_ch, ch_step = self.calculate_channels(event)

        # Exit early if channels array is empty
        if self.channels.size == 0:  # Use .size for NumPy arrays
            logger.error(f"No valid channels found for event {event}. Exiting.")
            return False

        # 7. Final Load
        self.load_dfdas_file(event, replace_DAS=replace_DAS)

        logger.debug(f"LOAD_EVENT_DATA: Event {event} loaded successfully with {len(self.channels)} channels.")
        
        return True # Success!

    def locate_event_data(self,event):

        events_path = self.path_params.get("events_path")
        experiment_path = self.path_params.get("experiment_path")
        hdf5_file = self._event_hdf5_path(event)

        self.event=event

        logger.info(f'Finding files for event: {event}')
        logger.info(f'Trying file list from {events_path}')

        if os.path.exists(hdf5_file):
            self.files=[hdf5_file]
            with h5py.File(self.files[0], "r") as hf_in:
                self.roi_step=hf_in['/demodSpec/roiDec'][0]
                self.first_chan = hf_in['/header/channels'][0]
                self.last_chan = hf_in['/header/channels'][-1]
                ap = self.acquisition_params 
                ap["roi_step"]=hf_in['/demodSpec/roiDec'][0]
                ap["gps_status"]=hf_in['/monitoring/Gps/gpsStatus'][()]
                ap["gauge_length"]=hf_in['/header/gaugeLength'][()]
                ap["dx"]=hf_in['/header/dx'][()]
                
                # Calculate overlap using the newly updated dictionary
                ap["overlap"] = ap["roi_step"] * ap["dx"] / ap["gauge_length"]
        else:
            logger.info(f'Local HDF5 not found. Searching raw data in {experiment_path}')
            date_start= self.datetime_start.strftime("%Y%m%d")
            target_path=Path(experiment_path) / date_start
            if not target_path.exists():
                logger.warning(f"Skipping event {event} due to missing directories.")
                self.files = []
                return self.files, 0, 0, 0
           
           # If check passes, proceed to raw data metadata extraction 
            self.get_roi_step(experiment_path, self.datetime_start)

        return self.files, self.roi_step, self.first_chan, self.last_chan

    def _header_gps_locked(self) -> bool:
        """True when the file header's GPS status (``acquisition_params["gps_status"]``) is 0.

        OptoDAS codes: 0 = GPS locked, other values (e.g. 6) = no GPS. A boolean is
        not a header code, so it never counts as locked.
        """
        status = self.acquisition_params.get("gps_status")
        if status is None or isinstance(status, (bool, np.bool_)):
            return False
        try:
            return int(status) == 0
        except (TypeError, ValueError):
            return False

    def get_roi_step(self, path, datetime_start):
        """
        Extracts ROI and acquisition metadata from DAS files.
        Updates self.acquisition_params directly.
        """
        # Call simpledas using parameters stored in the class
        files, chIndex, samples = find_DAS_files(
            path,
            start=datetime_start,
            duration=datetime.timedelta(hours=1),
            show_header_info=self.exec_params.get("verbose"),
            load_file_from_start=True
        )

        if len(files) == 0:
            self.files = []
            self.roi_step = 0
            self.last_chan = 0
            self.first_chan = 0
        else:
            self.files = files
            with h5py.File(self.files[0], "r") as hf_in:
                # Update individual attributes
                self.first_chan = hf_in['/header/channels'][0]
                self.last_chan = hf_in['/header/channels'][-1]
                self.roi_step = hf_in['/demodSpec/roiDec'][0]

                # Update the shared acquisition dictionary
                ap = self.acquisition_params # Shorthand reference
                ap["roi_step"] = self.roi_step
                ap["gps_status"] = hf_in['/monitoring/Gps/gpsStatus'][()]
                ap["gauge_length"] = hf_in['/header/gaugeLength'][()]
                ap["dx"] = hf_in['/header/dx'][()]
                ap["original_sample_rate"] = 1.0 / hf_in['/header/dt'][()]
                ap["sensitivity"] = hf_in['/header/sensitivities'][0][0]
                ap["sensitivityUnits"] = hf_in['/header/sensitivityUnits'][0].decode('utf-8')
                
                # Calculate overlap
                ap["overlap"] = ap["roi_step"] * ap["dx"] / ap["gauge_length"]

        return self.files, self.roi_step, self.first_chan, self.last_chan

    def calculate_trim_times(self, event, station=None):
        """
        Calculates figure size, start time, and duration for the event.
        Stores results in self.figsize, self.datetime_start, and self.duration.
        """

        ep = self.exec_params
        einfo = self.event_info
        if station is None:
            station = ep.get("station")

        window_duration = einfo.get("window_duration")
        if window_duration is None:
            # the times are strings in sources.py; UTCDateTime - UTCDateTime is seconds
            window_duration = UTCDateTime(einfo.get("end_time")) - UTCDateTime(einfo.get("start_time"))
            logger.warning(f"`window_duration` was not set for {event}. Calculated from `start_time` and `end_time`.")
        window_in = einfo.get("window_in") or 0
        earthquake = get_earthquake(einfo)

        logger.info(f'Processing event {event}'
                    + (' (earthquake)' if earthquake else f', of the type {einfo.get("type")}'))
        logger.info('Calculating trim times and figure sizes...')

        # Determine clock offset: none when the clock was GPS-locked
        gps_locked = self.gps_locked if self.gps_locked is not None else bool(einfo.get("GPS", False))
        if gps_locked:
            self.clock_offset = 0
        else:
            if self.clock_offset == 0:
                logger.warning("No GPS timing reported, but clock was not corrected.\n"
                      "Revise 'clock_offset' parameter in defaults.py")

        # Earthquakes: the window is aligned on the P arrival; other events start at start_time
        if earthquake:
            self.figsize = (10, 3)
            # Assuming get_travel_times is an external helper
            arrivals_p, arrivals_s = get_travel_times(
                event, 
                self.get_current_params(), # Helper to package params if needed
                self.station_coordinates[station]["latitude"], 
                self.station_coordinates[station]["longitude"]
            )
            
            # Calculate start time with offset
            base_time = UTCDateTime(einfo.get("start_time"))
            if not arrivals_p:
                raise ValueError(f"{event}: TauP found no P arrival at station {station}.")
            trim_time = base_time + arrivals_p[0].time - window_in + datetime.timedelta(seconds=self.clock_offset)
            logger.info(f'Time offset correction of {self.clock_offset}s applied.')
        else:
            self.figsize = (10, 8)
            trim_time = UTCDateTime(einfo.get("start_time")) - window_in
            logger.info("Time offset not corrected.")

        # Store results in the class instance
        self.datetime_start = trim_time.datetime
        self.duration = datetime.timedelta(seconds=window_duration + window_in)

        logger.info(f'Datetime start: {self.datetime_start}')
        return self.figsize, self.datetime_start, self.duration

    def trim_DAS_data(self, event):
        """
        Trims the DAS data to the specified time window.
        """
        window_in = pd.to_timedelta(self.event_info.get("window_in") or 0, unit='s')
        window_duration = pd.to_timedelta(self.event_info.get("window_duration"), unit='s')
        start_time = pd.to_datetime(self.event_info.get("start_time"))

        self.dfdas = self.dfdas.truncate(before=start_time - window_in, after=start_time + window_duration)
        logger.info("%s %s %s %s", 'DAS data trimmed from ', start_time - window_in, ' to ', start_time + window_duration)
        logger.info("%s %s", 'with a start time of ', start_time)

        return self.dfdas

    def load_dfdas_file(self, event, replace_DAS=False):
        """
        Loads the actual DAS data into self.dfdas. 
        Uses the results from locate_event_data if they exist.
        """
        # Accessing class attributes
        ep = self.exec_params
        pp = self.path_params
        ap = self.acquisition_params
        
        datetime_start = self.datetime_start
        duration = self.duration
        channels = self.channels
        
        einfo = self.event_info
        event_type = einfo.get("type")

        is_special_type = event_type in ['spectrogram', 'whales', 'spectrogram_currents']
        # the exported window (for time_lapse, this window's file)
        local_hdf5 = self._event_hdf5_path(event)

        # 1. Logic to decide WHERE to load from
        if is_special_type or replace_DAS:
            self.files, ch_idx, samples = find_DAS_files(
                pp.get("experiment_path"), channels=channels, 
                start=datetime_start, duration=duration, load_file_from_start=False
            )
            self.dfdas = load_DAS_files(self.files, ch_idx, samples, integrate=False)
        else:
            if os.path.exists(local_hdf5):
                try:
                    self.files = [local_hdf5]
                    # This avoids channel re-numbering
                    ch_idx, samples = get_data_indexes(self.files[0])
                    logger.debug("%s", self.files[:])
                    self.dfdas = load_DAS_files(self.files, ch_idx, samples, integrate=False)
                except ValueError:
                    # Fallback to experiment path if local HDF5 fails
                    self.files, ch_idx, samples = find_DAS_files(
                        pp.get("experiment_path"), channels=channels, 
                        start=datetime_start, duration=duration, load_file_from_start=False
                    )
                    self.dfdas = load_DAS_files(self.files, ch_idx, samples, integrate=False)
            else:
                self.files, ch_idx, samples = find_DAS_files(
                    pp.get("experiment_path"), channels=channels, 
                    start=datetime_start, duration=duration, load_file_from_start=False
                )
                self.dfdas = load_DAS_files(self.files, ch_idx, samples, integrate=False)

        self.dfdas = DASDataFrame(self.dfdas, meta=self.dfdas.meta)

        # 2. Sanity check using acquisition_params (updated by previous methods)
        if einfo.get("GPS") and not self._header_gps_locked():
            logger.warning("Event defined as having locked GPS, but file header indicates otherwise.\nClock offset should be calculated.")

        logger.debug(f'chIndex: {ch_idx}')
        logger.debug(f'columns: {self.dfdas.columns}')

        # 3. Store Metadata
        self.filemeta = get_filemeta(self.files[0], 2)

        # 3.1 update self.roi_step in case it was not set before (0 means not set)
        if not self.roi_step:
            logger.warning("ROI step was not set upon loading. Retrieving from file metadata.")
            self.roi_step = self.filemeta['demodSpec']['roiDec'][0]
            ap["roi_step"] = self.roi_step

        # 3.2 Update self.last_chan if it was not set before (0 means not set; the
        # first channel can legitimately be 0, so it is not checked)
        if not self.last_chan:
            logger.warning("Last channel was not set upon loading. Retrieving from file metadata.")
            self.last_chan = self.filemeta['header']['channels'][-1]
            ap["last_chan"] = self.last_chan

        # 4. Save if required
        if ep.get("save_DFDAS"):
            os.makedirs(os.path.dirname(local_hdf5), exist_ok=True)
            file_exists = os.path.exists(local_hdf5)
            
            if file_exists and not replace_DAS:
                logger.info(f'Local HDF5 already exists for event {event}. Skipping save.')
            else:
                if file_exists:
                    logger.info(f'Local HDF5 already exists for event {event}. Overwriting.')

                filename_out = save_to_DAS_file(
                    self.dfdas, local_hdf5, "processed", **self.filemeta
                    )
                logger.info(f'Window for event {event} saved to {filename_out[0]}')

        # 5. populate offsets to make it easier to track channels in the DataFrame. This is useful for plotting and analysis.
        self.dfdas_offsets = self.dfdas.columns.to_numpy()

        return self.files, self.dfdas, self.filemeta
    
#TODO: This method is not currently called in the chain, but it can be used after loading to check for gaps before proceeding with processing.
# It looks at the 't' column (time axis) in self.dfdas, calculates the time differences between consecutive samples, and identifies any gaps that exceed a certain threshold based on the expected sampling interval. If gaps are found, it returns a list of their indices and durations for further handling (e.g., interpolation, exclusion).
# The threshold for identifying gaps can be adjusted based on the specific requirements of the analysis and the characteristics of the data.
# Note: This method assumes that self.dfdas has a 't' column representing time, which is typically created during the decimation process. If the data is loaded without this column, the method will simply return an empty list and print a warning.
# 
    def check_for_gaps(self):
        """
        Checks for gaps in the time series data based on the 't' column.
        Returns a list of gap intervals if found.
        """
        if 't' not in self.dfdas.columns:
            logger.warning("No 't' column found in DataFrame for gap checking.")
            return []

        time_diffs = self.dfdas['t'].diff().dropna()
        expected_dt = self.acquisition_params.get("roi_step", 1) * self.acquisition_params.get("dx", 1) / self.acquisition_params.get("original_sample_rate", 1)
        
        # Define a threshold for identifying gaps (e.g., 1.5 times the expected dt)
        gap_threshold = expected_dt * 1.5
        gaps = time_diffs[time_diffs > gap_threshold]

        if not gaps.empty:
            logger.warning(f"Warning: Detected {len(gaps)} gaps in the data exceeding {gap_threshold} seconds.")
            return list(zip(gaps.index, gaps.values))
        else:
            logger.info("No significant gaps detected in the data.")
            return []

    def save_dfdas_file(self, params=None):
        """
        Saves self.dfdas to an HDF5 file using self.filemeta.
        Automatically constructs the path if 'filename' is not in params.
        """
        if self.dfdas is None:
            logger.warning("No data in memory (self.dfdas) to save.")
            return

        # 1. Determine the filename
        # Check if 'filename' was passed in the process_chain dictionary
        p = params if isinstance(params, dict) else {}
        filename = p.get("filename")

        if not filename:
            # Fallback: Construct filename from class attributes
            pp = self.path_params
            event_safe = self.event.replace(" ", "_")
            # Uses the suffix we set in the time_lapse loop
            suffix = getattr(self, 'filename_suffix', "")
            
            filename = os.path.join(
                pp.get("events_path"), 
                f"{event_safe}{suffix}.hdf5"
            )

        # 2. Execute save using class attributes
        try:
            filename_out = save_to_DAS_file(
                self.dfdas, 
                filename, 
                "processed", 
                **self.filemeta
            )
            logger.info(f"Data successfully saved to: {filename_out[0]}")
        except Exception as e:
            logger.error(f"Error saving DFDAS file: {e}")


    def extract_channel_subset(self, offset_range_key):
        """
        Extracts a subset of channels from self.dfdas based on provided indices.
        Updates self.dfdas in place.
        """

        logger.info(f"Extracting channel subset for offset range key: {offset_range_key}")

        if offset_range_key not in self.offset_ranges:
            logger.warning(f"Offset range key '{offset_range_key}' not found in offset_ranges.")
            logger.warning("No changes made to dfdas.")
            return

        #1. create the offsets array
        ranges = self.offset_ranges.get(offset_range_key, {})
        offsets = []
        for min_offset, max_offset, step_offset in zip(
            ranges.get("offset_min", []),
            ranges.get("offset_max", []),
            ranges.get("offset_step", [])
        ):
            offsets.extend(np.arange(min_offset, max_offset + 1, step_offset))

        #         
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Cannot extract channels.")
            return

        if self.dfdas_offsets is None:
            self.dfdas_offsets=self.dfdas.columns.to_numpy()

        original_offsets=set(self.dfdas_offsets)

        subset_dfdas = self.dfdas.columns.intersection(offsets)
        if subset_dfdas.empty:
            logger.warning("No matching channels found in self.dfdas for the provided offsets.")
            return

        missing_channels= set(offsets) - set(subset_dfdas)
        if missing_channels:
            # create a map of missing channels to their corresponding offset ranges for better clarity
            self.plot_channel_map(offsets, original_offsets, suffix=f"_{offset_range_key}")

            logger.warning(f"{len(missing_channels)} requested channels were not found in self.dfdas and were skipped: {sorted(list(missing_channels))}")
            logger.info(f"Successfully extracted: {len(subset_dfdas)} channels.")

        self.dfdas = self.dfdas[subset_dfdas]
        self.dfdas_offsets = self.dfdas.columns.to_numpy()

        return

    def calculate_channels(self, event, time_lapse=False):
        """
        Calculates the channels array based on ROI and file headers.
        Uses attributes stored during locate_event_data().
        """
        event_channel_ranges = self.event_info.get("channel_ranges")

        if not event_channel_ranges:
            logger.warning(f"WARNING: 'channel_ranges' not specified for event '{event}'. Skipping channel calculation.")
            self.channels = np.array([])
            return self.channels, [], [], [] #This will signal an error upstream

        # Get ranges from the global channel_ranges dict
        ranges = self.channel_ranges.get(event_channel_ranges, {})
        self.min_channel = ranges.get("channel_min", [])
        self.max_channel = ranges.get("channel_max", [])
        self.channel_step = ranges.get("channel_step", [])
        
        temp_channels = []
        
        # Use self.roi_step and self.last_chan stored from previous methods
        for min_ch, max_ch, step_ch in zip(self.min_channel, self.max_channel, self.channel_step):
            top = (max_ch + 1) * self.roi_step if (max_ch + 1) < self.last_chan else self.last_chan
            temp_channels.extend(np.arange(min_ch * self.roi_step, top, step_ch * self.roi_step))
        
        self.channels = np.array(temp_channels)
        
        # Adjustment for non-zero first channel
        if self.first_chan != 0 and self.first_chan < self.roi_step:
            adjustment = self.first_chan - self.roi_step
            logger.info(f'Adjusting channels: {self.channels[0]} -> {self.channels[0] + adjustment}')
            self.channels = self.channels + adjustment
            
        return self.channels, self.min_channel, self.max_channel, self.channel_step

    def dfdas_to_csv(self, params=None):
        """
        Saves the decimated self.dfdas directly to CSV.
        Uses 'csv_out_path' and appends the timelapse suffix.
        """
        if self.dfdas is None:
            logger.warning("No data to save.")
            return

        pp = self.path_params

        # 1. Setup path
        csv_dir = pp.get("csv_out_path")
        if not os.path.exists(csv_dir):
            os.makedirs(csv_dir)

        # 2. Build filename
        event_safe = self.event.replace(" ", "_")
        filename = f"{event_safe}{self.filename_suffix}.csv"
        full_path = os.path.join(csv_dir, filename)

        # 3. Export
        logger.info(f"»»» Saving CSV format to: {full_path}")
        # index=True includes the timestamps from the 't' axis created in decimation
        self.dfdas.to_csv(full_path, index=True, header=True)


    def dfdas_to_su(self, event=None, filename=None, suffix=None, byte_order=None, fldr=1,
                    coordinates=True, segy=False):
        """Write ``self.dfdas`` as a Seismic Unix (SU) file, or with ``segy=True`` as a
        SEG-Y rev 1 file, one trace per channel.

        Header words set for each trace:

        - cable distance: ``offset`` = channel x ``dx`` in metres (rounded to whole
          metres), and the SU plotting words ``f2`` = first distance and ``d2`` =
          channel spacing in metres (``d2`` is 0 when the channels are not evenly
          spaced);
        - ``tracl``/``tracr`` = 1..n, ``tracf`` and ``cdp`` = DAS channel number,
          ``fldr``/``ep`` = ``fldr``, ``trid`` = 1, ``ntr`` = number of traces;
        - time: ``ns``, ``dt`` (microseconds) and ``d1`` (seconds); the start time in
          ``year``/``day``/``hour``/``minute``/``sec`` (UTC, ``timbas`` = 4), with the
          milliseconds in ``delrt`` and ``f1`` (seconds), as sac2su does;
        - receiver position from the coordinates CSV (``path_params["coords_path"]``/
          ``["coords_DAS"]``; ``exec_params["degrade_coordinates"]`` applies): ``gx`` =
          longitude, ``gy`` = latitude in 0.01 arc seconds (``counit`` = 2,
          ``scalco`` = -100) and ``gelev`` in metres (``scalel`` = 1);
        - for an earthquake, the epicentre in ``sx``/``sy`` and the depth in ``sdepth``
          (metres).

        A SEG-Y file has the same trace header words except the SU-only ones (``d1``,
        ``f1``, ``d2``, ``f2``, ``ntr``), whose bytes mean other things in SEG-Y. It adds
        a textual header describing the record and the header words, and a binary header
        (sample interval, samples per trace, IEEE float samples, metres). SEG-Y is
        big-endian.

        Args:
            event: Event name for the file name (default: the loaded event).
            filename: Output path. Default ``<SGY_path>/<event><suffix>.su``.
            suffix: Appended to the default name (default: the time-lapse window suffix).
            byte_order: SU only: ``"<"`` little-endian (default, as SU on Linux) or
                ``">"`` big-endian. SEG-Y is always big-endian.
            fldr: Field record number written to ``fldr`` and ``ep``.
            coordinates: Look up the receiver coordinates. When the CSV is missing or a
                channel is not in it, the coordinates are left at 0 (with a warning).
            segy: Write SEG-Y instead of SU. Default file name ``<event><suffix>.sgy``.

        Returns the path written, or None when no data is loaded.

        Raises:
            ValueError: more than 65535 samples per trace (``ns`` is 16 bits): cut
                a shorter window, decimate, or use a time_lapse event; or a
                little-endian SEG-Y.
        """
        if segy and byte_order not in (None, ">"):
            raise ValueError("SEG-Y rev 1 is big-endian: leave byte_order out or use '>'")
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None

        event = event or self.event or "dfdas"
        suffix = self.filename_suffix if suffix is None else suffix
        meta = self.dfdas.meta
        dt = float(meta["dt"])
        channels = np.asarray(self.dfdas.columns).astype(int)
        distance = channels * float(meta["dx"])            # metres along the cable
        n = channels.size

        start = UTCDateTime(meta["time"]).datetime
        msec = start.microsecond // 1000
        dt_us = int(round(dt * 1e6))
        if dt_us > su.MAX_DT_US:
            logger.warning(f"Sample interval {dt} s does not fit the dt header word "
                           f"(max {su.MAX_DT_US} us): dt is set to 0"
                           + ("." if segy else ", d1 holds the interval."))
            dt_us = 0

        steps = np.diff(distance)
        d2 = float(steps[0]) if n > 1 and np.allclose(steps, steps[0]) else 0.0

        headers = dict(
            tracl=np.arange(1, n + 1), tracr=np.arange(1, n + 1), fldr=fldr, ep=fldr,
            tracf=channels, cdp=channels, cdpt=1, trid=1, duse=1,
            offset=np.rint(distance).astype(np.int64),
            scalel=1, scalco=-100, counit=2,
            dt=dt_us, d1=dt, delrt=msec, f1=msec / 1000.0,
            d2=d2, f2=float(distance[0]) if n else 0.0, ntr=n,
            year=start.year, day=start.timetuple().tm_yday, hour=start.hour,
            minute=start.minute, sec=start.second, timbas=4,
        )

        if coordinates:
            headers.update(self._su_receiver_coordinates(channels))

        earthquake = get_earthquake(self.event_info) or get_earthquake(self.sources.get(event))
        if earthquake:
            headers.update(sx=int(round(float(earthquake["longitude"]) * 360000)),
                           sy=int(round(float(earthquake["latitude"]) * 360000)),
                           sdepth=int(round(float(earthquake["depth"]) * 1000)))

        if filename is None:
            folder = self.path_params.get("SGY_path") or "."
            extension = ".sgy" if segy else ".su"
            filename = os.path.join(folder, f'{str(event).replace(" ", "_")}{suffix}{extension}')
        if segy:
            text = self._segy_text(event, start, channels, distance, d2, dt, earthquake)
            path = su.write_segy(filename, self.dfdas.to_numpy(), headers, text=text, dt_us=dt_us)
        else:
            path = su.write_su(filename, self.dfdas.to_numpy(), headers,
                               byte_order=byte_order or "<")
        logger.info(f"{'SEG-Y' if segy else 'SU'} file written to {path}: {n} traces of {self.dfdas.shape[0]} samples, "
                    f"cable distance {distance[0]:.0f}-{distance[-1]:.0f} m"
                    + (f" every {d2:g} m" if d2 else ""))
        return path

    def _segy_text(self, event, start, channels, distance, d2, dt, earthquake):
        """Lines of the SEG-Y textual header describing the record and header words."""
        from . import __version__
        n = channels.size
        lines = [
            f"DAS RECORD WRITTEN BY DAS-PROCESSOR {__version__}",
            f"EVENT: {event}",
            f"START TIME (UTC): {start.isoformat()}",
            f"TRACES: {n}, ONE PER DAS CHANNEL"
            + (f" ({channels[0]}-{channels[-1]})" if n else ""),
            f"CHANNEL SPACING DX: {float(self.dfdas.meta['dx']):g} M",
        ]
        if n:
            lines.append(f"CABLE DISTANCE: {distance[0]:.1f}-{distance[-1]:.1f} M"
                         + (f" EVERY {d2:g} M" if d2 else ""))
        lines += [
            f"SAMPLES PER TRACE: {self.dfdas.shape[0]}, SAMPLE INTERVAL: {dt:g} S",
            "SAMPLES: 32-BIT IEEE FLOAT (FORMAT 5), VALUES AS IN DFDAS",
            "",
            "TRACE HEADER WORDS:",
            "TRACF, CDP = DAS CHANNEL NUMBER (BYTES 13, 21)",
            "OFFSET = CABLE DISTANCE IN M, ROUNDED (BYTE 37)",
            "GX, GY = RECEIVER LON, LAT IN 0.01 ARC SEC (SCALCO -100, COUNIT 2)",
            "GELEV = RECEIVER ELEVATION IN M (SCALEL 1)",
            "YEAR, DAY, HOUR, MINUTE, SEC = START TIME, UTC (TIMBAS 4)",
            "DELRT = MILLISECONDS OF THE START TIME",
        ]
        if earthquake:
            lines += [
                "SX, SY = EPICENTRE LON, LAT IN 0.01 ARC SEC; SDEPTH = DEPTH IN M",
                f"EARTHQUAKE: LAT {float(earthquake['latitude']):.4f} "
                f"LON {float(earthquake['longitude']):.4f} "
                f"DEPTH {float(earthquake['depth']):g} KM"
                + (f" M{float(earthquake['magnitude']):g}"
                   if earthquake.get("magnitude") is not None else ""),
            ]
        return [line.upper() for line in lines]

    def _su_receiver_coordinates(self, channels):
        """gx, gy (0.01 arc seconds) and gelev (m) for each channel; zeros where unknown."""
        params = {"path_params": self.path_params, "exec_params": self.exec_params}
        ep = self.exec_params
        gx, gy, gelev = (np.zeros(channels.size, dtype=np.int64) for _ in range(3))
        missing = []
        for i, channel in enumerate(channels):
            try:
                lat, lon, ele = get_coordinates(int(channel), params, strict=True)
            except (OSError, KeyError, TypeError):
                missing.append(int(channel))
                continue
            if ep.get("degrade_coordinates"):
                lat, lon = degrade_coordinates(lat, lon, precision=ep.get("precision"),
                                               error_metres=ep.get("error_metres"))
            gx[i] = int(round(float(lon) * 360000))
            gy[i] = int(round(float(lat) * 360000))
            gelev[i] = int(round(float(ele)))
        if missing:
            logger.warning(f"No coordinates for {len(missing)} of {channels.size} channels "
                           f"(e.g. {missing[0]}): their gx, gy and gelev are 0.")
        return dict(gx=gx, gy=gy, gelev=gelev)

    def _int32_settings(self, dType: str | None, int_resolution: str) -> tuple[bool, float | None]:
        """Decide between int32 counts and float output; returns ``(use_int, scale)``.

        For int32, checks that the data fits and records the resolution for the
        StationXML. For float it removes any resolution left by an earlier int32
        export. ``scale`` is None for float output.
        """
        use_int = dType == "int"
        scale = None
        if use_int:
            if int_resolution not in INT32_SCALES:
                raise ValueError(f"int_resolution must be one of {list(INT32_SCALES)}")
            scale = INT32_SCALES[int_resolution]
            logger.info(f"Scaling data by {scale:.0e} ({int_resolution}) for int32 MiniSEED.")
            # Stop here, before any trace is built, if the data won't fit.
            check_int32_scaling(self.dfdas.to_numpy(), scale)
            self.stationxml_params["int32_resolution"] = int_resolution
        else:
            # Float output: no counts mapping, so the key must not exist.
            # pop() with a default also clears a label left by an earlier int32 export.
            self.stationxml_params.pop("int32_resolution", None)
        return use_int, scale

    def _channel_trace(self, channel: int, data: np.ndarray, params: dict[str, Any], th: dict[str, Any],
                       use_int: bool, scale: float | None) -> Trace:
        """One Trace for DAS channel ``channel`` with its station code, header fields,
        distance along the cable and coordinates."""
        ep, ap = self.exec_params, self.acquisition_params
        tr = Trace()
        tr.data = np.rint(data * scale).astype(np.int32) if use_int else data
        tr.stats.starttime = UTCDateTime(self.dfdas.meta["time"])
        tr.stats.sampling_rate = 1/self.dfdas.meta["dt"]

        station_code = str(int(channel*ap.get("dx"))).zfill(5)
        if ep.get("encode_station_name"):
            tr.stats['decoded_station'] = station_code
            tr.stats.station = encode_station_name(th.get("station_prefix"),station_code,params)
        else:
            tr.stats.station = station_code
        tr.stats.network = th['network']
        tr.stats.location = th['location']
        tr.stats.mseed = th['mseed']
        tr.stats.channel = th['channel']
        tr.stats.distance = int(channel*self.dfdas.meta["dx"])
        lat, long, ele = get_coordinates(channel, params, roi_channel=False)

        if ep.get("degrade_coordinates"):
            lat,long=degrade_coordinates(lat,long,precision=ep.get("precision"),error_metres=ep.get("error_metres"))

        tr.stats.coordinates = {'latitude': lat, 'longitude': long, 'elevation': ele}
        tr.stats.paz= AttribDict({'sensitivity': ap["sensitivity"]})
        return tr

    def _write_channel_file(self, tr: Trace, dType: str | None) -> None:
        """Write one trace to ``MSEED_path/<year.julday>[_int]/<net.sta.loc.cha.qual.time>.mseed``."""
        ep, pp = self.exec_params, self.path_params
        net = tr.stats.network  # Network code
        sta=tr.stats.station
        loc = tr.stats.location or ""  # Location code (or empty string if not provided)
        chan = tr.stats.channel  # Channel code
        qual= tr.stats.mseed # Data quality flag
        if ep.get("julian_date"):
            formatted_time=f'{tr.stats.starttime.year:04d}.{tr.stats.starttime.julday:03d}'
        else:
            formatted_time = tr.stats.starttime.strftime('%Y%m%dT%H%M%S')

        mseed_filename=f'{net}.{sta}.{loc}.{chan}.{qual}.{formatted_time}.mseed'
        if dType=="int":
            mseed_path=os.path.join(pp.get("MSEED_path"),'int32',f'{tr.stats.starttime.year:04d}.{tr.stats.starttime.julday:03d}_int')
        else:
            mseed_path=os.path.join(pp.get("MSEED_path"),f'{tr.stats.starttime.year:04d}.{tr.stats.starttime.julday:03d}')

        if not os.path.exists(mseed_path):
            os.makedirs(mseed_path)

        full_path=os.path.join(mseed_path,mseed_filename)
        tr.write(full_path, format='MSEED',reclen=512)#,encoding='STEIM1')
        logger.info(f'wrote file {full_path} julian_date={self.exec_params.get("julian_date")}')

    def _mseed_folder(self) -> str:
        """``path_params["MSEED_path"]``, created when it does not exist.

        Raises:
            ValueError: MSEED_path is not set.
            OSError: the folder cannot be created (e.g. no permission, or a file of that name).
        """
        folder = self.path_params.get("MSEED_path")
        if not folder:
            raise ValueError("path_params['MSEED_path'] is not set: nowhere to write the MiniSEED files.")
        if not os.path.isdir(folder):
            try:
                os.makedirs(folder, exist_ok=True)
            except OSError as e:
                raise OSError(f"Cannot create the MiniSEED folder {folder}: {e}") from e
            logger.info(f"Created the MiniSEED folder {folder}")
        return folder

    def _write_mseed(self, write: bool | str, filename: str | None, event: str, dType: str | None) -> None:
        """Write ``self.mseed_stream`` as one file (``write`` True or 'stream'), as one
        file per channel ('channels'), or not at all (falsy)."""
        if write in ['stream', True]:
            mseed_filename = filename if filename else f'{event}_{self.mseed_stream[0].stats.sampling_rate}Hz.mseed'
            full_path = os.path.join(self.path_params.get("MSEED_path"), mseed_filename)
            self.mseed_stream.write(full_path, format='MSEED')
            logger.info(f'Full stream written to {full_path}')

        elif write == 'channels':
            for tr in self.mseed_stream:
                self._write_channel_file(tr, dType)

        elif not write:
            logger.info("Stream created in memory. No files written.")

    def dfdas_to_mseed(
        self, event: str, write: bool | str = False, format: str | None = None,
        dType: str | None = None, decimate: bool = False, filename: str | None = None,
        stationXML: bool = False, int_resolution: str = 'picostrain',
    ) -> Stream | None:
        """
        Converts the stored self.dfdas (Pandas) into an ObsPy Stream object.
        Uses class attributes for metadata and configuration.

        One Trace per channel is stored as ``self.mseed_stream`` (replacing any
        earlier stream and resetting its decimation history) and returned.

        Args:
            event: Event name, used in the default file name.
            write: True or 'stream' writes one file, 'channels' one file per channel,
                   False keeps the stream in memory only. ``path_params["MSEED_path"]``
                   is created when it does not exist.
            format: Unused; kept for compatibility.
            dType: "int" scales the data to int32 counts using ``int_resolution``;
                   anything else keeps float data.
            decimate: Decimate the stream after conversion (``decimate_st``).
            filename: File name for ``write`` True/'stream' (default
                      ``<event>_<rate>Hz.mseed``).
            stationXML: Also write the StationXML file.
            int_resolution: Label in INT32_SCALES, for ``dType="int"``.

        Returns:
            The Stream, or None if no data is loaded.

        Raises:
            ValueError: unknown ``int_resolution``, data that overflows int32, or no
                ``MSEED_path`` to write to.
            OSError: ``MSEED_path`` does not exist and cannot be created.
        """
        # Short aliases for cleaner code
        th = self.trace_header[self.network]

        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None

        if write in ('stream', True, 'channels'):
            self._mseed_folder()             # before the conversion: stop here if it cannot exist

        # reset decimation history for mseed output
        self._reset_decimation_history(domain='stream')

        use_int, scale = self._int32_settings(dType, int_resolution)

        if use_int:
            logger.info(f'Scaling data by a factor of {scale:.0e} to match int32 range for MSEED output.\nNew data type is {dType}.')
        logger.debug(f'params: event:{event} write:{write} format:{format} dType:{dType} decimate:{decimate} filename:{filename}')
        logger.info("Converting to ObsPy Stream")

        self.mseed_stream=Stream()
        params = self.get_current_params()   # built once, not once per channel
        values = self.dfdas.to_numpy()       # one conversion, instead of one pandas column lookup per channel
        for i, channel in enumerate(self.dfdas.columns[:]):
            data = values[:, i].astype(float)  # Convert to dType. default is float.
            self.mseed_stream.append(self._channel_trace(channel, data, params, th, use_int, scale))

        if decimate:
            self.mseed_stream=self.decimate_st()

        if stationXML:
            logger.debug("Creating StationXML file for the current stream.")
            station_xml_creation(self.mseed_stream,self.get_current_params())

        self._write_mseed(write, filename, event, dType)

        return self.mseed_stream
    

    
    def cross_correlate(self, reference=None, max_lag_seconds=10):
        """
        Cross-correlates all traces in self.dfdas with a reference channel and stores the
        results in self.cross_correlation_results (``{channel: {"correlation", "lags"}}``).

        Args:
            reference: Position of the reference channel along the cable, as a fibre
                channel number: the number in the dfdas column labels (distance
                ``reference * dx`` metres). These numbers stay with the data through
                ``extract_channel_subset``, decimation and the filters. Not loaded: the
                nearest loaded channel, with a warning. Outside the loaded channels, or
                None: the middle channel.
            max_lag_seconds: Lags kept on each side of zero.
        """
        if self.dfdas is None:
            logger.warning("No data is loaded. Run load_dfdas_file() first.")
            return None
        else:
            logger.info("Performing cross-correlation on self.dfdas.")

        columns = np.asarray(self.dfdas.columns, dtype=float)
        reference_idx = (len(columns) - 1) // 2
        if reference is not None:
            if columns.min() <= reference <= columns.max():
                reference_idx = int(np.argmin(np.abs(columns - reference)))
                if columns[reference_idx] != reference:
                    logger.warning(f"Reference channel {reference:g} is not loaded: using the "
                                   f"nearest channel, {self.dfdas.columns[reference_idx]}.")
            else:
                logger.warning(f"Reference channel {reference:g} is outside the loaded channels "
                               f"({self.dfdas.columns[0]}-{self.dfdas.columns[-1]}). "
                               "Defaulting to the middle channel.")

        reference_channel = self.dfdas.columns[reference_idx]
        channel_distance = int(reference_channel * self.dfdas.meta['dx'])
        logger.info(f"Using channel {reference_channel} as the reference channel for cross-correlation.")
        logger.info(f"Distance for reference channel: {channel_distance} metres.")

        self.cross_correlation_results = {}

        reference_signal = self.dfdas[reference_channel].to_numpy()
        sampling_rate = 1.0 / self.dfdas.meta['dt']
        lags = sps.correlation_lags(len(reference_signal), len(reference_signal), mode='full') / sampling_rate
        valid_indices = np.where(np.abs(lags) <= max_lag_seconds)
        trimmed_lags = lags[valid_indices]

        for channel in self.dfdas.columns:
            signal = self.dfdas[channel].to_numpy()
            corr = sps.correlate(signal, reference_signal, mode='full')
            # Limit to max_lag_seconds
            self.cross_correlation_results[channel] = {
                'correlation': corr[valid_indices],
                'lags': trimmed_lags
            }
        logger.info(f"Cross-correlation completed with reference channel {reference_channel}.")
        return self.cross_correlation_results


    
    def decimate_st(self):
        """
        Decimates self.mseed_stream using the factors in freq_params.

        Each trace is filtered with the zero-phase Chebyshev II low-pass (filtfilt)
        and then decimated without a further filter. The effective zero-phase FIR
        of that filter is recorded on the stream (stream.decimation_steps), so the
        history lives exactly as long as the stream does.
        """
        fp = self.freq_params

        st = self.mseed_stream
        if st is None or len(st) == 0:
            logger.warning("No ObsPy Stream found in memory. Run dfdas_to_mseed() first.")
            return None

        for decimation in fp.get("decimation_factor"):
            fs = st[0].stats.sampling_rate
            logger.info(f'Decimation factor: {decimation}')
            new_nyquist = fs / 2.0 / decimation

            # Same coefficients zerophase_chebyshev_lowpass_filter will use, so
            # the recorded FIR is derived from exactly what is applied.
            b, a = get_cheby2_coeffs(fs * 0.5, new_nyquist)
            fir = zerophase_effective_fir(b, a)

            for tr in st:
                zerophase_chebyshev_lowpass_filter(tr, new_nyquist)
            st.decimate(factor=decimation, no_filter=True)

            # New list each time: never mutate a list another object may hold
            st.decimation_steps = list(getattr(st, "decimation_steps", [])) + [
                self._make_step(
                    decimation, fs, fir=fir,
                    label="Zero-phase Chebyshev II (filtfilt) low-pass")]

            logger.debug("%s", st[0].stats.sampling_rate)
        return st

    def reduce_velocity_st(self, vred=5.0, offset=0):
        """Return a copy of the MiniSEED stream with a linear moveout applied.

        Adds ``offset`` meters to each trace's distance, then shifts its
        start time earlier by that distance divided by ``vred`` (in km/s).
        The result is also stored in ``self.mseed_reduced_velocity``.

        Args:
            vred: Reduction velocity in kilometers per second.
            offset: Distance offset in meters applied to every trace.

        Returns:
            The reduced-velocity copy of ``self.mseed_stream``.
        """
        logger.info(f'Reducing velocity to {vred} km/s with an offset of {offset} meters.')

        st=self.mseed_stream.copy()
        
        if offset != 0:
            logger.info(f'An offset of {offset} meters with be added to every distance.')

        for tr in st:
            # apply a distance shift to match a specific feature
            tr.stats.distance += offset

            # Calculate the time shift based on distance
            # distance is usually in meters in ObsPy, so convert vred to m/s
            shift = tr.stats.distance / (vred * 1000)

            # Update the starttime to shift the trace relative to origin
            tr.stats.starttime -= shift

        self.mseed_reduced_velocity = st  # Store the reduced velocity stream in the class for later use
        return st

    def calculate_nsd(self, channel_range=None, event=None, suffix=None, segment_s=10.0,
                      overlap=0.5, window="hann", percentiles=(10, 90), output_dir=None,
                      write=True):
        """Noise spectral density as a function of frequency, one file per channel set.

        ``channel_range`` names an entry of ``channel_ranges`` in defaults.py; each of
        its (``channel_min``, ``channel_max``, ``channel_step``) triplets is a separate
        set. A set holds the loaded channels between its min and max (the same channel
        numbering as ``calculate_channels``), thinned to its step when the data are
        denser.

        For each set the NSD (square root of the Welch PSD, in data units/sqrt(Hz)) of
        every channel is computed, and the median, the mean (square root of the mean
        PSD) and the ``percentiles`` across the channels are written to
        ``<nsd_path>/<event><suffix>_NSD_<channel_range>_<min>-<max>.csv``
        (``path_params["nsd_path"]``, default ``./NSD/``). The tables, with their
        metadata in ``DataFrame.attrs``, are kept in ``self.nsd_tables``. Plot either
        with ``plot_nsd``: ``self.plot_nsd(self.calculate_nsd(...))``, or
        ``self.plot_nsd()`` for the last calculation.

        Args:
            channel_range: Name in ``channel_ranges`` (default: the event's
                ``channel_ranges``).
            event: Event name for the file names (default: the loaded event).
            suffix: Appended to the event in the file names (default: the time-lapse
                window suffix).
            segment_s: Welch segment length in seconds (frequency resolution
                1/segment_s); cut to the data length when longer.
            overlap: Segment overlap, fraction in [0, 1).
            window: Segment window (a ``scipy.signal.get_window`` name).
            percentiles: Lower and upper percentiles across the channels of a set.
            output_dir: Folder for the files instead of ``nsd_path``.
            write: Write the files. With False nothing is written and the tables are
                returned instead.

        Returns the list of files written (also kept in ``self.nsd_files``), or with
        ``write=False`` the list of tables; empty when no data is loaded or no set has
        channels.

        Raises:
            ValueError: unknown ``channel_range``, or columns that are not channel numbers.
        """
        self.nsd_files, self.nsd_tables = [], []
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return []
        channel_range = channel_range or self.event_info.get("channel_ranges")
        if channel_range not in self.channel_ranges:
            raise ValueError(f"channel_range {channel_range!r} is not in channel_ranges "
                             f"(defaults.py): {sorted(self.channel_ranges)}")
        event = event or self.event or "dfdas"
        suffix = self.filename_suffix if suffix is None else suffix
        folder = output_dir or self.path_params.get("nsd_path") or "./NSD/"

        meta = self.dfdas.meta
        fs = 1.0 / float(meta["dt"])
        unit = "normalized" if meta.get("normalization") else str(meta.get("unit") or "").strip()
        nsd_unit = f"{unit}/sqrt(Hz)" if unit else "1/sqrt(Hz)"
        start = self.dfdas.index[0] if len(self.dfdas.index) else ""
        duration = self.dfdas.shape[0] / fs
        if segment_s * fs > self.dfdas.shape[0]:
            logger.warning(f"segment_s = {segment_s} s is longer than the data ({duration:g} s): "
                           "one segment of the whole window is used.")
        nperseg = max(2, min(int(round(segment_s * fs)), self.dfdas.shape[0]))
        from . import __version__

        for mn, mx, step, channels in self._channel_range_sets(channel_range):
            label = f"{channel_range} {mn}-{mx}"
            if channels.size == 0:
                logger.warning(f"NSD {label}: no loaded channels in this range, skipped.")
                continue
            data = self.dfdas[channels].to_numpy(dtype=np.float64)
            finite = np.isfinite(data).all(axis=0)
            if not finite.all():
                logger.warning(f"NSD {label}: {np.sum(~finite)} channels with NaN or inf "
                               f"samples left out (e.g. {channels[~finite][0]}).")
                data, channels = data[:, finite], channels[finite]
                if channels.size == 0:
                    continue
            table = nsd.compute_nsd(data, fs, segment_s=segment_s, overlap=overlap,
                                    window=window, percentiles=percentiles)
            info = {
                "label": label, "event": event, "channel_range": channel_range,
                "channel_min": mn, "channel_max": mx, "channel_step": step,
                "channels": f"{channels.size} ({channels[0]}-{channels[-1]})",
                "start": start, "duration_s": f"{duration:g}", "fs_hz": f"{fs:g}",
                "segment_s": f"{nperseg / fs:g}", "frequency_resolution_hz": f"{fs / nperseg:g}",
                "overlap": overlap, "window": window,
                "percentiles": " ".join(f"{p:g}" for p in percentiles),
                "unit": unit, "nsd_unit": nsd_unit, "das_processor": __version__,
            }
            name = f"{str(event).replace(' ', '_')}{suffix}_NSD_{str(channel_range).replace(' ', '_')}_{mn}-{mx}.csv"
            table.attrs.update(info)
            self.nsd_tables.append(table)
            where = ""
            if write:
                path = nsd.write_nsd(os.path.join(folder, name), table)
                self.nsd_files.append(path)
                where = f", written to {path}"
            logger.info(f"NSD {label}: {channels.size} channels, {len(table)} frequencies "
                        f"up to {table.index[-1]:g} Hz{where}")
        return list(self.nsd_files) if write else list(self.nsd_tables)

    def calculate_coherence_matrix(self, channel_range=None, channel_step=1, freqmin=None,
                                   freqmax=None, segment_s=10.0, overlap=0.5, window="hann",
                                   event=None, suffix=None, output_dir=None, write=True):
        """Magnitude-squared coherence between every pair of loaded channels, averaged
        over a frequency band (see ``das_processor.coherence``).

        Args:
            channel_range: Name in ``channel_ranges`` (defaults.py): use the channels of
                all its triplets, in order (default: all loaded channels).
            channel_step: Keep every n-th of those channels (the matrix grows as the
                square of the number of channels).
            freqmin, freqmax: Band in Hz (default: above 0 to the Nyquist frequency).
            segment_s: Welch segment length in seconds; the data must hold at least two.
            overlap: Segment overlap, fraction in [0, 1).
            window: Segment window (a ``scipy.signal.get_window`` name).
            event, suffix: For the file name (default: the loaded event and the
                time-lapse window suffix).
            output_dir: Folder instead of ``path_params["coherence_path"]``
                (default ``./COHERENCE/``).
            write: Write ``<event><suffix>_coherence_<freqmin>-<freqmax>Hz.csv``.

        Returns the matrix as a DataFrame (rows and columns labelled by channel, metadata
        in ``.attrs``), also kept in ``self.coherence_matrix`` (and the file in
        ``self.coherence_file``); None when no data is loaded or no channel is left.
        Plot it with ``plot_coherence_matrix``.

        Raises:
            ValueError: unknown ``channel_range``, fewer than two segments, or no
                frequency in the band.
        """
        self.coherence_matrix = self.coherence_file = None
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None
        channels, data, label = self._selected_data(channel_range, channel_step, "Coherence matrix")
        if channels.size == 0:
            return None
        if channels.size > 2000:
            logger.warning(f"Coherence matrix of {channels.size} channels: "
                           f"{channels.size ** 2 * 8 / 1e9:.1f} GB per frequency; "
                           "consider channel_step.")

        fs = 1.0 / float(self.dfdas.meta["dt"])
        matrix, freqs, n_segments = coherence.compute_coherence_matrix(
            data, fs, freqmin=freqmin, freqmax=freqmax, segment_s=segment_s,
            overlap=overlap, window=window)
        event = event or self.event or "dfdas"
        suffix = self.filename_suffix if suffix is None else suffix
        from . import __version__
        table = pd.DataFrame(matrix, index=pd.Index(channels, name="channel"), columns=channels)
        table.attrs.update({
            "event": event, "channel_range": label,
            "channels": f"{channels.size} ({channels[0]}-{channels[-1]})",
            "channel_step": channel_step, "dx": self.dfdas.meta.get("dx", ""),
            "start": self.dfdas.index[0], "duration_s": f"{self.dfdas.shape[0] / fs:g}",
            "fs_hz": f"{fs:g}", "freqmin_hz": f"{freqs[0]:g}", "freqmax_hz": f"{freqs[-1]:g}",
            "frequencies": len(freqs), "segment_s": f"{segment_s:g}", "segments": n_segments,
            "overlap": overlap, "window": window, "das_processor": __version__,
        })
        self.coherence_matrix = table
        where = ""
        if write:
            folder = output_dir or self.path_params.get("coherence_path") or "./COHERENCE/"
            name = (f"{str(event).replace(' ', '_')}{suffix}_coherence_"
                    f"{freqs[0]:g}-{freqs[-1]:g}Hz.csv")
            self.coherence_file = coherence.write_coherence(os.path.join(folder, name), table)
            where = f", written to {self.coherence_file}"
        logger.info(f"Coherence matrix of {channels.size} channels ({label}), "
                    f"{freqs[0]:g}-{freqs[-1]:g} Hz, {n_segments} segments{where}")
        return table

    def calculate_coherence_spectrum(self, channel_a, channel_b, segment_s=10.0, overlap=0.5,
                                     window="hann", confidence=0.95, event=None, suffix=None,
                                     output_dir=None, write=True):
        """Coherence between two channels as a function of frequency (see
        ``das_processor.coherence.compute_coherence_spectrum``).

        Args:
            channel_a, channel_b: The two DAS channels (the nearest loaded channel is
                used, with a warning, when one is not loaded).
            segment_s: Welch segment length in seconds (frequency resolution
                1/segment_s); the data must hold at least two segments.
            overlap: Segment overlap, fraction in [0, 1).
            window: Segment window (a ``scipy.signal.get_window`` name).
            confidence: For the significance level of the coherence.
            event, suffix: For the file name (default: the loaded event and the
                time-lapse window suffix).
            output_dir: Folder instead of ``path_params["coherence_path"]``
                (default ``./COHERENCE/``).
            write: Write ``<event><suffix>_coherence_ch<a>-ch<b>.csv``.

        Returns a DataFrame indexed by ``frequency_hz`` with ``coherence`` and
        ``phase_rad``; ``attrs`` holds the channels, their separation, ``segments``,
        ``significance`` and a ``label``. Also kept in ``self.coherence_spectrum``; None
        when no data is loaded. Plot one or several with ``plot_coherence_spectrum``.

        Raises:
            ValueError: a channel with NaN samples, the same channel twice, or fewer
                than two segments.
        """
        self.coherence_spectrum = None
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None
        a, b = (self._loaded_channel(ch) for ch in (channel_a, channel_b))
        if a == b:
            raise ValueError(f"channel_a and channel_b are the same loaded channel ({a})")
        x = self.dfdas[a].to_numpy(dtype=np.float64)
        y = self.dfdas[b].to_numpy(dtype=np.float64)
        for ch, v in ((a, x), (b, y)):
            if not np.isfinite(v).all():
                raise ValueError(f"channel {ch} has NaN or inf samples")
        fs = 1.0 / float(self.dfdas.meta["dt"])
        table = coherence.compute_coherence_spectrum(x, y, fs, segment_s=segment_s,
                                                     overlap=overlap, window=window,
                                                     confidence=confidence)
        try:
            separation = f"{abs(float(b) - float(a)) * float(self.dfdas.meta['dx']):g}"
        except (KeyError, TypeError, ValueError):
            separation = ""
        event = event or self.event or "dfdas"
        suffix = self.filename_suffix if suffix is None else suffix
        from . import __version__
        table.attrs.update({
            "label": f"{a} - {b}" + (f" ({separation} m)" if separation else ""),
            "event": event, "channel_a": a, "channel_b": b, "separation_m": separation,
            "start": self.dfdas.index[0], "duration_s": f"{len(self.dfdas) / fs:g}",
            "fs_hz": f"{fs:g}", "segment_s": f"{segment_s:g}", "overlap": overlap,
            "window": window, "das_processor": __version__,
        })
        self.coherence_spectrum = table
        where = ""
        if write:
            folder = output_dir or self.path_params.get("coherence_path") or "./COHERENCE/"
            name = f"{str(event).replace(' ', '_')}{suffix}_coherence_ch{a}-ch{b}.csv"
            path = correlation.write_table(os.path.join(folder, name), table,
                                           kind="coherence spectrum")
            table.attrs["file"] = path
            where = f", written to {path}"
        above = table["coherence"] > float(table.attrs["significance"])
        logger.info(f"Coherence spectrum {a}-{b}: {table.attrs['segments']} segments, "
                    f"{above.mean() * 100:.0f}% of frequencies above the "
                    f"{confidence * 100:g}% significance level{where}")
        return table

    def _loaded_channel(self, channel):
        """``channel`` if loaded, else the nearest loaded channel (with a warning)."""
        columns = np.asarray(self.dfdas.columns)
        if channel in set(columns.tolist()):
            return channel
        nearest = columns[np.argmin(np.abs(columns.astype(float) - float(channel)))]
        logger.warning(f"Channel {channel} is not loaded: using the nearest, {nearest}.")
        return nearest

    def correlate_external(self, signal, channel, n_neighbours=0, max_lag_s=1.0, freqmin=None,
                           freqmax=None, absolute=True, fs=None, starttime=None, trace_id=None,
                           event=None, suffix=None, output_dir=None, write=True):
        """Correlate DAS channels with an external signal (hydrophone, seismometer, ...)
        and find the channel that correlates best (see ``das_processor.correlation``).

        The channel ``channel`` and ``n_neighbours`` loaded channels on each side of it
        are each correlated with the external signal, over the time both cover, at the
        lower of the two sampling rates, after detrending and the optional band-pass.

        Args:
            signal: An ObsPy Trace or Stream, a file ObsPy can read (MiniSEED, SAC, ...),
                a pandas Series with a DatetimeIndex, or an array with ``fs`` and
                ``starttime``.
            channel: DAS channel at the centre of the search (the nearest loaded
                channel when it is not loaded).
            n_neighbours: Channels on each side of ``channel`` to try as well (0: only
                ``channel``).
            max_lag_s: Largest time shift searched, in seconds.
            freqmin, freqmax: Band-pass in Hz applied to both records (one of them
                gives a high- or low-pass).
            absolute: Rank channels by the absolute correlation (a polarity flip, as
                between strain rate and pressure, still counts); False ranks by the
                signed value.
            fs, starttime: Sampling rate (Hz) and start time of an array ``signal``.
            trace_id: Trace to use from a Stream or file (e.g. ``"XX.HYD..HDH"``;
                default: the first).
            event, suffix: For the file name (default: the loaded event and the
                time-lapse window suffix).
            output_dir: Folder instead of ``path_params["correlation_path"]``
                (default ``./CORRELATION/``).
            write: Write the per-channel table to
                ``<event><suffix>_xcorr_<trace>_ch<channel>.csv``.

        Returns an ``ExternalCorrelation``: ``best_channel``, ``correlation``,
        ``lag_s`` (positive: the DAS records the signal later) and ``table`` (one row
        per channel: ``distance_m``, ``correlation``, ``lag_s``, ``zero_lag``), plus
        the conditioned records of the best channel for plotting. Also kept in
        ``self.external_correlation``; None when no data is loaded.

        Raises:
            ValueError: no time overlap, no usable channel, or a bad ``signal``.
        """
        self.external_correlation = None
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None
        signal, name = self._external_signal(signal, trace_id)
        t_ext, ext, fs_ext = correlation.external_series(signal, fs=fs, starttime=starttime)

        columns = np.asarray(self.dfdas.columns)
        channel = self._loaded_channel(channel)
        i = int(np.flatnonzero(columns == channel)[0])
        n = max(0, int(n_neighbours))
        channels = columns[max(0, i - n):i + n + 1]

        data = self.dfdas[channels].to_numpy(dtype=np.float64)
        finite = np.isfinite(data).all(axis=0)
        if not finite.any():
            raise ValueError("all the selected channels have NaN or inf samples")
        if not finite.all():
            logger.warning(f"{np.sum(~finite)} channels with NaN or inf samples left out "
                           f"(e.g. {channels[~finite][0]}).")
        dt = float(self.dfdas.meta["dt"])
        if isinstance(self.dfdas.index, pd.DatetimeIndex):
            t_das = correlation.index_seconds(self.dfdas.index)
        else:
            t_das = correlation.to_seconds(self.dfdas.meta["time"]) + np.arange(len(self.dfdas)) * dt
        times, das, ext_c, fs_c = correlation.align(t_das, data[:, finite], 1.0 / dt,
                                                   t_ext, ext, fs_ext)
        das = correlation.condition(das, fs_c, freqmin, freqmax)
        ext_c = correlation.condition(ext_c, fs_c, freqmin, freqmax)
        lags, cc = correlation.xcorr(das, ext_c, fs_c, max_lag_s)

        peak = np.nanargmax(np.abs(cc) if absolute else cc, axis=0) if cc.size else []
        good = channels[finite]
        zero = int(np.flatnonzero(lags == 0)[0])
        try:
            dx = float(self.dfdas.meta.get("dx"))
        except (TypeError, ValueError):
            dx = np.nan
        table = pd.DataFrame(index=pd.Index(channels, name="channel"),
                             columns=["distance_m", "correlation", "lag_s", "zero_lag"], dtype=float)
        table["distance_m"] = channels.astype(float) * dx if np.issubdtype(channels.dtype, np.number) else np.nan
        cols = np.arange(good.size)
        table.loc[good, "correlation"] = cc[peak, cols]
        table.loc[good, "lag_s"] = lags[peak]
        table.loc[good, "zero_lag"] = cc[zero, cols]
        score = table["correlation"].abs() if absolute else table["correlation"]
        if score.isna().all():
            raise ValueError("no channel has a defined correlation (records without energy?)")
        best = score.idxmax()
        k = int(np.flatnonzero(good == best)[0])

        band = ""
        if freqmin or freqmax:
            band = f"{freqmin or 0:g}-{freqmax:g} Hz" if freqmax else f"above {freqmin:g} Hz"
        event = event or self.event or "dfdas"
        suffix = self.filename_suffix if suffix is None else suffix
        from . import __version__
        meta = {
            "event": event, "external": name, "channel": channel, "n_neighbours": n,
            "channels": f"{channels.size} ({channels[0]}-{channels[-1]})",
            "band": band, "max_lag_s": max_lag_s, "absolute": absolute, "fs_hz": f"{fs_c:g}",
            "start": correlation._iso(times[0]), "end": correlation._iso(times[-1]),
            "best_channel": best, "best_correlation": f"{table.loc[best, 'correlation']:.4f}",
            "best_lag_s": f"{table.loc[best, 'lag_s']:g}", "das_processor": __version__,
        }
        table.attrs.update(meta)
        result = correlation.ExternalCorrelation(
            best_channel=best, correlation=float(table.loc[best, "correlation"]),
            lag_s=float(table.loc[best, "lag_s"]), table=table, times=times,
            external=ext_c, das=das[:, k], lags=lags, xcorr=cc[:, k], meta=meta)
        if write:
            folder = output_dir or self.path_params.get("correlation_path") or "./CORRELATION/"
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name))
            path = os.path.join(folder, f"{str(event).replace(' ', '_')}{suffix}_xcorr_{safe}_ch{channel}.csv")
            correlation.write_table(path, table, kind="external correlation")
            result.meta["file"] = path
        self.external_correlation = result
        logger.info(f"Best correlation with {name}: channel {best}, r = {result.correlation:.3f} "
                    f"at lag {result.lag_s:+.3f} s ({channels.size} channels tried, "
                    f"{times[-1] - times[0]:.1f} s of overlap)")
        return result

    @staticmethod
    def _external_signal(signal, trace_id=None):
        """(signal, name) with files read and one trace taken from a Stream."""
        if isinstance(signal, (str, os.PathLike)):
            from obspy import read as obspy_read
            path = os.fspath(signal)
            signal = obspy_read(path)
            if len(signal) == 0:
                raise ValueError(f"{path}: no traces")
        if isinstance(signal, Stream):
            stream = signal.select(id=trace_id) if trace_id else signal
            if len(stream) == 0:
                raise ValueError(f"no trace {trace_id!r} in the external stream")
            if len(stream) > 1:
                logger.warning(f"{len(stream)} traces in the external stream: using {stream[0].id}"
                               " (give trace_id, or merge gaps first).")
            signal = stream[0]
        if hasattr(signal, "stats") and hasattr(signal, "data"):
            return signal, signal.id
        name = getattr(signal, "name", None) if isinstance(signal, pd.Series) else None
        return signal, str(name) if name else "external"

    def _selected_data(self, channel_range, channel_step, what):
        """(channels, data (samples x channels, float64), label) for the loaded channels,
        or those of ``channel_range`` (all its triplets, in order), thinned with
        ``channel_step``; channels with NaN or inf samples are left out (with a warning).
        Raises ValueError for an unknown ``channel_range``."""
        if channel_range is None:
            channels = np.asarray(self.dfdas.columns)
            label = "all channels"
        else:
            if channel_range not in self.channel_ranges:
                raise ValueError(f"channel_range {channel_range!r} is not in channel_ranges "
                                 f"(defaults.py): {sorted(self.channel_ranges)}")
            sets = [ch for *_, ch in self._channel_range_sets(channel_range)]
            channels = np.concatenate(sets) if sets else np.array([], dtype=int)
            channels = channels[np.sort(np.unique(channels, return_index=True)[1])]
            label = str(channel_range)
        channels = channels[::max(1, int(channel_step))]
        if channels.size == 0:
            logger.warning(f"{what}: no loaded channels in {label}.")
            return channels, np.empty((len(self.dfdas), 0)), label
        data = self.dfdas[channels].to_numpy(dtype=np.float64)
        finite = np.isfinite(data).all(axis=0)
        if not finite.all():
            logger.warning(f"{what}: {np.sum(~finite)} channels with NaN or inf "
                           f"samples left out (e.g. {channels[~finite][0]}).")
            data, channels = data[:, finite], channels[finite]
        return channels, data, label

    def calculate_autocorrelation(self, max_lag_s, channel_range=None, channel_step=1,
                                  freqmin=None, freqmax=None, segment_s=None, event=None,
                                  suffix=None, output_dir=None, write=True):
        """Autocorrelation of each channel for lags from 0 to ``max_lag_s``, normalised to
        1 at lag 0 (see ``das_processor.correlation.autocorrelation``).

        Args:
            max_lag_s: Longest lag in seconds (cut to the record or segment length).
            channel_range: Name in ``channel_ranges`` (defaults.py): the channels of all
                its triplets (default: all loaded channels).
            channel_step: Keep every n-th of those channels.
            freqmin, freqmax: Band-pass in Hz before correlating (one of them gives a
                high- or low-pass). The records are always detrended and tapered.
            segment_s: Average the autocorrelations of consecutive segments of this
                length (more stable for noise); None uses the whole record.
            event, suffix: For the file name (default: the loaded event and the
                time-lapse window suffix).
            output_dir: Folder instead of ``path_params["correlation_path"]``
                (default ``./CORRELATION/``).
            write: Write ``<event><suffix>_autocorr_<channel_range or all>.csv``.

        Returns a DataFrame indexed by ``lag_s`` with one column per channel (metadata in
        ``.attrs``), also kept in ``self.autocorrelation`` (and the file in
        ``self.autocorrelation_file``); None when no data is loaded or no channel is
        left. Plot it with ``plot_autocorrelation``.

        Raises:
            ValueError: unknown ``channel_range`` or ``max_lag_s`` below one sample.
        """
        self.autocorrelation = self.autocorrelation_file = None
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None
        channels, data, label = self._selected_data(channel_range, channel_step, "Autocorrelation")
        if channels.size == 0:
            return None
        fs = 1.0 / float(self.dfdas.meta["dt"])
        data = correlation.condition(data, fs, freqmin, freqmax)
        lags, acf = correlation.autocorrelation(data, fs, max_lag_s, segment_s=segment_s)
        if lags[-1] < max_lag_s - 0.5 / fs:
            logger.warning(f"max_lag_s = {max_lag_s} s cut to {lags[-1]:g} s "
                           "(the record or segment length).")

        band = ""
        if freqmin or freqmax:
            band = f"{freqmin or 0:g}-{freqmax:g} Hz" if freqmax else f"above {freqmin:g} Hz"
        event = event or self.event or "dfdas"
        suffix = self.filename_suffix if suffix is None else suffix
        from . import __version__
        table = pd.DataFrame(acf, index=pd.Index(np.round(lags, 9), name="lag_s"), columns=channels)
        table.attrs.update({
            "event": event, "channel_range": label,
            "channels": f"{channels.size} ({channels[0]}-{channels[-1]})",
            "channel_step": channel_step, "dx": self.dfdas.meta.get("dx", ""), "band": band,
            "max_lag_s": f"{lags[-1]:g}", "segment_s": segment_s or "", "fs_hz": f"{fs:g}",
            "start": self.dfdas.index[0], "duration_s": f"{len(self.dfdas) / fs:g}",
            "das_processor": __version__,
        })
        self.autocorrelation = table
        where = ""
        if write:
            folder = output_dir or self.path_params.get("correlation_path") or "./CORRELATION/"
            name = f"{str(event).replace(' ', '_')}{suffix}_autocorr_{str(label).replace(' ', '_')}.csv"
            self.autocorrelation_file = correlation.write_table(os.path.join(folder, name), table,
                                                                kind="autocorrelation")
            where = f", written to {self.autocorrelation_file}"
        logger.info(f"Autocorrelation of {channels.size} channels ({label}) up to "
                    f"{lags[-1]:g} s{where}")
        return table

    def beamform(self, freqmin, freqmax, win_len_s=2.0, win_frac=0.5, slowness_max=1.0,
                 slowness_step=0.02, method="bartlett", geometry="coords", channel_range=None,
                 channel_step=1, prewhiten=False, event=None, suffix=None, output_dir=None,
                 write=True, keep_maps=True):
        """Sliding-window f-k beamforming of the loaded channels with ObsPy's
        ``array_processing`` (conventional/Bartlett or Capon); see
        ``das_processor.beamforming`` for the method, geometries and references.

        Args:
            freqmin, freqmax: Band in Hz summed over (required).
            win_len_s: Window length in seconds; win_frac: step as a fraction of it.
            slowness_max: Slowness grid from -max to +max, in s/km (1 s/km = 1 km/s
                apparent velocity); slowness_step: grid step in s/km.
            method: ``"bartlett"`` (robust; default) or ``"capon"`` (ObsPy's Capon uses
                one snapshot per frequency and is much less stable with many channels).
            geometry: ``"coords"``: channel positions from the coordinates CSV
                (``path_params["coords_path"]``/``["coords_DAS"]``), 2-D slowness, back
                azimuth; channels missing from the CSV are left out. ``"line"``: a
                straight cable (channel x dx), slowness along the cable only.
            channel_range: Name in ``channel_ranges`` (default: all loaded channels);
                channel_step: keep every n-th channel. The cost grows with channels x
                slowness grid points x frequencies.
            prewhiten: Prewhiten the spectra in each window.
            event, suffix: For the file name (default: the loaded event and the
                time-lapse window suffix).
            output_dir: Folder instead of ``path_params["beamforming_path"]``
                (default ``./BEAMFORMING/``).
            write: Write ``<event><suffix>_beam_<method>_<freqmin>-<freqmax>Hz.csv``
                (and the power maps to the same name with ``.npz``).
            keep_maps: Keep the power over the whole slowness grid of every window in
                ``self.beamforming_maps`` (a ``BeamMaps``), for
                ``plot_beamforming_map``; skipped, with a warning, above 1 GB.

        Returns a DataFrame indexed by window start (UTC) with ``rel_power``,
        ``abs_power``, ``backazimuth``, ``slowness``, ``velocity`` (and
        ``cable_slowness`` for ``"line"``), metadata in ``.attrs``; also kept in
        ``self.beamforming``. None when no data is loaded or no channel is left.

        Raises:
            ValueError: bad band or grid, fewer than 3 channels, data shorter than a
                window, or unknown ``channel_range``/``method``/``geometry``.
        """
        self.beamforming = self.beamforming_file = self.beamforming_maps = None
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None
        if geometry not in ("coords", "line"):
            raise ValueError("geometry must be 'coords' or 'line'")
        channels, data, label = self._selected_data(channel_range, channel_step, "Beamforming")
        if channels.size == 0:
            return None
        dt = float(self.dfdas.meta["dt"])
        dx = float(self.dfdas.meta.get("dx") or 0)

        if geometry == "coords":
            params = {"path_params": self.path_params, "exec_params": self.exec_params}
            positions, keep = [], []
            for i, ch in enumerate(channels):
                try:
                    lat, lon, ele = get_coordinates(int(ch), params, strict=True)
                except (OSError, KeyError, TypeError):
                    continue
                positions.append(dict(latitude=float(lat), longitude=float(lon),
                                      elevation=float(ele) / 1000.0))
                keep.append(i)
            if len(keep) < channels.size:
                logger.warning(f"Beamforming: {channels.size - len(keep)} of {channels.size} "
                               "channels have no coordinates and are left out "
                               "(geometry='line' needs none).")
            channels, data = channels[keep], data[:, keep]
        else:
            if dx <= 0:
                raise ValueError("geometry='line' needs meta['dx'] (channel spacing)")
            positions = [dict(x=float(ch) * dx / 1000.0, y=0.0, elevation=0.0) for ch in channels]
        if channels.size < 3:
            raise ValueError(f"beamforming needs at least 3 channels, {channels.size} left")

        n_grid = int(round(2 * slowness_max / slowness_step)) + 1
        n_grid = n_grid * n_grid if geometry == "coords" else n_grid
        size = beamforming.steering_bytes(channels.size, 1.0 / dt, win_len_s, freqmin, freqmax, n_grid)
        if size > 2e9:
            logger.warning(f"Beamforming needs about {size / 1e9:.1f} GB for the steering "
                           "vectors: consider channel_step, a coarser slowness_step, a "
                           "smaller slowness_max or a narrower band.")

        if isinstance(self.dfdas.index, pd.DatetimeIndex):
            start = UTCDateTime(self.dfdas.index[0].to_pydatetime(warn=False))
        else:
            start = UTCDateTime(self.dfdas.meta["time"])
        stream = Stream()
        for i, ch in enumerate(channels):
            tr = Trace(data=np.ascontiguousarray(data[:, i]))
            tr.stats.sampling_rate = 1.0 / dt
            tr.stats.starttime = start
            tr.stats.station = str(ch)[-5:]
            tr.stats.coordinates = AttribDict(positions[i])
            stream.append(tr)

        if keep_maps:
            map_size = beamforming.maps_bytes(len(self.dfdas) * dt, win_len_s, win_frac,
                                              slowness_max, slowness_step, geometry)
            if map_size > 1e9:
                logger.warning(f"Beamforming maps would need {map_size / 1e9:.1f} GB: not kept "
                               "(coarser slowness_step, smaller slowness_max or larger win_frac).")
                keep_maps = False
        result = beamforming.array_processing(
            stream, freqmin, freqmax, win_len_s=win_len_s, win_frac=win_frac,
            slowness_max=slowness_max, slowness_step=slowness_step, method=method,
            prewhiten=prewhiten, geometry=geometry, return_maps=keep_maps)
        table, maps = result if keep_maps else (result, None)
        event = event or self.event or "dfdas"
        suffix = self.filename_suffix if suffix is None else suffix
        from . import __version__
        table.attrs.update({
            "event": event, "method": method, "geometry": geometry, "band": f"{freqmin:g}-{freqmax:g} Hz",
            "channel_range": label, "channels": f"{channels.size} ({channels[0]}-{channels[-1]})",
            "channel_step": channel_step, "win_len_s": win_len_s, "win_frac": win_frac,
            "slowness_max": slowness_max, "slowness_step": slowness_step,
            "prewhiten": prewhiten, "fs_hz": f"{1.0 / dt:g}", "das_processor": __version__,
            "reference": "ObsPy array_processing (Beyreuther et al. 2010; Krischer et al. 2015)",
        })
        self.beamforming = table
        if maps is not None:
            maps.meta.update(table.attrs)
        self.beamforming_maps = maps
        where = ""
        if write:
            folder = output_dir or self.path_params.get("beamforming_path") or "./BEAMFORMING/"
            name = (f"{str(event).replace(' ', '_')}{suffix}_beam_{method}_"
                    f"{freqmin:g}-{freqmax:g}Hz.csv")
            self.beamforming_file = beamforming.write_beamforming(os.path.join(folder, name), table)
            where = f", written to {self.beamforming_file}"
            if maps is not None:
                maps.save(os.path.splitext(self.beamforming_file)[0] + ".npz")
        best = table["rel_power"].idxmax()
        logger.info(f"Beamforming ({method}, {geometry}, {channels.size} channels, {freqmin:g}-"
                    f"{freqmax:g} Hz): {len(table)} windows; strongest at {best}: "
                    f"slowness {table.loc[best, 'slowness']:.3f} s/km, back azimuth "
                    f"{table.loc[best, 'backazimuth']:.0f} deg{where}")
        return table

    def _channel_range_sets(self, channel_range):
        """(min, max, step, loaded channels) for each triplet of a channel range."""
        ranges = self.channel_ranges[channel_range]
        columns = np.asarray(self.dfdas.columns)
        if not np.issubdtype(columns.dtype, np.number):
            raise ValueError("dfdas columns are not channel numbers (sensor labels?)")
        roi = int(self.roi_step or 1)
        for mn, mx, step in zip(ranges.get("channel_min", []), ranges.get("channel_max", []),
                                ranges.get("channel_step", [])):
            inside = np.sort(columns[(columns >= mn * roi) & (columns < (mx + 1) * roi)])
            if inside.size > 1:
                spacing = float(np.median(np.diff(inside)))
                thin = max(1, int(round(step * roi / spacing))) if spacing > 0 else 1
                inside = inside[::thin]
            yield mn, mx, step, inside

    NORMALIZATION_STRATEGIES = ("rms", "std")

    def normalize_traces(self, normalization_strategy="rms"):
        """Divide every channel of ``self.dfdas`` by its own amplitude, so all traces
        have a comparable scale.

        Args:
            normalization_strategy: ``"rms"`` divides each trace by its root mean
                square, ``"std"`` by its standard deviation (``ddof=1``, as pandas).
                NaN samples are ignored when computing the scale.

        A trace whose scale is 0 or not finite (all zeros, all NaN) is left unchanged,
        with a warning. The data become dimensionless: export to int32 MiniSEED after
        this step would lose them, so use float output. The strategy is recorded in
        ``self.dfdas.meta["normalization"]``.

        Returns True, or False when no data is loaded.

        Raises:
            ValueError: unknown ``normalization_strategy``.
        """
        if normalization_strategy not in self.NORMALIZATION_STRATEGIES:
            raise ValueError(f"normalization_strategy must be one of {self.NORMALIZATION_STRATEGIES}, "
                             f"not {normalization_strategy!r}")
        if self.dfdas is None:
            logger.warning("No data loaded.")
            return False

        data = self.dfdas.to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN traces
            if normalization_strategy == "rms":
                scale = np.sqrt(np.nanmean(data ** 2, axis=0))
            else:
                scale = np.nanstd(data, axis=0, ddof=1)
        bad = ~np.isfinite(scale) | (scale == 0)
        if bad.any():
            channels = np.asarray(self.dfdas.columns)[bad]
            logger.warning(f"{bad.sum()} of {bad.size} traces have no {normalization_strategy} "
                           f"amplitude (e.g. channel {channels[0]}): left unchanged.")
            scale[bad] = 1.0

        dtype = self.dfdas.dtypes.iloc[0] if np.issubdtype(self.dfdas.dtypes.iloc[0], np.floating) else np.float64
        meta = self.dfdas.meta.copy()
        meta["normalization"] = normalization_strategy
        self.dfdas = DASDataFrame((data / scale).astype(dtype, copy=False), index=self.dfdas.index,
                                  columns=self.dfdas.columns, meta=meta)
        logger.info(f"Normalized {data.shape[1]} traces by their {normalization_strategy}.")
        return True

    def bandpass_filter(self, freqmin=None, freqmax=None, order=4, taper=0.05):
        """Zero-phase Butterworth band-pass of every channel of ``self.dfdas``, in place.

        Args:
            freqmin, freqmax: Corners in Hz. With only ``freqmin`` it is a high-pass,
                with only ``freqmax`` a low-pass; a ``freqmax`` at or above the Nyquist
                frequency is dropped.
            order: Butterworth order. The filter runs forwards and backwards
                (``scipy.signal.sosfiltfilt``), so there is no phase shift and the
                effective order is twice this.
            taper: Fraction of the record tapered (Tukey window) at each end, after
                removing each channel's mean, to limit edge effects; 0 for none.

        Channels with NaN or inf samples are left unchanged, with a warning. The filter is
        described in ``self.dfdas.meta["filters"]`` (a text, "; " between filters, so it
        is kept in the HDF5 header).

        Returns True, or False when no data is loaded.

        Raises:
            ValueError: no corner given, corners in the wrong order or not below the
                Nyquist frequency, or ``taper`` outside [0, 0.5].
        """
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return False
        fs = 1.0 / float(self.dfdas.meta["dt"])
        nyq = fs / 2
        if freqmax is not None and freqmax >= nyq:
            logger.warning(f"freqmax {freqmax:g} Hz is not below the Nyquist frequency ({nyq:g} Hz): "
                           "no low-pass.")
            freqmax = None
        if not freqmin and freqmax is None:
            raise ValueError("give freqmin, freqmax or both")
        if freqmin and (freqmin >= nyq or (freqmax is not None and freqmin >= freqmax)):
            raise ValueError(f"freqmin {freqmin:g} Hz must be below freqmax and the Nyquist "
                             f"frequency ({nyq:g} Hz)")
        if not 0 <= taper <= 0.5:
            raise ValueError(f"taper must be in [0, 0.5], not {taper}")
        if freqmin and freqmax is not None:
            sos = sps.butter(order, [freqmin, freqmax], btype="band", fs=fs, output="sos")
            band = f"{freqmin:g}-{freqmax:g} Hz"
        elif freqmin:
            sos = sps.butter(order, freqmin, btype="high", fs=fs, output="sos")
            band = f"above {freqmin:g} Hz"
        else:
            sos = sps.butter(order, freqmax, btype="low", fs=fs, output="sos")
            band = f"below {freqmax:g} Hz"

        data = self.dfdas.to_numpy(dtype=np.float64)
        good = np.isfinite(data).all(axis=0)
        if not good.all():
            channels = np.asarray(self.dfdas.columns)[~good]
            logger.warning(f"{(~good).sum()} of {good.size} channels have NaN or inf samples "
                           f"(e.g. channel {channels[0]}): left unfiltered.")
        x = data[:, good]
        x = x - x.mean(axis=0)
        if taper:
            x = x * sps.windows.tukey(x.shape[0], alpha=2 * taper)[:, None]
        data[:, good] = sps.sosfiltfilt(sos, x, axis=0)

        dtype = self.dfdas.dtypes.iloc[0] if np.issubdtype(self.dfdas.dtypes.iloc[0], np.floating) else np.float64
        meta = self.dfdas.meta.copy()
        record = f"bandpass {band}, Butterworth order {order}, zero phase, taper {taper:g}"
        meta["filters"] = "; ".join(filter(None, [meta.get("filters"), record]))  # a string, for HDF5
        self.dfdas = DASDataFrame(data.astype(dtype, copy=False), index=self.dfdas.index,
                                  columns=self.dfdas.columns, meta=meta)
        self.mseed_stream = None   # a cached stream no longer matches the data
        logger.info(f"Band-pass {band} (Butterworth, order {order}, zero phase) on {good.sum()} channels.")
        return True

    def decimate_dfdas(self, factors=None):
        """
        Decimates self.dfdas based on the decimation factors provided in configuration.
        Updates self.dfdas and its metadata in-place.
        """

        fp = self.freq_params

        if self.dfdas is None:
            logger.warning("No data loaded.")
            return False
        
        # If factors are passed via process_chain, use them; 
        # otherwise, fall back to global_params
        if factors is None:
            factors = fp.get("decimation_factor", [])
        else:
            fp["decimation_factor"] = factors  # Update global_params if factors are passed directly
            logger.info(f"Default decimation factors updated to: {factors}")
        
        for decimation in factors:
             # 1. Current dimensions come from the data itself, not from meta
             nt_in, nx = self.dfdas.shape
             fs_in = 1 / self.dfdas.meta['dt']

             # 2. Filter once, apply it, and record that same array
             fir = design_decimation_fir(decimation)
             sig_decimated = sps.resample_poly(
                 self.dfdas.to_numpy(), up=1, down=decimation, axis=0,
                 window=fir, padtype='edge'
             )

             # 3. New timing from the new dimensions.
             # resample_poly returns ceil(nt_in / decimation) samples, so the
             # sample interval is exactly dt * decimation.
             nt_out = sig_decimated.shape[0]
             dt_out = self.dfdas.meta['dt'] * decimation

             # Start from the data's own first timestamp: meta['time'] goes stale
             # after trim_DAS_data (truncate copies meta unchanged).
             if isinstance(self.dfdas.index, pd.DatetimeIndex):
                 tstart = self.dfdas.index[0].to_pydatetime(warn=False)
             else:
                 tstart = self.dfdas.meta['time']
             t = create_time_axis(tstart, nt_out, dt_out)

             # 4. Rebuild as a DASDataFrame. The constructor recomputes
             # dimensionSizes / dimensionRanges from the new shape.
             meta_out = self.dfdas.meta.copy()
             meta_out.update(dt=dt_out, time=tstart)

             self.dfdas = DASDataFrame(
                 sig_decimated,
                 index=t,
                 columns=self.dfdas.columns,
                 meta=meta_out
             )

             # Consistency check: metadata must match the new dimensions
             if tuple(self.dfdas.meta["dimensionSizes"]) != self.dfdas.shape:
                 logger.warning(
                     f"dimensionSizes {tuple(self.dfdas.meta['dimensionSizes'])} "
                     f"!= data shape {self.dfdas.shape} after decimation.")

             # 5. Record exactly what was applied (kept until new data is loaded)
             self.dfdas_decimation_steps.append(self._make_step(
                 decimation, fs_in, fir=fir,
                 label="Linear-phase FIR (Kaiser) low-pass"))

             logger.info(f"Decimated {nt_in} -> {nt_out} samples x {nx} channels; "
                   f"new sampling rate: {1/dt_out} Hz")

             # CRITICAL: Clear the cached ObsPy stream because the underlying
             # data (sampling rate/length) has changed. Its recorded steps
             # (stored on the stream) go with it.
             self.mseed_stream = None

        return self.dfdas
            

    def decimate_channels(self, factor=2, first=None):
        """Spatial decimation: keep every ``factor``-th trace (column) of ``self.dfdas``,
        in place.

        Traces are only selected, not filtered: energy with a wavelength shorter than
        twice the new trace spacing is aliased (e.g. a 300 m/s wave above
        300 / (2 x spacing) Hz). Remove it first, with ``fk_filter`` or
        ``bandpass_filter``, if that matters.

        Args:
            factor: Keep one trace in ``factor`` (an integer, 1 or more).
            first: Fibre channel number (a dfdas column) of the first trace kept; the
                nearest loaded channel, with a warning, if it is not loaded. Default:
                the first loaded channel.

        The column labels (fibre channel numbers) and ``meta["dx"]`` are kept, so
        distances stay right; ``meta["channel_decimation"]`` records the product of all
        factors applied. The cached MiniSEED stream is cleared.

        Returns the decimated DataFrame, or False when no data is loaded.
        """
        if self.dfdas is None:
            logger.warning("No data loaded.")
            return False
        if isinstance(factor, bool) or int(factor) != factor or factor < 1:
            raise ValueError(f"decimate_channels: factor must be an integer of 1 or more, got {factor!r}")
        factor = int(factor)

        columns = self.dfdas.columns
        start = 0
        if first is not None:
            values = np.asarray(columns, dtype=float)
            start = int(np.argmin(np.abs(values - first)))
            if values[start] != first:
                logger.warning(f"Channel {first:g} is not loaded: starting from the nearest "
                               f"channel, {columns[start]}.")
        nx_in = len(columns)
        kept = self.dfdas.iloc[:, start::factor]

        meta = self.dfdas.meta.copy()
        meta["channel_decimation"] = int(meta.get("channel_decimation") or 1) * factor
        self.dfdas = DASDataFrame(kept.to_numpy(), index=kept.index, columns=kept.columns, meta=meta)
        self.dfdas_offsets = self.dfdas.columns.to_numpy()
        self.mseed_stream = None              # the cached stream no longer matches the data

        spacing = f"; trace spacing {self._trace_spacing():g} m" if len(self.dfdas.columns) > 1 else ""
        logger.info(f"Kept one channel in {factor}, from {columns[start]}: {nx_in} -> "
                    f"{len(self.dfdas.columns)} channels{spacing}.")
        return self.dfdas

    def calculate_hilbert_envelope(self, params=None):
        """Envelope of every channel: the magnitude of the analytic signal (Hilbert
        transform along time), divided by the channel's median envelope, so a value of
        1 is the channel's typical level and 2 is twice it.

        Args:
            params: Optional plot settings remembered for ``plot_hilbert_envelope``:
                ``envelope_cmap``, ``envelope_vmin``, ``envelope_vmax`` (each falls
                back to the same key in ``exec_params``).

        Returns the envelope as a DataFrame with the index and channels of
        ``self.dfdas`` (float32; the settings in ``.attrs``), also kept in
        ``self.hilbert_envelope``; None when no data is loaded. Plot it with
        ``plot_hilbert_envelope``. Run a filter first (``fk_filter``, a band-pass) to
        follow one kind of signal.
        """
        self.hilbert_envelope = None
        if self.dfdas is None:
            logger.warning("No data loaded in self.dfdas. Run load_dfdas_file() first.")
            return None
        ep = self.exec_params or {}
        p = params if isinstance(params, dict) else {}
        style = {key: p.get(f"envelope_{key}", ep.get(f"envelope_{key}"))
                 for key in ("cmap", "vmin", "vmax")}

        data = np.real(self.dfdas.to_numpy(dtype=np.float64))
        envelope = np.abs(sps.hilbert(data, axis=0))              # along time, per channel
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN channels
            median = np.nanmedian(envelope, axis=0, keepdims=True)
            envelope = envelope / median
        envelope = pd.DataFrame(envelope.astype(np.float32), index=self.dfdas.index,
                                columns=self.dfdas.columns)
        envelope.attrs.update({k: v for k, v in style.items() if v is not None})
        self.hilbert_envelope = envelope
        logger.info(f"Envelope of {envelope.shape[1]} channels calculated.")
        return envelope

    def check_data_access(self, experiment_path, datetime_start):
        """
        Verifies that the experiment path and the date-specific 
        subfolder exist before attempting to read files.
        """
        logger.info(f"Checking data access in {experiment_path} for date {datetime_start.strftime('%Y-%m-%d')}")
        # 1. Check base path
        if not os.path.exists(experiment_path):
            logger.error(f"ERROR: Base path does not exist: {experiment_path}")
            return False

        # 2. Check date-specific subfolder (SimpleDAS standard: path/YYYYMMDD)
        date_str = datetime_start.strftime('%Y%m%d')
        date_path = os.path.join(experiment_path, date_str)
        
        if not os.path.exists(date_path):
            logger.error(f"ERROR: Date folder missing: {date_path}")
            logger.info("Check if the drive is mounted or if the event date is correct.")
            return False

        # 3. Check for data type subfolder (e.g., 'dphi')
        dphi_path = os.path.join(date_path, 'dphi')
        if not os.path.exists(dphi_path):
             logger.warning(f"WARNING: 'dphi' folder not found in {date_path}. SimpleDAS might fail.")
             return False
        
        return True
    
    # ============================================================
    # PLOT METHODS
    # ============================================================


    def download_waveform_data(self, station_code=None, starttime=None, endtime=None,
                               network=None, location='*', channel='HHZ', eida_url=None,
                               save_stream=True):
        """
        Download waveform data for a land station from a hardcoded EIDA FDSN node.

        Prompts the user for missing parameters (station code, start/end times) when
        they are not provided. Times should be ISO-like strings parseable by ObsPy
        (e.g. '2020-01-01T00:00:00'). The downloaded Stream is returned and also
        stored on the instance under `self.station_streams[station_code]` if
        `save_stream` is True.

        Hardcoded EIDA base URL may be changed later; currently set to a default
        value compatible with EIDA webservices.
        """
        try:
            from obspy.clients.fdsn import Client
        except Exception:
            logger.error("ObsPy FDSN client not available. Install ObsPy to enable downloads.")
            return None

        # Default EIDA node (can be changed later)
        if eida_url is None:
            eida_url = 'https://webdc.eu'  # hardcoded EIDA-compatible node

        # Ask for station code if not provided
        if station_code is None:
            station_code = input("Enter station code (e.g. ABCD): ").strip()
            if not station_code:
                logger.error("No station code provided. Aborting download.")
                return None

        # Ask for network if not provided
        if network is None:
            net_in = input("Enter network code (or press Enter to use '*'): ").strip()
            network = net_in if net_in else "*"

        # Ask for start and end times if not provided
        if starttime is None:
            s = input("Start time (YYYY-MM-DDTHH:MM:SS): ").strip()
            try:
                starttime = UTCDateTime(s)
            except Exception as e:
                logger.error(f"Invalid start time: {e}")
                return None
        else:
            starttime = UTCDateTime(starttime)

        if endtime is None:
            e = input("End time (YYYY-MM-DDTHH:MM:SS): ").strip()
            try:
                endtime = UTCDateTime(e)
            except Exception as ex:
                logger.error(f"Invalid end time: {ex}")
                return None
        else:
            endtime = UTCDateTime(endtime)

        # Instantiate client and fetch waveforms
        try:
            client = Client(base_url=eida_url)
            logger.info(f"Connecting to EIDA node: {eida_url}")
            st = client.get_waveforms(network, station_code, location, channel, starttime, endtime)
            logger.info(f"Downloaded {len(st)} trace(s) for {station_code} from {starttime} to {endtime}.")
        except Exception as err:
            logger.error(f"Error downloading data from EIDA: {err}")
            return None

        # Store stream on instance
        if save_stream:
            if not hasattr(self, 'station_streams') or self.station_streams is None:
                self.station_streams = {}
            self.station_streams[station_code] = st

        return st

    def _trace_spacing(self) -> float:
        """Distance in metres between adjacent dfdas columns: ``meta["dx"]`` (the fibre
        channel spacing) times the step between the column numbers. Uneven steps (e.g.
        after a subset of several ranges) are logged and their median is used."""
        dx = float(self.dfdas.meta['dx'])
        columns = np.asarray(self.dfdas.columns, dtype=float)
        if columns.size < 2:
            return dx
        steps = np.diff(columns)
        step = float(np.median(np.abs(steps)))
        if not np.allclose(np.abs(steps), step):
            logger.warning(f"The channels are not evenly spaced (steps {np.abs(steps).min():g} to "
                           f"{np.abs(steps).max():g}): the median step, {step:g}, is used.")
        return dx * step

    def fk_filter(self, vmin=1400, vmax=None, sigma=(10, 10), taper=None,
                  dtype=np.float32):
        """
        Apparent-velocity (f-k) pass filter on self.dfdas, in place.

        Keeps energy with vmin <= |f/k| <= vmax (m/s); vmax=None means no upper
        limit. The wavenumber comes from the distance between adjacent columns,
        ``meta["dx"]`` times the step between their channel numbers. sigma is the Gaussian smoothing of the mask edge in
        (frequency bins, wavenumber bins).

        taper: optional Tukey window applied to the data before the FFT to reduce
            edge leakage. None disables it (default). A float alpha applies the
            same fraction to both axes; a tuple (alpha_time, alpha_space) sets
            them separately (None or 0 disables an axis). alpha=0 is
            rectangular, 1 is Hann; 0.05-0.2 is typical. The output is tapered too.
        dtype: working precision. float32 (default) halves memory and keeps the
            FFT in single precision (scipy.fft preserves it); pass np.float64
            for double precision.

        Memory: one real-FFT spectrum (about half the size of a full fft2) plus
        one mask; the mask comes from broadcasting f[:, None] against k[None, :],
        so no meshgrid arrays are built.
        """
        if self.dfdas is None:
            logger.warning("No data loaded; nothing to filter.")
            return None

        logger.info(f"Applying FK filter with vmin={vmin}, vmax={vmax}, taper={taper}.")

        dt = self.dfdas.meta['dt']
        dx = self._trace_spacing()          # between adjacent columns, not between fibre channels
        logger.info(f"FK filter trace spacing: {dx:g} m.")

        # Copy only if the taper will modify the array in place
        data = self.dfdas.to_numpy().astype(dtype, copy=taper is not None)
        nt, nx = data.shape                 # actual shape, not stale meta

        if taper is not None:
            a_t, a_x = (taper, taper) if np.isscalar(taper) else taper
            for a in (a_t, a_x):
                if a is not None and not 0 <= a <= 1:
                    raise ValueError(f"Tukey alpha must be in [0, 1], got {a}.")
            if a_t:
                data *= sps.windows.tukey(nt, alpha=a_t).astype(dtype)[:, None]
            if a_x:
                data *= sps.windows.tukey(nx, alpha=a_x).astype(dtype)[None, :]

        # Real FFT along time (axis 0), full FFT along space (axis 1).
        # axes=(1, 0): the real transform runs over the last listed axis.
        spec = sfft.rfft2(data, axes=(1, 0), workers=-1)       # (nt//2+1, nx)
        del data

        f = sfft.rfftfreq(nt, d=dt).astype(dtype)[:, None]      # (nt//2+1, 1)
        k = np.abs(sfft.fftfreq(nx, d=dx)).astype(dtype)[None, :]  # (1, nx)

        # Velocity test without dividing by k: |f/k| >= vmin  <=>  f >= vmin*k
        mask = f >= vmin * k
        if vmax is not None:
            mask &= f <= vmax * k

        # Smooth the mask edges to reduce ringing. The mask depends on |f|, so a
        # blur over the full f-k plane would see values mirrored about f=0:
        # "mirror" on the frequency axis reproduces that exactly (even nt; for
        # odd nt the top rows differ by <3e-3). The wavenumber axis is periodic.
        mask = ndimage.gaussian_filter(mask.astype(dtype), sigma=sigma,
                                       mode=("mirror", "wrap"))
        spec *= mask
        del mask

        out = sfft.irfft2(spec, s=(nx, nt), axes=(1, 0), workers=-1)   # (nt, nx), real

        self.dfdas = DASDataFrame(
            out,
            index=self.dfdas.index,
            columns=self.dfdas.columns,
            meta=self.dfdas.meta.copy(),
        )
        self.mseed_stream = None   # cached stream no longer matches the data
        return self.dfdas


    def _resolve_whale_stream(
        self, event: str | Stream | Trace | None, stream: Stream | Trace | None
    ) -> Stream | Trace:
        """Pick the data to analyse, without touching self.mseed_stream when the
        caller supplies one.

        Priority: an explicit ``stream`` (or a Stream/Trace passed as ``event``),
        then the already-loaded self.mseed_stream, then a new stream built from
        ``event``. Validation of the stream itself is done by the detector.
        """
        if stream is None and isinstance(event, (Stream, Trace)):
            stream, event = event, None
        if stream is not None:
            return stream

        if self.mseed_stream is None or len(self.mseed_stream) == 0:
            if event is None:
                raise ValueError(
                    "No data to analyse: pass a Stream (stream=...) or an event key.")
            logger.info("Stream is empty; building it from event %s.", event)
            self.mseed_stream = self.dfdas_to_mseed(event, write=False)
            if self.mseed_stream is None or len(self.mseed_stream) == 0:
                raise ValueError(f"Could not build a stream for event {event!r}.")
        return self.mseed_stream


    def baleen_whale_detector(
        self, event: str | None = None, species: str | None = None,
        template: str | None = None, template_fs: float = 100,
        detection_mode: str = 'single', channel_idx: int | None = None,
        band_detect: tuple[float, float] = (15, 25), env_win: float = 0.2,
        thresh: float = 4.5, min_dist: float = 8.0, search_win_sec: float = 1.0,
        corr_thresh: float = 0.15, spec_source: str = "raw",
        spec_fmin: float = 10, spec_fmax: float = 40, spec_nperseg: int = 1042,
        spec_noverlap: int = 900, spec_nfft: int = 2048, spec_dr: float = 15,
        cmap: str = "jet", stream: Stream | Trace | None = None,
        report: bool = True, plot: bool = True,
        save_path: str | os.PathLike | None = "Whale_detector.png", show: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Detect template-matched baleen whale calls in DAS data.

        When ``template`` is omitted, the bundled whale templates are initialized
        in the current directory and ``species`` selects the template.
        The detector selects one channel or processes all channels, finds candidate
        signal peaks from a smoothed amplitude envelope, and checks candidates by
        cross-correlating them with a whale-call template. It prints detection
        summaries and statistics, then displays and saves a plot for one processed
        channel as ``Whale_detector.png``.

        The data source is, in order of priority: ``stream`` (an ObsPy
        ``Stream``, or a single ``Trace``), the processor's already-loaded
        MiniSEED stream, or a stream built from ``event``. A supplied
        ``stream`` is analysed as-is and is neither modified nor stored on the
        processor. Traces may have different sampling rates; each is processed
        at its own rate.

        Args:
            event: Event key used to create the MiniSEED stream when no
                   ``stream`` is given and none is loaded. A Stream/Trace
                   passed here is treated as ``stream``.
            species: Whale species used to select a default template when
                     ``template`` is not provided. Supported values are
                     ``"blue"``, ``"fin"``, ``"humpback"``, ``"sei"``,
                     and ``"minke"``.
            template: Explicit template filename. Takes precedence over
                      ``species``.
            detection_mode: Channel selection mode: ``"single"`` uses
                            ``channel_idx``, ``"auto"`` chooses the
                            channel with the strongest band-passed
                            signal, and ``"all"`` processes every
                            channel.
            channel_idx: Zero-based stream index required when
                         ``detection_mode="single"``.
            band_detect: Low and high cutoff frequencies, in Hz, for the
                         detection band.
            env_win: Moving-average envelope window duration, in seconds.
            thresh: Candidate amplitude threshold as a multiple of the median
                    envelope amplitude.
            min_dist: Minimum separation between candidate peaks, in seconds.
            template_fs: Sampling rate, in Hz, of the template.
            search_win_sec: Cross-correlation search window, in seconds.
            corr_thresh: Minimum cross-correlation value for accepting a
                         candidate.
            spec_source: Signal used to calculate the spectrogram (raw or
                         detection-filtered data).
            spec_fmin: Lower spectrogram frequency limit, in Hz.
            spec_fmax: Upper spectrogram frequency limit, in Hz.
            spec_nperseg: Spectrogram window length in samples.
            spec_noverlap: Number of overlapping samples between spectrogram
                           windows.
            spec_nfft: FFT length used for the spectrogram.
            spec_dr: Spectrogram dynamic range, in dB.
            cmap: Matplotlib colormap name for the spectrogram.
            stream: ObsPy ``Stream`` (or ``Trace``) to analyse directly.
                    Must not contain masked (gappy) data.
            report: Print the detection summary to stdout.
            plot: Draw the detection figure for one processed channel. The
                  figure is also kept as ``self.whale_figure``.
            save_path: File the figure is saved to; ``None`` to skip saving.
            show: Call ``plt.show()``. The figure is closed afterwards either
                  way, so batch runs do not accumulate open figures; the
                  ``self.whale_figure`` object can still be saved or reshown.

        Returns:
            A list of dictionaries, ``all_results``, containing one record for
            each accepted detection across the processed channel(s). It is empty
            when no detections pass the correlation threshold. Each record has:

            - ``sample`` (int): Detection start index in the channel trace.
            - ``time_s`` (float): Detection start time relative to the trace start,
                                  in seconds.
            - ``datetime`` (datetime.datetime): Absolute detection start time.
            - ``corr`` (float): Maximum template cross-correlation value.
            - ``shift_s`` (float): Correlation shift from the approximate start,
                                   in seconds.
            - ``amp_max`` (float): Maximum absolute amplitude in the detection
                                   window.
            - ``signal_rms`` (float): RMS amplitude in the detection window.
            - ``noise_rms`` (float): RMS amplitude in the preceding noise window.
            - ``snr`` (float): Ratio of signal RMS to noise RMS; NaN when the
                               noise RMS is zero.
            - ``channel_idx`` (int): Zero-based index of the channel.
            - ``channel_label`` (str): Channel station label, or a generated
              ``channel_<index>`` label when no station label is available.

            ``single`` and ``auto`` modes return detections for one channel;
            ``all`` mode combines detections from all channels. Printing, plotting
            and saving are optional (``report``, ``plot``, ``save_path``,
            ``show``); with all of them off the method is pure computation.

        Raises:
            ValueError: If neither ``species`` nor ``template`` is provided, if
                the species or detection mode is unsupported, if single mode
                is selected without a channel index, if no stream, loaded data
                or event is available, or if the stream is empty or gappy.
            TypeError: If ``stream`` is not a Stream or Trace.
            FileNotFoundError: If the selected template file does not exist.
            IndexError: If ``channel_idx`` is outside the stream.
        """
        st = self._resolve_whale_stream(event, stream)
        result = detect_baleen_whales(
            st, species=species, template=template, template_fs=template_fs,
            detection_mode=detection_mode, channel_idx=channel_idx,
            params=DetectionParams(
                band_detect=band_detect, env_win=env_win, thresh=thresh,
                min_dist=min_dist, search_win_sec=search_win_sec, corr_thresh=corr_thresh),
            spectrogram=SpectrogramParams(
                source=spec_source, fmin=spec_fmin, fmax=spec_fmax, nperseg=spec_nperseg,
                noverlap=spec_noverlap, nfft=spec_nfft, dr=spec_dr, cmap=cmap),
            report=report, plot=plot, save_path=save_path, show=show)
        self.whale_figure = result.figure
        return result.detections

    _WHALE_CSV_COLUMNS = [
        "channel_idx", "channel_label", "time_s", "datetime", "sample", "corr",
        "shift_s", "amp_max", "signal_rms", "noise_rms", "snr",
    ]

    def detect_whales(
        self, event: str | None = None, suffix: str = "", *,
        species: str | None = None, template: str | None = None, template_fs: float = 100,
        detection_mode: str = "auto", channel_idx: int | None = None,
        detection: Mapping[str, Any] | DetectionParams | None = None,
        spectrogram: Mapping[str, Any] | SpectrogramParams | None = None,
        report: bool = True, plot: bool = True, show: bool = False,
        save_detections: bool = True,
    ) -> WhaleResult | None:
        """Process-chain step: detect baleen whale calls in the event's DAS data.

        Use it in an event's ``process_chain``::

            {"operation": "detect_whales",
             "params": {"species": "fin", "detection_mode": "auto",
                        "detection": {"band_detect": [15, 25], "thresh": 4.5},
                        "spectrogram": {"fmax": 40}}}

        The detector works on an ObsPy Stream. If a stream is already loaded (for
        example by an earlier step) it is used as it is; otherwise the loaded DAS
        data (``self.dfdas``) is converted with ``dfdas_to_mseed`` first. With
        neither, the step logs a warning and does nothing.

        Outputs are named per event and per time-lapse window (``suffix`` is supplied
        by the chain): the figure goes to ``figures_path`` as
        ``<event>_whale-detections<suffix>.png`` and the detections to ``csv_out_path``
        as ``<event>_whale-detections<suffix>.csv`` (one row per detection; the
        file is written even when there are none). The report is logged, not printed,
        and the figure is not shown unless ``show`` is True.

        Args:
            event: Event key (supplied by the chain).
            suffix: Appended to output names (supplied by the chain).
            species: "blue", "fin", "humpback", "sei" or "minke"; selects the bundled
                     template for ``template_fs``. Give this or ``template``.
            template: Path to a template file, instead of ``species``.
            template_fs: Sampling rate of the template file, in Hz.
            detection_mode: "auto" (default; the channel with the largest filtered
                            peak), "single" (needs ``channel_idx``) or "all".
            channel_idx: Zero-based stream index for "single" mode.
            detection: DetectionParams settings, as a dict or instance
                       (band_detect, env_win, thresh, min_dist, search_win_sec,
                       corr_thresh).
            spectrogram: SpectrogramParams settings, as a dict or instance
                         (source, fmin, fmax, nperseg, noverlap, nfft, dr, cmap).
            report: Log the detection summary.
            plot: Draw and save the figure.
            show: Display the figure (blocks until closed); off by default so a
                  batch run does not stop.
            save_detections: Write the detections CSV.

        Returns:
            The WhaleResult (also kept as ``self.whale_result``), or None when
            there was no data.

        Raises:
            ValueError: unknown or invalid settings, no template or species, an
                unknown species or mode. Settings are checked before any data is
                converted, so a mistake fails fast.
        """
        event = event or self.event
        params = as_params(DetectionParams, detection, "detection")
        spec = as_params(SpectrogramParams, spectrogram, "spectrogram")
        template = resolve_template(species, template, template_fs)

        has_stream = self.mseed_stream is not None and len(self.mseed_stream) > 0
        if not has_stream and getattr(self, "dfdas", None) is None:
            logger.warning("detect_whales: no data loaded (no Stream and no dfdas); skipping.")
            return None
        st = self._resolve_whale_stream(event, None)   # converts dfdas when needed

        event_safe = str(event).replace(" ", "_")
        save_path = None
        if plot:
            figures_path = self.path_params.get("figures_path")
            if figures_path:
                os.makedirs(figures_path, exist_ok=True)
                save_path = os.path.join(figures_path, f"{event_safe}_whale-detections{suffix}.png")
            else:
                logger.warning("figures_path is not set; the whale detection figure will not be saved.")

        result = detect_baleen_whales(
            st, template=template, template_fs=template_fs,
            detection_mode=detection_mode, channel_idx=channel_idx,
            params=params, spectrogram=spec,
            report=False, plot=plot, save_path=save_path, show=show)
        traces = [st] if hasattr(st, "stats") else list(st)
        for proc in result.processed:   # the DAS channel and unit, for plot_whale_envelope
            tr = traces[proc["idx"]]
            proc["channel"] = self._trace_channel(tr)
            proc["unit"] = self._data_unit(np.issubdtype(np.asarray(tr.data).dtype, np.integer))
        self.whale_result = result
        self.whale_figure = result.figure

        logger.info("Whale detection for %s: %d detection(s).", event, len(result.detections))
        if report:
            logger.info("Whale detection report:\n%s",
                        format_report(detection_mode, result.processed, result.detections, params))
        if save_detections:
            self._save_whale_detections(result.detections, event_safe, suffix)
        return result

    def _save_whale_detections(self, detections: list[dict[str, Any]], event_safe: str, suffix: str) -> str | None:
        """Write the detections to ``csv_out_path``; returns the file path, or None."""
        csv_dir = self.path_params.get("csv_out_path")
        if not csv_dir:
            logger.warning("csv_out_path is not set; the whale detections were not saved.")
            return None
        os.makedirs(csv_dir, exist_ok=True)
        path = os.path.join(csv_dir, f"{event_safe}_whale-detections{suffix}.csv")
        pd.DataFrame(detections, columns=self._WHALE_CSV_COLUMNS).to_csv(path, index=False)
        logger.info("Saved %d whale detection(s) to %s", len(detections), path)
        return path
