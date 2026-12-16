"""das_processor: processing tools for Distributed Acoustic Sensing (DAS) data.

Parts of this package are derived from simpleDAS (ASN-Norway/simpleDAS,
GPL-3.0). See the LICENSE file.

Usage
-----
    das-processor init                      # copies defaults.py and sources.py to ./
    das-processor convert-sources sources.py  # converts a sources.py from before 0.4.0
    from das_processor import *             # process_events, DASProcessor, create_global_params, ...

The names below are loaded lazily, from the module that defines them, so that
``das-processor init`` and ``import das_processor`` work without importing obspy,
matplotlib, etc.; each module is imported the first time one of its names is used.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

try:
    __version__ = version("das-processor")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.4.39"

from .config import init_config, init_whale_templates, load_config

# Public names and the module that defines them. Keep the TYPE_CHECKING block
# below in step with this table (a test checks that they agree).
_EXPORTS = {
    ".das_processor": (
        # entry point, validation and the main class
        "process_events",
        "create_global_params",
        "validate_source_channel_ranges",
        "validate_sources",
        "DASProcessor",
    ),
    ".das_io": (
        # DAS file reading/writing (simpleDAS-derived)
        "DASDataFrame",
        "find_DAS_files",
        "load_DAS_files",
        "get_data_indexes",
        "get_filemeta",
        "save_to_DAS_file",
        "str2datetime",
        "convert_index_to_rel_time",
        "create_time_axis",
        "unwrap",
        "wrap",
    ),
    ".coords": (
        "get_earthquake",
        "get_travel_times",
        "get_coordinates",
        "get_azimuth_dip",
        "encode_station_name",
        "degrade_coordinates",
        "clear_coords_cache",
    ),
    ".maps": ("plot_event_map",),
    ".nsd": ("compute_nsd", "plot_nsd", "read_nsd", "write_nsd"),
    ".correlation": ("ExternalCorrelation", "plot_external_correlation", "autocorrelation", "plot_autocorrelation"),
    ".beamforming": ("BeamMaps", "plot_beamforming", "plot_beamforming_map", "read_beamforming"),
    ".spectrogram": ("compute_spectrogram", "plot_spectrograms"),
    ".coherence": (
        "compute_coherence_matrix", "plot_coherence_matrix", "read_coherence", "write_coherence",
        "compute_coherence_spectrum", "plot_coherence_spectrum",
    ),
    ".convert": ("convert_sources", "update_sources"),
    ".stationxml": ("station_xml_creation",),
    ".filters": ("get_cheby2_coeffs", "zerophase_chebyshev_lowpass_filter"),
    ".s3": ("get_data_from_S3",),
    ".whale": (
        # baleen whale call detection on ObsPy streams
        "detect_baleen_whales",
        "DetectionParams",
        "SpectrogramParams",
        "WhaleResult",
    ),
}
_LAZY = {name: module for module, names in _EXPORTS.items() for name in names}

# `from das_processor import *` imports exactly these names.
__all__ = ["init_config", "init_whale_templates", "load_config", "__version__", *_LAZY]

if TYPE_CHECKING:  # for editors and type checkers; never executed
    from .coords import (
        clear_coords_cache,
        degrade_coordinates,
        encode_station_name,
        get_azimuth_dip,
        get_coordinates,
        get_earthquake,
        get_travel_times,
    )
    from .das_io import (
        DASDataFrame,
        convert_index_to_rel_time,
        create_time_axis,
        find_DAS_files,
        get_data_indexes,
        get_filemeta,
        load_DAS_files,
        save_to_DAS_file,
        str2datetime,
        unwrap,
        wrap,
    )
    from .das_processor import (
        DASProcessor,
        create_global_params,
        process_events,
        validate_source_channel_ranges,
        validate_sources,
    )
    from .convert import convert_sources, update_sources
    from .filters import get_cheby2_coeffs, zerophase_chebyshev_lowpass_filter
    from .maps import plot_event_map
    from .nsd import compute_nsd, plot_nsd, read_nsd, write_nsd
    from .correlation import ExternalCorrelation, autocorrelation, plot_autocorrelation, plot_external_correlation
    from .beamforming import BeamMaps, plot_beamforming, plot_beamforming_map, read_beamforming
    from .spectrogram import compute_spectrogram, plot_spectrograms
    from .coherence import (
        compute_coherence_matrix,
        compute_coherence_spectrum,
        plot_coherence_matrix,
        plot_coherence_spectrum,
        read_coherence,
        write_coherence,
    )
    from .s3 import get_data_from_S3
    from .stationxml import station_xml_creation
    from .whale import DetectionParams, SpectrogramParams, WhaleResult, detect_baleen_whales


def __getattr__(name):
    if name in _LAZY:
        value = getattr(import_module(_LAZY[name], __name__), name)
        globals()[name] = value  # cache so __getattr__ is not called again
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))
