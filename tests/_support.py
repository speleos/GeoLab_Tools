"""Locate and import the package under test.

The package directory (the one holding ``das_processor.py``, normally
``src/das_processor``) is found automatically, or set ``DAS_PACKAGE_DIR``. A source
tree next to ``tests/`` is preferred; otherwise an installed copy is used. Heavy third-party modules that are not
installed (obspy, h5py, tqdm) are replaced by empty stand-ins, so the tests
also run in a lean environment. When they are installed the real ones are
imported; the tests never depend on them because they patch the names used
inside the package modules with the fakes from ``fakes.py``.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")      # no display needed

TESTS_DIR = Path(__file__).resolve().parent
_STUBBED = ("obspy", "obspy.core", "obspy.core.util", "obspy.core.inventory", "obspy.geodetics",
            "obspy.signal", "obspy.signal.cross_correlation", "obspy.taup", "h5py", "tqdm", "tqdm.auto")


class _StubModule(types.ModuleType):
    """Any attribute is an empty class, so ``from obspy import Stream`` works."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (), {})
        setattr(self, name, cls)
        return cls


def _install_missing_stubs() -> None:
    for name in _STUBBED:
        try:
            importlib.import_module(name)
        except ImportError:
            stub = _StubModule(name)
            stub.__path__ = []
            sys.modules[name] = stub


def _find_package_dir() -> Path:
    env = os.environ.get("DAS_PACKAGE_DIR")
    if env:
        return Path(env).resolve()
    root = TESTS_DIR.parent
    for candidate in [root, *sorted(root.glob("*/")), *sorted(root.glob("src/*/"))]:
        if (candidate / "das_processor.py").exists():
            return candidate
    spec = importlib.util.find_spec("das_processor")          # an installed copy
    if spec is not None and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    raise ImportError("das_processor.py not found; set DAS_PACKAGE_DIR to the package directory")


_PACKAGE = None


def package() -> SimpleNamespace:
    """The package: ``pkg.root`` (its ``__init__``), ``pkg.directory`` and the modules
    ``pkg.das_processor``, ``pkg.whale``, ``pkg.coords`` ..."""
    global _PACKAGE
    if _PACKAGE is not None:
        return _PACKAGE
    _install_missing_stubs()
    directory = _find_package_dir()
    name = directory.name
    if str(directory.parent) not in sys.path:
        sys.path.insert(0, str(directory.parent))
    if not (directory / "config.py").exists():          # only for a trimmed copy of the package
        config = types.ModuleType(f"{name}.config")
        config.init_config = config.load_config = config.init_whale_templates = lambda *a, **k: None
        sys.modules[f"{name}.config"] = config
    root = importlib.import_module(name)
    modules = {m: importlib.import_module(f"{name}.{m}")
               for m in ("das_processor", "das_io", "whale", "coords", "stationxml",
                         "plotting", "filters", "s3", "scaling", "_log", "config", "maps", "nsd", "su", "coherence", "correlation", "beamforming", "spectrogram")}
    _PACKAGE = SimpleNamespace(name=name, root=root, directory=directory, **modules)
    return _PACKAGE


def patched(module, **names):
    """``mock.patch.multiple`` for module attributes (the attribute must exist)."""
    return mock.patch.multiple(module, **names)


class LogCapture(logging.Handler):
    """Collect the package's log records: ``with LogCapture() as logs: ...``.

    ``logs.messages(level)`` lists the messages at or above ``level`` (a name such
    as "WARNING"); ``logs.records`` holds the raw records.
    """

    def __init__(self, level: int = 1):
        super().__init__(level)
        self.records: list[logging.LogRecord] = []
        self._logger = logging.getLogger(package().name)
        self._saved_level = None

    def emit(self, record):
        self.records.append(record)

    def __enter__(self):
        self._saved_level = self._logger.level
        self._logger.setLevel(1)
        self._logger.addHandler(self)
        return self

    def __exit__(self, *exc):
        self._logger.removeHandler(self)
        self._logger.setLevel(self._saved_level)
        return False

    def messages(self, level: str = "DEBUG") -> list[str]:
        floor = logging.getLevelName(level)
        return [r.getMessage() for r in self.records if r.levelno >= floor]

    def has(self, text: str, level: str = "DEBUG") -> bool:
        return any(text in m for m in self.messages(level))
