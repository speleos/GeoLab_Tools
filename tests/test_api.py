"""The package keeps working for existing imports and call signatures."""
import ast
import inspect
import os
import subprocess
import sys
import unittest
from importlib import import_module
from pathlib import Path

from _support import package

pkg = package()
dp = pkg.das_processor

MOVED_PUBLIC_NAMES = {
    "das_io": ["DictFile", "DASDataFrame", "load_DAS_files", "find_DAS_files", "get_data_indexes",
               "get_filemeta", "save_to_DAS_file", "str2datetime", "create_time_axis", "unwrap", "wrap",
               "convert_index_to_rel_time", "save", "load", "load_keys"],
    "coords": ["get_coordinates", "get_azimuth_dip", "degrade_coordinates", "encode_station_name",
               "clear_coords_cache", "get_travel_times"],
    "filters": ["design_decimation_fir", "get_cheby2_coeffs", "zerophase_effective_fir",
                "zerophase_chebyshev_lowpass_filter"],
    "scaling": ["check_int32_scaling", "INT32_SCALES", "INT32_MAX"],
    "stationxml": ["station_xml_creation"],
    "s3": ["get_data_from_S3"],
}
PLOT_METHODS = ["plot_channel_map", "plot_cross_correlation_heatmap", "plot_cross_correlation_lines",
                "plot_spectrogram", "plot_hilbert_envelope", "plot_seismic_2d", "plot_seismic_zoom",
                "plot_seismic_section", "plot_seismic_enhanced", "plot_record_sections"]


class PackageRoot(unittest.TestCase):
    """``import das_processor``: the lazily loaded names in ``__init__.py``."""

    root = pkg.root

    def test_every_exported_name_resolves(self):
        """``from das_processor import *`` used to fail: a listed name was not defined anywhere."""
        unresolved = [name for name in self.root.__all__ if not hasattr(self.root, name)]
        self.assertEqual(unresolved, [])
        namespace = {}
        exec("from %s import *" % pkg.name, namespace)
        for name in self.root.__all__:
            self.assertIn(name, namespace)

    def test_each_name_is_the_object_defined_in_its_module(self):
        for module, names in self.root._EXPORTS.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(self.root, name),
                                  getattr(import_module(module, pkg.name), name))

    def test_a_name_is_exported_once(self):
        listed = [name for names in self.root._EXPORTS.values() for name in names]
        self.assertEqual(len(listed), len(set(listed)))

    def test_dir_and_unknown_attributes(self):
        self.assertIn("process_events", dir(self.root))
        self.assertIn("detect_baleen_whales", dir(self.root))
        with self.assertRaises(AttributeError):
            self.root.no_such_name

    def test_the_whale_entry_points_are_exported(self):
        self.assertIs(self.root.detect_baleen_whales, pkg.whale.detect_baleen_whales)
        self.assertIs(self.root.DetectionParams, pkg.whale.DetectionParams)

    def test_the_type_checking_block_lists_the_same_names(self):
        """Editors read the ``if TYPE_CHECKING`` imports; they must not drift from ``_EXPORTS``."""
        tree = ast.parse((pkg.directory / "__init__.py").read_text())
        block = next(n for n in tree.body if isinstance(n, ast.If) and "TYPE_CHECKING" in ast.unparse(n.test))
        imported = {a.name: "." + n.module for n in block.body if isinstance(n, ast.ImportFrom) for a in n.names}
        declared = {name: module for module, names in self.root._EXPORTS.items() for name in names}
        self.assertEqual(imported, declared)

    def test_importing_the_package_does_not_import_the_heavy_libraries(self):
        """``das-processor init`` must work without obspy, matplotlib, h5py ..."""
        code = ("import sys, %s; heavy = [m for m in ('obspy', 'h5py', 'matplotlib', 'pandas', 'scipy', '%s.das_processor') "
                "if m in sys.modules]; print(heavy)" % (pkg.name, pkg.name))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(pkg.directory.parent), os.environ.get("PYTHONPATH", "")]))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[]")

    def test_config_helpers_and_version_are_available_without_the_heavy_imports(self):
        for name in ("init_config", "init_whale_templates", "load_config"):
            self.assertTrue(callable(getattr(self.root, name)), name)
        self.assertIsInstance(self.root.__version__, str)


class ReExports(unittest.TestCase):
    def test_moved_names_are_importable_from_das_processor(self):
        for module, names in MOVED_PUBLIC_NAMES.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertTrue(hasattr(dp, name), f"das_processor.{name} is missing")
                    self.assertIs(getattr(dp, name), getattr(getattr(pkg, module), name))

    def test_main_entry_points_exist(self):
        for name in ("DASProcessor", "process_events", "create_global_params"):
            self.assertTrue(callable(getattr(dp, name)), name)


class ProcessorMethods(unittest.TestCase):
    def test_plot_methods_come_from_the_mixin(self):
        self.assertIn(pkg.plotting.PlottingMixin, dp.DASProcessor.__mro__)
        for name in PLOT_METHODS:
            with self.subTest(name=name):
                self.assertIs(getattr(dp.DASProcessor, name), getattr(pkg.plotting.PlottingMixin, name))

    def test_whale_entry_points(self):
        sig = inspect.signature(dp.DASProcessor.baleen_whale_detector)
        for name in ("event", "species", "template", "template_fs", "detection_mode", "channel_idx",
                     "band_detect", "env_win", "thresh", "min_dist", "search_win_sec", "corr_thresh",
                     "spec_source", "spec_fmin", "spec_fmax", "cmap", "stream", "report", "plot",
                     "save_path", "show"):
            self.assertIn(name, sig.parameters)
        self.assertEqual(sig.parameters["event"].default, None)

    def test_chain_steps_receive_event_and_suffix(self):
        """run_process_chain injects ``event`` and ``suffix`` into steps that accept them."""
        for name in ("detect_whales", "plot_record_sections", "plot_seismic_section", "plot_seismic_enhanced"):
            params = inspect.signature(getattr(dp.DASProcessor, name)).parameters
            with self.subTest(step=name):
                self.assertIn("event", params)
                self.assertIn("suffix", params)
                self.assertFalse(any(p.kind is inspect.Parameter.VAR_KEYWORD and name == "detect_whales"
                                     for p in params.values()),
                                 "detect_whales must not take **kwargs, so stray chain keys are filtered")


if __name__ == "__main__":
    unittest.main()
