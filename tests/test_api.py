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
                "plot_channel_spectrogram", "plot_channels_spectrogram", "plot_hilbert_envelope", "plot_whale_envelope", "plot_seismic_2d", "plot_seismic_zoom",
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


class StaticChecks(unittest.TestCase):
    """Source-level checks for mistakes that only show up when a code path runs: a method used but
    never defined (``_reset_decimation_history`` was), or a call that does not match its definition."""

    @staticmethod
    def parse(module):
        return ast.parse(inspect.getsource(module))

    def processor_classes(self):
        classes = {}
        for module, name in ((pkg.das_processor, "DASProcessor"), (pkg.plotting, "PlottingMixin")):
            classes[name] = next(n for n in self.parse(module).body if isinstance(n, ast.ClassDef) and n.name == name)
        return classes

    def test_every_self_attribute_the_processor_uses_is_defined(self):
        defined, used = set(), {}
        for cls in self.processor_classes().values():
            for node in cls.body:
                if isinstance(node, ast.FunctionDef):
                    defined.add(node.name)
                elif isinstance(node, ast.Assign):
                    defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
            for node in ast.walk(cls):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
                    if isinstance(node.ctx, ast.Store):
                        defined.add(node.attr)
                    else:
                        used.setdefault(node.attr, []).append(node.lineno)
        self.assertEqual({k: v for k, v in used.items() if k not in defined}, {},
                         "self.<name> is used but never defined or assigned")

    def test_calls_to_processor_methods_and_package_functions_match_their_signatures(self):
        def signature(f):
            a = f.args
            positional = [x.arg for x in a.posonlyargs + a.args]
            required = positional[:len(positional) - len(a.defaults)] if a.defaults else positional
            kwonly_required = [x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None]
            return dict(pos=positional, kwonly=[x.arg for x in a.kwonlyargs], required=required,
                        kwreq=kwonly_required, var=a.vararg is not None, kw=a.kwarg is not None)

        methods = {}
        for cls in self.processor_classes().values():
            for f in cls.body:
                if isinstance(f, ast.FunctionDef):
                    s = signature(f)
                    if not any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in f.decorator_list):
                        s["pos"], s["required"] = s["pos"][1:], s["required"][1:]
                    methods[f.name] = s
        modules = [pkg.das_processor, pkg.das_io, pkg.coords, pkg.stationxml, pkg.filters, pkg.s3,
                   pkg.scaling, pkg.whale, pkg.plotting]
        functions = {}
        for module in modules:
            for f in self.parse(module).body:
                if isinstance(f, ast.FunctionDef):
                    functions.setdefault(f.name, []).append(signature(f))
        problems = []

        def check(call, s, label, module):
            if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
                return
            given = set(s["pos"][:len(call.args)]) | {k.arg for k in call.keywords}
            if not s["var"] and len(call.args) > len(s["pos"]):
                problems.append(f"{module.__name__}:{call.lineno} {label}: too many positional arguments")
            for k in call.keywords:
                if k.arg not in s["pos"] and k.arg not in s["kwonly"] and not s["kw"]:
                    problems.append(f"{module.__name__}:{call.lineno} {label}: unexpected keyword {k.arg!r}")
            missing = [r for r in s["required"] if r not in given] + [r for r in s["kwreq"] if r not in {k.arg for k in call.keywords}]
            if missing and not s["var"]:
                problems.append(f"{module.__name__}:{call.lineno} {label}: missing {missing}")

        for module in modules:
            for node in ast.walk(self.parse(module)):
                if not isinstance(node, ast.Call):
                    continue
                f = node.func
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ("self", "DAS") \
                        and f.attr in methods and module in (pkg.das_processor, pkg.plotting):
                    check(node, methods[f.attr], f"{f.value.id}.{f.attr}", module)
                elif isinstance(f, ast.Name) and len(functions.get(f.id, [])) == 1:
                    check(node, functions[f.id][0], f.id, module)
        self.assertEqual(problems, [])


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
