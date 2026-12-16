"""The configuration templates, the ``das-processor init`` command and what ships in the wheel."""
import fnmatch
import glob
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.resources import files
from io import StringIO
from pathlib import Path

import numpy as np

from _support import TESTS_DIR, package

pkg = package()
config = pkg.config
REPO = TESTS_DIR.parent


class ConfigCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name)

    def quiet(self, function, *args, **kwargs):
        with redirect_stdout(StringIO()) as out:
            result = function(*args, **kwargs)
        self.output = out.getvalue()
        return result


class InitConfig(ConfigCase):
    def test_creates_the_editable_templates(self):
        created = self.quiet(config.init_config, self.dest)
        self.assertEqual(sorted(p.name for p in created), ["defaults.py", "sources.py"])
        for name in ("defaults.py", "sources.py"):
            self.assertTrue((self.dest / name).stat().st_size > 0, name)

    def test_every_listed_template_ships_with_the_package(self):
        """``das-processor init`` used to fail after creating the files: a listed template did not exist."""
        template_dir = files(pkg.name).joinpath("templates")
        for name in config.TEMPLATES:
            with self.subTest(template=name):
                self.assertTrue(template_dir.joinpath(name).is_file(), f"{name} is listed but missing")

    def test_existing_files_are_never_overwritten_unless_asked(self):
        self.quiet(config.init_config, self.dest)
        (self.dest / "sources.py").write_text("sources = {'mine': {}}\n")
        self.assertEqual(self.quiet(config.init_config, self.dest), [])
        self.assertIn("already exists", self.output)
        self.assertEqual((self.dest / "sources.py").read_text(), "sources = {'mine': {}}\n")
        self.quiet(config.init_config, self.dest, overwrite=True)
        self.assertNotEqual((self.dest / "sources.py").read_text(), "sources = {'mine': {}}\n")

    def test_the_destination_folder_is_created(self):
        self.quiet(config.init_config, self.dest / "new" / "folder")
        self.assertTrue((self.dest / "new" / "folder" / "defaults.py").exists())

    def test_the_command_line_entry_point_runs_init(self):
        from importlib import import_module
        cli = import_module(f"{pkg.name}.cli")
        import sys
        from unittest import mock
        with mock.patch.object(sys, "argv", ["das-processor", "init", str(self.dest)]), redirect_stdout(StringIO()):
            cli.main()
        self.assertTrue((self.dest / "defaults.py").exists() and (self.dest / "sources.py").exists())


class LoadConfig(ConfigCase):
    def test_templates_load_as_modules_with_the_documented_names(self):
        self.quiet(config.init_config, self.dest)
        defaults, sources = config.load_config(self.dest)
        for name in ("path_params", "channel_ranges", "offset_ranges", "freq_params", "acquisition_params",
                     "trace_header", "station_coordinates", "clock_offset"):
            self.assertTrue(hasattr(defaults, name), f"defaults.{name}")
        self.assertIsInstance(sources.sources, dict)
        self.assertTrue(sources.sources)
        for name, event in sources.sources.items():
            self.assertIsInstance(event, dict, name)

    # Known inconsistency in the shipped templates: sources.py's "SUBSET" event asks for the
    # channel range "mseed_IRIS_ALL", which defaults.py does not define. Add that range to
    # defaults.py (or point the event at an existing one), then empty this dict.
    KNOWN_UNDEFINED_RANGES = {"SUBSET": "mseed_IRIS_ALL"}

    def test_the_template_events_use_channel_ranges_that_exist(self):
        self.quiet(config.init_config, self.dest)
        defaults, sources = config.load_config(self.dest)
        undefined = {name: event["channel_ranges"] for name, event in sources.sources.items()
                     if "channel_ranges" in event and event["channel_ranges"] not in defaults.channel_ranges}
        self.assertEqual(undefined, self.KNOWN_UNDEFINED_RANGES,
                         "the templates changed: a new undefined channel range, or the known one was fixed "
                         "(then empty KNOWN_UNDEFINED_RANGES)")

    def test_the_template_events_pass_validate_sources(self):
        from importlib import import_module
        dp = import_module(f"{pkg.name}.das_processor")
        self.quiet(config.init_config, self.dest)
        _, sources = config.load_config(self.dest)
        self.assertEqual(dp.validate_sources(sources), {})

    def test_the_template_process_chains_use_existing_methods_and_parameters(self):
        # run_process_chain drops parameters a method does not take, so a typo would go unnoticed
        import inspect
        from importlib import import_module
        dp = import_module(f"{pkg.name}.das_processor")
        self.quiet(config.init_config, self.dest)
        _, sources = config.load_config(self.dest)
        problems = []
        for name, event in sources.sources.items():
            for step in event.get("process_chain", []):
                method = getattr(dp.DASProcessor, step["operation"], None)
                if method is None:
                    problems.append(f"{name}: no method {step['operation']}")
                    continue
                accepted = inspect.signature(method).parameters
                problems += [f"{name}: {step['operation']} takes no {key!r}"
                             for key in step.get("params", {}) if key not in accepted]
        self.assertEqual(problems, [])

    def test_missing_files_give_a_helpful_error(self):
        with self.assertRaises(FileNotFoundError) as caught:
            config.load_config(self.dest)
        self.assertIn("init", str(caught.exception))


class WhaleTemplates(ConfigCase):
    def test_the_bundled_template_can_be_copied_and_read(self):
        created = self.quiet(config.init_whale_templates, self.dest)
        self.assertIn("FIN_100Hz.txt", [p.name for p in created])
        values = np.loadtxt(self.dest / "FIN_100Hz.txt")
        self.assertEqual(values.ndim, 1)
        self.assertGreater(len(values), 50)
        self.assertTrue(np.all(np.isfinite(values)))

    def test_prefix_filter_ignores_case_and_reports_no_match(self):
        self.assertEqual([p.name for p in self.quiet(config.init_whale_templates, self.dest, prefixes="fin")],
                         ["FIN_100Hz.txt"])
        self.assertEqual(self.quiet(config.init_whale_templates, self.dest / "b", prefixes=["BLUE"]), [])
        self.assertIn("No templates found", self.output)

    def test_existing_templates_are_kept(self):
        self.quiet(config.init_whale_templates, self.dest)
        (self.dest / "FIN_100Hz.txt").write_text("0\n")
        self.assertEqual(self.quiet(config.init_whale_templates, self.dest), [])
        self.assertEqual((self.dest / "FIN_100Hz.txt").read_text(), "0\n")


class Packaging(unittest.TestCase):
    """What the wheel will contain, checked from the source tree."""

    def test_no_test_code_lives_inside_the_package(self):
        stray = sorted(p.name for p in pkg.directory.glob("*.py")
                       if p.name.startswith("test_") or p.name in ("fakes.py", "_support.py", "conftest.py"))
        self.assertEqual(stray, [], "tests belong in tests/, outside src/, so they are not installed")

    def test_every_template_file_is_covered_by_package_data(self):
        try:
            import tomllib
        except ImportError:
            self.skipTest("tomllib needs Python 3.11+")
        pyproject = REPO / "pyproject.toml"
        if not pyproject.exists():
            self.skipTest("pyproject.toml is not next to tests/ (testing an installed copy)")
        patterns = tomllib.loads(pyproject.read_text())["tool"]["setuptools"]["package-data"][pkg.name]
        shipped = {Path(p).as_posix() for pattern in patterns
                   for p in glob.glob(pattern, root_dir=pkg.directory)}
        present = {p.relative_to(pkg.directory).as_posix()
                   for p in (pkg.directory / "templates").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        self.assertEqual(sorted(present - shipped), [], "files in templates/ that the wheel would leave out")


if __name__ == "__main__":
    unittest.main()
