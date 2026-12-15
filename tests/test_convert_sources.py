"""convert_sources: older sources.py files to the "earthquake" dict layout, as text, keeping comments."""
import ast
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from _support import LogCapture, package

pkg = package()
from importlib import import_module  # noqa: E402

conv = import_module(f"{pkg.name}.convert")
cli = import_module(f"{pkg.name}.cli")
coords = pkg.coords
dp = pkg.das_processor

OLD = '''# my events
sources={
"EQ": # an earthquake
\t{"start_time":'2026-04-12 08:30:00.0', "magnitude": 2.3   , "latitude": 31.51 , "longitude": -16.21 , "depth": 0.0 ,
\t"type":'seismic' , "window_in": 0 , "window_duration": 60,  "local": True , "GPS": True, "channel_ranges": 'A',
\t"mode": 'seismic' ,
\t'process_chain':[
\t\t{"operation":'decimate_dfdas', "params":{"factors": [2]}}, # decimate
\t\t]
\t},
"LINES": {
    "start_time": "2026-04-13T00:00:00",
    "type": "seismic",
    "magnitude": 3.1,
    "latitude": 32.0,
    "longitude": -17.0,
    "depth": 12.5,  # km
    "channel_ranges": "A", "window_duration": 60,
},
"PLAIN": {"start_time": "x", "window_duration": 5, "channel_ranges": "A"},
}
'''


def events(text):
    namespace = {}
    exec(compile(text, "sources.py", "exec"), namespace)
    return namespace["sources"]


class Text(unittest.TestCase):
    def setUp(self):
        self.result = conv.convert_sources_text(OLD)
        self.new = events(self.result.text)

    def test_the_earthquake_fields_move_into_a_dict(self):
        self.assertEqual(self.new["EQ"]["earthquake"],
                         dict(latitude=31.51, longitude=-16.21, depth=0.0, magnitude=2.3, local=True))
        self.assertEqual(self.new["LINES"]["earthquake"],
                         dict(latitude=32.0, longitude=-17.0, depth=12.5, magnitude=3.1))
        for name in ("EQ", "LINES"):
            for gone in ("type", "mode", "latitude", "longitude", "depth", "magnitude", "local"):
                self.assertNotIn(gone, self.new[name], f"{name}.{gone}")

    def test_everything_else_is_kept(self):
        old = events(OLD)
        for name, event in old.items():
            for key, value in event.items():
                if key not in ("type", "mode", "latitude", "longitude", "depth", "magnitude", "local"):
                    self.assertEqual(self.new[name][key], value, f"{name}.{key}")
        self.assertEqual(self.new["PLAIN"], old["PLAIN"])

    def test_comments_and_untouched_lines_survive(self):
        text = self.result.text
        self.assertTrue(text.startswith("# my events\n"))
        self.assertIn('"EQ": # an earthquake', text)
        self.assertIn("# decimate", text)
        self.assertIn('"earthquake": {"latitude": 32.0, "longitude": -17.0, "depth": 12.5, '
                      '"magnitude": 3.1},  # depth: km', text)
        self.assertIn('"PLAIN": {"start_time": "x", "window_duration": 5, "channel_ranges": "A"},', text)

    def test_no_trailing_spaces_or_dangling_commas_on_changed_lines(self):
        for line in self.result.text.splitlines():
            if line not in OLD.splitlines():
                self.assertEqual(line, line.rstrip(), repr(line))
                self.assertNotRegex(line, r",\s*\}$")

    def test_the_result_validates_without_deprecation_errors(self):
        self.assertEqual(dp.validate_sources(self.new), {})
        for event in self.new.values():
            self.assertFalse(coords.is_legacy_earthquake(event))

    def test_the_report_lists_each_converted_event(self):
        self.assertEqual(len(self.result.changed), 2)
        self.assertIn('removed "mode": "seismic"', self.result.changed[0])
        self.assertEqual(self.result.warnings, [])

    def test_a_converted_file_is_left_alone(self):
        again = conv.convert_sources_text(self.result.text)
        self.assertFalse(again.modified)
        self.assertEqual(again.text, self.result.text)
        self.assertIn("Nothing to convert", again.report())

    def test_the_shipped_template_needs_no_conversion(self):
        template = Path(pkg.directory, "templates", "sources.py").read_text()
        self.assertFalse(conv.convert_sources_text(template).modified)


class Cases(unittest.TestCase):
    def convert(self, body):
        return conv.convert_sources_text("sources = {\n" + body + "\n}\n")

    def test_the_last_field_without_a_comma(self):
        result = self.convert('"E": {"start_time": "x", "type": "seismic_local", "latitude": 1, '
                              '"longitude": 2, "depth": 3, "magnitude": 4}')
        self.assertEqual(events(result.text)["E"],
                         {"start_time": "x", "earthquake": dict(latitude=1, longitude=2, depth=3, magnitude=4)})
        self.assertIn('"magnitude": 4}}', result.text)

    def test_type_next_to_an_earthquake_dict_is_dropped(self):
        result = self.convert('"E": {"type": "seismic", "earthquake": {"latitude": 1}}')
        self.assertEqual(events(result.text)["E"], {"earthquake": {"latitude": 1}})

    def test_incomplete_or_stray_fields_are_reported_not_changed(self):
        body = ('"BAD": {"type": "seismic", "latitude": 1.0},\n'
                '"XC": {"type": "cross_correlation", "magnitude": 2.3, "local": True},')
        result = self.convert(body)
        self.assertFalse(result.modified)
        self.assertEqual(len(result.warnings), 2)
        self.assertIn("'BAD': type 'seismic' but no longitude, depth, magnitude", result.warnings[0])
        self.assertIn("'XC': has magnitude, local but is not an earthquake", result.warnings[1])

    def test_values_are_copied_as_written(self):
        result = self.convert('"E": {"type": "seismic", "latitude": 31.510, "longitude": -16.21, '
                              '"depth": DEPTH, "magnitude": 2.3}')
        self.assertIn('"latitude": 31.510', result.text)
        self.assertIn('"depth": DEPTH', result.text)           # names survive (no literal check then)

    def test_non_ascii_text_keeps_the_offsets_right(self):
        result = self.convert('"Sismo à noite": {"type": "seismic", "latitude": 1, "longitude": 2, '
                              '"depth": 3, "magnitude": 4, "note": "ção"}')
        self.assertEqual(events(result.text)["Sismo à noite"]["note"], "ção")

    def test_plot_spectrogram_steps_are_renamed(self):
        text = """sources = {
"S": {"start_time": "x", "channel_ranges": "A",  # spectra
      "process_chain": [
          {"operation": 'plot_spectrogram', "params": {'freq_type': "whales", "x": 1}},  # keep me
          {"operation": "plot_spectrogram"},
          {"operation": "decimate_dfdas", "params": {"factors": [2]}},
      ]},
"EQ": {"start_time": "x", "type": "seismic", "latitude": 1, "longitude": 2, "depth": 3,
       "magnitude": 4, "process_chain": [{"operation": "plot_spectrogram", "params": {}}]},
}
"""
        result = conv.convert_sources_text(text)
        new = ast.literal_eval(conv._sources_dict(ast.parse(result.text)))
        chain = new["S"]["process_chain"]
        self.assertEqual(chain[0], {"operation": "plot_channel_spectrogram", "params": {"band": "whales", "x": 1}})
        self.assertEqual(chain[1], {"operation": "plot_channel_spectrogram"})
        self.assertEqual(chain[2]["operation"], "decimate_dfdas")
        self.assertIn("{\"operation\": 'plot_channel_spectrogram', \"params\": {'band': \"whales\"", result.text)
        self.assertIn("# keep me", result.text)
        self.assertEqual(new["EQ"]["process_chain"][0]["operation"], "plot_channel_spectrogram")
        self.assertEqual(new["EQ"]["earthquake"]["depth"], 3)
        report = result.report()
        self.assertIn("'S': operation plot_spectrogram -> plot_channel_spectrogram (freq_type -> band); "
                      "operation plot_spectrogram -> plot_channel_spectrogram", report)
        self.assertFalse(conv.convert_sources_text(result.text).modified)

    def test_files_without_a_sources_dict_are_refused(self):
        for text, message in (("x = 1\n", "no `sources"), ("sources = dict(a=1)\n", "not a dict literal")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                conv.convert_sources_text(text)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name, "sources.py")
        self.path.write_text(OLD, encoding="utf-8")

    def test_in_place_with_a_backup(self):
        result = conv.convert_sources(self.path)
        self.assertTrue(result.modified)
        self.assertEqual(Path(self.tmp.name, "sources.py.bak").read_text(), OLD)
        self.assertEqual(self.path.read_text(), result.text)

    def test_to_another_file(self):
        out = Path(self.tmp.name, "new.py")
        conv.convert_sources(self.path, output=out)
        self.assertEqual(self.path.read_text(), OLD)
        self.assertFalse(Path(self.tmp.name, "sources.py.bak").exists())
        self.assertIn('"earthquake"', out.read_text())

    def test_dry_run_writes_nothing(self):
        conv.convert_sources(self.path, dry_run=True)
        self.assertEqual(self.path.read_text(), OLD)
        self.assertEqual(sorted(os.listdir(self.tmp.name)), ["sources.py"])

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(["convert-sources", *args])
        return code, out.getvalue(), err.getvalue()

    def test_command_line(self):
        code, out, _ = self.run_cli(str(self.path), "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn('+    "earthquake"', out)
        self.assertIn("Dry run: nothing written.", out)
        self.assertEqual(self.path.read_text(), OLD)

        code, out, _ = self.run_cli(str(self.path))
        self.assertEqual(code, 0)
        self.assertIn("original kept as sources.py.bak", out)
        ast.parse(self.path.read_text())

        code, out, _ = self.run_cli(str(self.path))
        self.assertIn("Nothing to convert", out)

    def test_command_line_errors(self):
        code, _, err = self.run_cli(str(Path(self.tmp.name, "missing.py")))
        self.assertEqual((code, "not found" in err), (1, True))
        self.path.write_text("sources = (\n")
        code, _, err = self.run_cli(str(self.path))
        self.assertEqual(code, 1)


class UpdateSources(unittest.TestCase):
    """update_sources: outdated files are converted in place, with a warning and a backup."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.path = self.dir / "sources.py"

    def update(self, *args, **kwargs):
        with LogCapture() as logs, redirect_stdout(io.StringIO()):
            result = conv.update_sources(*args, **kwargs)
        self.logs = logs
        return result

    def test_an_outdated_file_is_converted_with_a_warning_and_a_backup(self):
        self.path.write_text(OLD)
        result = self.update(self.path)
        self.assertTrue(result.modified)
        self.assertEqual(self.path.read_text(), conv.convert_sources_text(OLD).text)
        self.assertEqual((self.dir / "sources.py.bak").read_text(), OLD)
        self.assertTrue(self.logs.has("outdated layout", "WARNING"))
        self.assertTrue(self.logs.has("sources.py.bak", "WARNING"))

    def test_an_up_to_date_file_is_left_alone(self):
        new = conv.convert_sources_text(OLD).text
        self.path.write_text(new)
        result = self.update(self.path)
        self.assertFalse(result.modified)
        self.assertEqual(self.path.read_text(), new)
        self.assertFalse((self.dir / "sources.py.bak").exists())
        self.assertFalse(self.logs.has("outdated", "WARNING"))

    def test_an_earlier_backup_is_never_overwritten(self):
        (self.dir / "sources.py.bak").write_text("# earlier backup\n")
        self.path.write_text(OLD)
        self.update(self.path)
        self.assertEqual((self.dir / "sources.py.bak").read_text(), "# earlier backup\n")
        stamped = sorted(self.dir.glob("sources.py.*.bak"))
        self.assertEqual(len(stamped), 1)
        self.assertEqual(stamped[0].read_text(), OLD)

    def test_backup_false_keeps_no_copy(self):
        self.path.write_text(OLD)
        self.update(self.path, backup=False)
        self.assertEqual(list(self.dir.glob("*.bak")), [])

    def test_missing_and_unreadable_files_are_not_touched(self):
        self.assertIsNone(self.update(self.dir / "missing.py"))
        self.path.write_text("sources = {  # broken\n")
        self.assertIsNone(self.update(self.path))
        self.assertEqual(self.path.read_text(), "sources = {  # broken\n")
        self.assertTrue(self.logs.has("Could not check", "WARNING"))

    def test_load_config_updates_an_outdated_sources_py(self):
        with redirect_stdout(io.StringIO()):
            pkg.config.init_config(self.dir)
        self.path.write_text(OLD)
        with LogCapture() as logs, redirect_stdout(io.StringIO()):
            _, sources = pkg.config.load_config(self.dir)
        self.assertTrue(logs.has("outdated layout", "WARNING"))
        self.assertIn("earthquake", sources.sources["EQ"])
        self.assertTrue((self.dir / "sources.py.bak").exists())

    def test_create_global_params_updates_the_imported_module(self):
        self.path.write_text(OLD)
        module = pkg.config.load_module(self.path, "old_sources")   # loaded before the update
        self.assertNotIn("earthquake", module.sources["EQ"])
        defaults = type("D", (), dict.fromkeys(
            ("freq_params", "path_params", "trace_header", "channel_ranges", "offset_ranges",
             "station_coordinates", "acquisition_params", "clock_offset"), {}))
        with LogCapture() as logs, redirect_stdout(io.StringIO()):
            params = dp.create_global_params(defaults, module, {})
        self.assertTrue(logs.has("outdated layout", "WARNING"))
        self.assertIn("earthquake", params["sources"]["EQ"])
        self.assertIs(module.sources, params["sources"])

    def test_plain_dicts_and_modules_without_a_file_are_accepted(self):
        sources = type("S", (), {"sources": {"A": {}}})
        defaults = type("D", (), dict.fromkeys(
            ("freq_params", "path_params", "trace_header", "channel_ranges", "offset_ranges",
             "station_coordinates", "acquisition_params", "clock_offset"), {}))
        self.assertEqual(dp.create_global_params(defaults, sources, {})["sources"], {"A": {}})


if __name__ == "__main__":
    unittest.main()
