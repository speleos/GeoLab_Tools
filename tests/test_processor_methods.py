"""Real DASProcessor methods, run with only file access replaced: the decimation history, loading an
event, trim times and deleting raw data. (test_process_events.py uses a fake processor; these do not.)"""
import datetime as dt
import unittest
from unittest import mock

import numpy as np

from _support import LogCapture, package, patched
from fakes import FakeStream, FakeUTC

pkg = package()
dp = pkg.das_processor

STEP = dict(factor=5, input_sampling_rate=1000.0)
OTHER_STEP = dict(factor=4, input_sampling_rate=200.0)


class ProcCase(unittest.TestCase):
    def setUp(self):
        patcher = patched(dp, UTCDateTime=FakeUTC)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.logs = LogCapture()
        self.logs.__enter__()
        self.addCleanup(self.logs.__exit__)

    def processor(self, **attrs):
        """A real DASProcessor without running its constructor (which needs the full configuration)."""
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        state = dict(exec_params={"station": "STA"}, path_params={"experiment_path": "/data", "events_path": "/events"},
                     acquisition_params={}, sources={}, event_info={}, dfdas=None, mseed_stream=None,
                     dfdas_decimation_steps=[], roi_step=4, clock_offset=0.0, station_coordinates={},
                     gps_locked=None)
        state.update(attrs)
        p.__dict__.update(state)
        return p


class DecimationHistory(ProcCase):
    def stream_with(self, steps=None):
        stream = FakeStream()
        if steps is not None:
            stream.decimation_steps = steps
        return stream

    def test_the_history_is_the_dataframe_steps_then_the_stream_steps(self):
        p = self.processor(dfdas_decimation_steps=[STEP], mseed_stream=self.stream_with([OTHER_STEP]))
        self.assertEqual(p.get_decimation_steps(), [STEP, OTHER_STEP])

    def test_a_stream_that_was_never_decimated_has_no_steps(self):
        for stream in (None, self.stream_with()):
            with self.subTest(stream=stream):
                p = self.processor(dfdas_decimation_steps=[STEP], mseed_stream=stream)
                self.assertEqual(p.get_decimation_steps(), [STEP])

    def test_new_data_clears_the_dataframe_history(self):
        p = self.processor(dfdas_decimation_steps=[STEP, OTHER_STEP])
        p._reset_decimation_history("dfdas")
        self.assertEqual(p.dfdas_decimation_steps, [])

    def test_building_a_stream_keeps_the_dataframe_history(self):
        """The DataFrame was decimated; the StationXML response needs those steps for the new stream."""
        p = self.processor(dfdas_decimation_steps=[STEP], mseed_stream=self.stream_with())
        p._reset_decimation_history("stream")
        self.assertEqual(p.dfdas_decimation_steps, [STEP])

    def test_an_existing_stream_keeps_the_history_that_describes_it(self):
        stream = self.stream_with([OTHER_STEP])
        p = self.processor(mseed_stream=stream)
        p._reset_decimation_history("stream")
        self.assertEqual(stream.decimation_steps, [OTHER_STEP])

    def test_a_stream_without_a_history_is_not_an_error(self):
        for stream in (None, self.stream_with()):
            with self.subTest(stream=stream):
                self.processor(mseed_stream=stream)._reset_decimation_history("stream")

    def test_unknown_domains_are_rejected(self):
        with self.assertRaises(ValueError):
            self.processor()._reset_decimation_history("both")


class LoadEventData(ProcCase):
    """load_event_data with the file-reading steps replaced."""

    def loader(self, *, files=("a.h5",), channels=None, **attrs):
        calls = self.calls = []
        p = self.processor(**attrs)
        channels = np.arange(3) if channels is None else channels

        def locate(event):
            calls.append(("locate", event))
            p.files = list(files)

        def trim(event, station=None):
            calls.append(("trim", event, station))
            return (10, 8), dt.datetime(2026, 1, 1), dt.timedelta(seconds=60)

        def calculate_channels(event):
            calls.append(("channels", event))
            return channels, 0, 10, 1

        def load(event, replace_DAS=False):
            calls.append(("load", event, replace_DAS))
            p.dfdas = "DATA"

        p.locate_event_data, p.calculate_trim_times = locate, trim
        p.calculate_channels, p.load_dfdas_file = calculate_channels, load
        return p

    def test_a_successful_load_runs_the_steps_in_order(self):
        p = self.loader(sources={"EV": {"GPS": True}})
        self.assertIs(p.load_event_data("EV", replace_DAS=True), True)
        self.assertEqual(self.calls, [("trim", "EV", "STA"), ("locate", "EV"), ("channels", "EV"), ("load", "EV", True)])
        self.assertEqual((p.event, p.dfdas), ("EV", "DATA"))
        self.assertEqual(p.figsize, (10, 8))
        self.assertIs(p.gps_locked, True)
        self.assertNotIn("gps_status", p.acquisition_params, "the header code is not overwritten by the source flag")

    def test_new_data_starts_from_a_clean_state_including_the_decimation_history(self):
        """Used to stop with AttributeError: the helper that resets the history did not exist."""
        p = self.loader(dfdas="old", mseed_stream=FakeStream(), dfdas_offsets="old",
                        dfdas_decimation_steps=[STEP, OTHER_STEP])
        p.locate_event_data = lambda event: (_ for _ in ()).throw(AssertionError("reached"))
        with self.assertRaises(AssertionError):                 # stop right after the reset
            p.load_event_data("EV")
        self.assertEqual(p.dfdas_decimation_steps, [])
        self.assertIsNone(p.dfdas)
        self.assertIsNone(p.mseed_stream)

    def test_two_windows_in_a_row_do_not_accumulate_decimation_steps(self):
        p = self.loader()
        for _ in range(2):
            p.load_event_data("EV")
            p.dfdas_decimation_steps.append(STEP)               # what decimate_dfdas records
        p.load_event_data("EV")
        self.assertEqual(p.dfdas_decimation_steps, [])

    def test_no_files_is_an_error_and_stops_early(self):
        p = self.loader(files=())
        self.assertIs(p.load_event_data("EV"), False)
        self.assertNotIn("channels", [c[0] for c in self.calls])
        self.assertTrue(self.logs.has("No files found for EV", "ERROR"))

    def test_no_channels_is_an_error_and_nothing_is_loaded(self):
        p = self.loader(channels=np.array([]))
        self.assertIs(p.load_event_data("EV"), False)
        self.assertNotIn("load", [c[0] for c in self.calls])
        self.assertTrue(self.logs.has("No valid channels found", "ERROR"))

    def test_time_lapse_keeps_the_window_start_set_by_the_loop(self):
        start = mock.Mock()
        start.datetime = dt.datetime(2026, 4, 13, 6)
        p = self.loader(datetime_start=start)
        p.load_event_data("EV", mode="time_lapse")
        self.assertEqual(p.datetime_start, dt.datetime(2026, 4, 13, 6))
        self.assertNotIn("trim", [c[0] for c in self.calls])
        self.assertEqual(p.figsize, (10, 8))

    def test_stale_gps_information_recomputes_the_times_and_relocates_the_files(self):
        p = self.loader(sources={"EV": {"GPS": False}})
        original_locate = p.locate_event_data

        def locate(event):
            original_locate(event)
            p.acquisition_params["gps_status"] = 0               # OptoDAS code 0: the file header says GPS is locked
        p.locate_event_data = locate
        p.load_event_data("EV")
        self.assertEqual([c[0] for c in self.calls], ["trim", "locate", "trim", "locate", "channels", "load"])
        self.assertTrue(self.logs.has("GPS information was stale", "WARNING"))
        self.assertIs(p.gps_locked, True)

    def test_an_unlocked_header_is_not_mistaken_for_a_locked_one(self):
        """Header code 6 means no GPS; it used to be read as 'locked' because it is truthy."""
        for status in (6, 1, True):
            with self.subTest(status=status):
                p = self.loader(sources={"EV": {"GPS": False}})
                original_locate = p.locate_event_data

                def locate(event, p=p, original_locate=original_locate, status=status):
                    original_locate(event)
                    p.acquisition_params["gps_status"] = status
                p.locate_event_data = locate
                p.load_event_data("EV")
                self.assertEqual([c[0] for c in self.calls], ["trim", "locate", "channels", "load"])
                self.assertIs(p.gps_locked, False)


class TrimTimes(ProcCase):
    EVENT = {"start_time": "2026-04-12 08:30:00.0", "end_time": "2026-04-13 00:00:00.0", "window_in": 10, "type": "whales"}

    def trim(self, event=None, **attrs):
        info = dict(self.EVENT if event is None else event)
        attrs.setdefault("gps_locked", True)
        p = self.processor(event_info=info, **attrs)
        return p, p.calculate_trim_times("EV")

    def test_the_duration_is_computed_from_string_times_when_no_window_duration_is_given(self):
        """The event definitions hold strings; subtracting them used to raise TypeError."""
        p, (figsize, start, duration) = self.trim()
        self.assertNotIn("window_duration", p.event_info, "the event definition is not modified")
        self.assertEqual(duration, dt.timedelta(seconds=15.5 * 3600 + 10))
        self.assertTrue(self.logs.has("`window_duration` was not set for EV", "WARNING"))

    def test_an_explicit_window_duration_is_used_as_given(self):
        _, (_, _, duration) = self.trim(dict(self.EVENT, window_duration=600))
        self.assertEqual(duration, dt.timedelta(seconds=610))
        self.assertFalse(self.logs.has("`window_duration` was not set"))

    def test_other_event_types_start_window_in_seconds_before_the_start_time(self):
        _, (figsize, start, _) = self.trim(dict(self.EVENT, window_duration=600))
        self.assertEqual(start, dt.datetime(2026, 4, 12, 8, 29, 50))
        self.assertEqual(figsize, (10, 8))

    def test_gps_status_decides_whether_the_clock_offset_applies(self):
        p, _ = self.trim(dict(self.EVENT, window_duration=1), clock_offset=2.5)
        self.assertEqual(p.clock_offset, 0)
        p, _ = self.trim(dict(self.EVENT, window_duration=1), gps_locked=False, clock_offset=0)
        self.assertTrue(self.logs.has("No GPS timing reported", "WARNING"))

    def test_without_a_load_the_event_gps_flag_is_used(self):
        p, _ = self.trim(dict(self.EVENT, window_duration=1, GPS=False), gps_locked=None, clock_offset=2.5)
        self.assertEqual(p.clock_offset, 2.5)
        p, _ = self.trim(dict(self.EVENT, window_duration=1, GPS=True), gps_locked=None, clock_offset=2.5)
        self.assertEqual(p.clock_offset, 0)

    def test_a_missing_window_in_counts_as_zero(self):
        event = {k: v for k, v in self.EVENT.items() if k != "window_in"}
        _, (_, start, duration) = self.trim(dict(event, window_duration=600))
        self.assertEqual(start, dt.datetime(2026, 4, 12, 8, 30))
        self.assertEqual(duration, dt.timedelta(seconds=600))


class DeleteEventData(ProcCase):
    def setUp(self):
        super().setUp()
        self.found = []
        self.find_calls = []

        def find(path, **kwargs):
            self.find_calls.append((path, kwargs))
            return list(self.found), None, None

        patcher = patched(dp, find_DAS_files=find)
        patcher.start()
        self.addCleanup(patcher.stop)
        remove = mock.patch.object(dp.os, "remove")
        self.remove = remove.start()
        self.addCleanup(remove.stop)

    def delete(self, info, **kw):
        p = self.processor(event_info=info)
        return p.delete_event_data("EV", **kw)

    def test_a_dry_run_lists_the_files_and_removes_nothing(self):
        self.found = ["/data/a.h5", "/data/b.h5"]
        self.delete({"start_time": "2026-04-12 08:30:00", "end_time": "2026-04-12 08:31:00"})
        self.remove.assert_not_called()
        self.assertTrue(self.logs.has("2 files selected"))
        self.assertTrue(self.logs.has("- /data/b.h5"))
        self.assertTrue(self.logs.has("Dry run: no DAS files deleted for event EV"))

    def test_files_are_removed_only_when_asked(self):
        self.found = ["/data/a.h5", "/data/b.h5"]
        self.delete({"start_time": "2026-04-12 08:30:00", "end_time": "2026-04-12 08:31:00"}, dry_run=False)
        self.assertEqual([c.args[0] for c in self.remove.call_args_list], ["/data/a.h5", "/data/b.h5"])
        self.assertTrue(self.logs.has("Deleted 2 DAS files for event EV"))

    def test_the_search_window_comes_from_start_and_end_time(self):
        self.delete({"start_time": "2026-04-12 08:30:00", "end_time": "2026-04-12 08:31:30"})
        path, kwargs = self.find_calls[0]
        self.assertEqual(path, "/data")
        self.assertEqual(kwargs["start"], dt.datetime(2026, 4, 12, 8, 30), "find_DAS_files needs a datetime")
        self.assertEqual(kwargs["duration"], 90.0)

    def test_a_duration_can_replace_the_end_time(self):
        for key in ("duration", "window_duration"):
            with self.subTest(key=key):
                self.find_calls.clear()
                self.delete({"start_time": "2026-04-12 08:30:00", key: 120})
                self.assertEqual(self.find_calls[0][1]["duration"], 120.0)

    def test_no_matching_files_is_reported_and_returns_an_empty_list(self):
        self.assertEqual(self.delete({"start_time": "2026-04-12 08:30:00", "end_time": "2026-04-12 08:31:00"}), [])
        self.assertTrue(self.logs.has("nothing was deleted", "WARNING"))

    def test_no_message_is_logged_twice(self):
        self.found = ["/data/a.h5"]
        self.delete({"start_time": "2026-04-12 08:30:00", "end_time": "2026-04-12 08:31:00"}, dry_run=False)
        messages = self.logs.messages()
        self.assertEqual([m for a, m in zip(messages, messages[1:]) if a == m], [])
        self.assertEqual(sum("deleting raw DAS data" in m for m in messages), 1)

    def test_incomplete_or_invalid_ranges_are_rejected(self):
        bad = {"no start": {"end_time": "2026-04-12 08:31:00"}, "no end or duration": {"start_time": "2026-04-12 08:30:00"},
               "bad duration": {"start_time": "2026-04-12 08:30:00", "duration": "long"},
               "end before start": {"start_time": "2026-04-12 08:31:00", "end_time": "2026-04-12 08:30:00"}}
        for name, info in bad.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                self.delete(info)
        self.assertEqual(self.find_calls, [])

    def test_the_experiment_path_must_be_configured(self):
        p = self.processor(event_info={"start_time": "2026-04-12 08:30:00", "end_time": "2026-04-12 08:31:00"},
                           path_params={})
        with self.assertRaises(ValueError):
            p.delete_event_data("EV")


if __name__ == "__main__":
    unittest.main()


class TimeLapseWindows(ProcCase):
    """Each window is exported to <events_path>/<event>_<YYYYmmdd_HHMM>.hdf5 and, once there, loaded from it."""

    def setUp(self):
        super().setUp()
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.info = {"mode": "time_lapse", "start_time": "2026-04-13 00:00:00", "end_time": "2026-04-13 01:00:00",
                     "window_duration": 1800, "GPS": True}

    def proc(self, **attrs):
        return self.processor(event_info=dict(self.info), path_params={"experiment_path": "/raw",
                                                                         "events_path": self.tmp.name}, **attrs)

    def test_the_window_file_name_carries_the_suffix_only_in_time_lapse(self):
        import os
        p = self.proc(filename_suffix="_20260413_0030")
        self.assertEqual(p._event_hdf5_path("MY EV"), os.path.join(self.tmp.name, "MY_EV_20260413_0030.hdf5"))
        p.event_info = {}
        self.assertEqual(p._event_hdf5_path("MY EV"), os.path.join(self.tmp.name, "MY_EV.hdf5"))

    def test_every_window_is_loaded_and_processed_even_if_already_exported(self):
        import os
        open(os.path.join(self.tmp.name, "EV_20260413_0000.hdf5"), "w").close()
        p = self.proc(filename_suffix="")
        seen = []

        def load(event, mode=None):
            seen.append((mode, p.filename_suffix, os.path.exists(p._event_hdf5_path(event))))
            return True
        p.load_event_data = load
        p.run_process_chain = lambda suffix="": seen.append(("chain", suffix))
        # datetimes stand in for UTCDateTime: the loop compares, adds timedeltas and uses strftime
        with patched(dp, UTCDateTime=dt.datetime.fromisoformat, tqdm=lambda it, **k: it):
            p.process_time_lapse("EV")
        self.assertEqual(seen, [("time_lapse", "_20260413_0000", True), ("chain", "_20260413_0000"),
                                ("time_lapse", "_20260413_0030", False), ("chain", "_20260413_0030")])
        self.assertTrue(self.logs.has("already exported: loading"))
        self.assertEqual(p.filename_suffix, "")

    def run_load(self, window_exists, save=True):
        import os
        p = self.proc(filename_suffix="_20260413_0000", exec_params={"save_DFDAS": save}, channels=np.arange(3),
                      datetime_start=dt.datetime(2026, 4, 13), duration=1800, roi_step=4, first_chan=0, last_chan=10)
        window = p._event_hdf5_path("EV")
        if window_exists:
            open(window, "w").close()
        calls = []

        class Frame:
            meta = {}
            columns = mock.Mock(to_numpy=lambda: np.arange(3))

        with patched(dp, find_DAS_files=lambda path, **k: (calls.append(("raw", path)), (["raw.h5"], [0], [0]))[1],
                     get_data_indexes=lambda f: (calls.append(("local", f)), ([0], [0]))[1],
                     load_DAS_files=lambda files, *a, **k: Frame(),
                     DASDataFrame=lambda df, meta=None: df,
                     get_filemeta=lambda f, n: {},
                     save_to_DAS_file=lambda df, path, *a, **k: (calls.append(("save", path)), [path])[1]):
            p.load_dfdas_file("EV")
        return calls, window, os

    def test_an_exported_window_is_loaded_from_its_file(self):
        calls, window, _ = self.run_load(window_exists=True)
        self.assertEqual(calls, [("local", window)])

    def test_a_new_window_is_read_raw_and_exported(self):
        calls, window, _ = self.run_load(window_exists=False)
        self.assertEqual(calls, [("raw", "/raw"), ("save", window)])

    def test_without_save_dfdas_nothing_is_exported(self):
        calls, _, _ = self.run_load(window_exists=False, save=False)
        self.assertEqual(calls, [("raw", "/raw")])
