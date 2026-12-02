"""process_events: mode dispatch, skipped events, S3 download, and the chain runner."""
import contextlib
import unittest

from _support import LogCapture, package, patched

pkg = package()
dp = pkg.das_processor

CHAIN = [{"operation": "x"}]
S3_EVENT = dict(mode="s3_download", s3_bucket="b", endpoint_url="u", DAS_data_path="/d",
                start_time="a", end_time="b")


class FakeDF:
    shape = (100, 10)


class Ticker:
    def __init__(self):
        self.t = 0.0

    def time(self):
        self.t += 1.5
        return self.t


class ProcessEventsCase(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.load_results = {}
        self.s3_result = True
        owner = self

        class FakeProcessor:
            count = 0

            def __init__(self, global_params):
                FakeProcessor.count += 1
                self.id = FakeProcessor.count
                self.sources = global_params["sources"]
                self.dfdas, self.datetime_start, self.duration = FakeDF(), "T0", 30
                owner.calls.append(("init", self.id))

            @contextlib.contextmanager
            def temporary_event_paths(self, event):
                owner.calls.append(("enter", self.id, event))
                try:
                    yield
                finally:
                    owner.calls.append(("exit", self.id, event))

            def process_time_lapse(self, event):
                owner.calls.append(("time_lapse", self.id, event))

            def delete_event_data(self, event):
                owner.calls.append(("delete", self.id, event))

            def load_event_data(self, event, mode=None):
                owner.calls.append(("load", self.id, event, mode))
                return owner.load_results.get(event, True)

            def run_process_chain(self):
                owner.calls.append(("chain", self.id))

        def s3(**kwargs):
            owner.calls.append(("s3", kwargs))
            return owner.s3_result

        patcher = patched(
            dp, DASProcessor=FakeProcessor, time=Ticker(), tqdm=lambda it, **k: it,
            UTCDateTime=lambda v: f"UTC({v})", get_data_from_S3=s3,
            _setup_logging=lambda verbose=None: owner.calls.append(("setup_logging", verbose)),
            validate_source_channel_ranges=lambda ev, gp: owner.calls.append(("validate_ranges", tuple(ev))),
            _validate_seismic_event_fields=lambda ev, gp: owner.calls.append(("validate_fields", tuple(ev))))
        patcher.start()
        self.addCleanup(patcher.stop)

    def gp(self, sources, verbose=False, station="STA"):
        return dict(sources=sources, exec_params=dict(station=station, verbose=verbose, flag=True, empty=0),
                    station_coordinates={"STA": dict(latitude=1)})

    def run_events(self, events, sources, **kw):
        with LogCapture() as logs:
            result = dp.process_events(events, self.gp(sources, **kw))
        self.logs = logs
        return result

    def names(self):
        return [c[0] for c in self.calls]


class Dispatch(ProcessEventsCase):
    def test_load_then_run_the_chain_and_return_the_processor(self):
        result = self.run_events(["E1"], {"E1": dict(process_chain=CHAIN)})
        self.assertEqual(result.id, 1)
        self.assertEqual([c for c in self.calls if c[0] in ("load", "chain")],
                         [("load", 1, "E1", ""), ("chain", 1)])
        self.assertTrue(self.logs.has("Shape of DAS data (samples x channels): (100, 10)"))

    def test_settings_are_logged_and_checked_before_any_event_is_touched(self):
        self.run_events(["E1"], {"E1": {}}, verbose=True)
        self.assertEqual(self.calls[:3], [("setup_logging", True), ("validate_ranges", ("E1",)), ("validate_fields", ("E1",))])
        self.assertTrue(self.logs.has("flag: True", "DEBUG"))
        self.assertFalse(self.logs.has("empty: 0"), "falsy settings are not listed")

    def test_an_event_without_a_chain_only_warns(self):
        self.run_events(["E1"], {"E1": {}})
        self.assertNotIn("chain", self.names())
        self.assertTrue(self.logs.has("No process chain defined for E1", "WARNING"))

    def test_a_failed_load_is_an_error_and_skips_the_chain(self):
        self.load_results["E1"] = False
        self.run_events(["E1"], {"E1": dict(process_chain=CHAIN)})
        self.assertNotIn("chain", self.names())
        self.assertTrue(self.logs.has("Event processing failed or no data was found for event: E1", "ERROR"))

    def test_the_mode_string_is_passed_to_the_loader(self):
        self.run_events(["E1"], {"E1": dict(mode="seismic", process_chain=CHAIN)})
        self.assertIn(("load", 1, "E1", "seismic"), self.calls)

    def test_modes_that_do_not_load_data_are_not_reported_as_failures(self):
        """time lapse, S3 download and delete never load data; success must not look like an error."""
        for mode, expected in (("time_lapse", "time_lapse"), ("delete_data", "delete"), ("s3_download", "s3")):
            with self.subTest(mode=mode):
                self.calls.clear()
                event = dict(S3_EVENT) if mode == "s3_download" else dict(mode=mode)
                self.run_events(["E1"], {"E1": event})
                self.assertIn(expected, self.names())
                self.assertNotIn("load", self.names())
                self.assertNotIn("chain", self.names())
                self.assertEqual(self.logs.messages("ERROR"), [])
                self.assertTrue(self.logs.has("does not require data loading"))

    def test_each_event_gets_its_own_processor_and_paths(self):
        result = self.run_events(["E1", "E2"], {"E1": dict(process_chain=CHAIN), "E2": {}})
        self.assertEqual(result.id, 2, "the last processor is returned")
        self.assertEqual([c for c in self.calls if c[0] in ("enter", "exit")],
                         [("enter", 1, "E1"), ("exit", 1, "E1"), ("enter", 2, "E2"), ("exit", 2, "E2")])


class SkippedEvents(ProcessEventsCase):
    def test_unknown_events_are_skipped_with_the_valid_ones_listed(self):
        self.run_events(["NOPE", "E1"], {"E1": {}})
        self.assertTrue(self.logs.has("NOPE not in list of defined events", "WARNING"))
        self.assertTrue(self.logs.has("Valid events are:\nE1"))
        self.assertIn(("load", 1, "E1", ""), self.calls)

    def test_nothing_matching_returns_none(self):
        for events in (["NOPE"], []):
            with self.subTest(events=events):
                self.calls.clear()
                self.assertIsNone(self.run_events(events, {"E1": {}}))
                self.assertTrue(self.logs.has("did not match any event in sources.py", "ERROR"))
                self.assertNotIn("init", self.names())

    def test_a_missing_station_is_reported_as_a_key_error(self):
        with self.assertRaises(KeyError):
            self.run_events(["E1"], {"E1": {}}, station="XXX")


class S3Download(ProcessEventsCase):
    def test_arguments_come_from_the_event_and_unsigned_defaults_to_false(self):
        self.run_events(["E1"], {"E1": dict(S3_EVENT)})
        kwargs = [c[1] for c in self.calls if c[0] == "s3"][0]
        self.assertEqual((kwargs["bucket_name"], kwargs["endpoint_url"], kwargs["local_path"]), ("b", "u", "/d"))
        self.assertEqual((kwargs["starttime"], kwargs["endtime"]), ("UTC(a)", "UTC(b)"))
        self.assertIs(kwargs["unsigned"], False)

    def test_unsigned_can_be_switched_on(self):
        """Regression: event_info["unsigned", False] raised KeyError, so S3 mode never ran."""
        self.run_events(["E1"], {"E1": dict(S3_EVENT, unsigned=True)})
        self.assertIs([c[1] for c in self.calls if c[0] == "s3"][0]["unsigned"], True)

    def test_success_and_failure_are_reported_accurately(self):
        self.run_events(["E1"], {"E1": dict(S3_EVENT)})
        self.assertTrue(self.logs.has("S3 download for E1 completed successfully"))
        self.s3_result = False
        self.run_events(["E1"], {"E1": dict(S3_EVENT)})
        self.assertTrue(self.logs.has("S3 download for E1 failed", "ERROR"))


class LogHygiene(ProcessEventsCase):
    def test_no_message_is_logged_twice_in_a_row(self):
        for sources, events in (({"E1": dict(process_chain=CHAIN)}, ["E1"]), ({"E1": {}}, ["E1"]),
                                ({"E1": {}}, ["NOPE"]), ({"E1": dict(S3_EVENT)}, ["E1"])):
            with self.subTest(events=events):
                self.run_events(events, sources)
                messages = self.logs.messages()
                repeated = [a for a, b in zip(messages, messages[1:]) if a == b and a.strip()]
                self.assertEqual(repeated, [])


class ChainRunner(unittest.TestCase):
    def setUp(self):
        self.seen = []
        owner = self

        class Processor(dp.DASProcessor):
            def __init__(self):
                self.event = "EV"
                self.event_info = {}

            def step(self, event=None, suffix="", a=1):
                owner.seen.append(("step", event, suffix, a))

            def other(self, **kwargs):
                owner.seen.append(("other", kwargs))

        self.p = Processor()

    def chain(self, steps, **kw):
        self.p.event_info = {"process_chain": steps}
        with LogCapture() as logs:
            self.p.run_process_chain(**kw)
        return logs

    def test_event_and_suffix_are_injected_and_unknown_parameters_dropped(self):
        self.chain([{"operation": "step", "params": {"a": 5, "zzz": 1}}], suffix="_w1")
        self.assertEqual(self.seen, [("step", "EV", "_w1", 5)])

    def test_an_explicit_event_is_kept_but_suffix_always_comes_from_the_call(self):
        self.chain([{"operation": "step", "params": {"event": "OTHER", "suffix": "_stale"}}], suffix="_w2")
        self.assertEqual(self.seen, [("step", "OTHER", "_w2", 1)])

    def test_steps_that_take_kwargs_receive_everything(self):
        self.chain([{"operation": "other", "params": {"k": 1}}], suffix="_s")
        # event/suffix are injected only into steps that name them as parameters
        self.assertEqual(self.seen, [("other", {"k": 1})])

    def test_unknown_operations_warn_and_the_chain_continues(self):
        logs = self.chain([{"operation": "nope"}, {"operation": "step"}])
        self.assertTrue(logs.has("Method nope not found in DASProcessor", "WARNING"))
        self.assertEqual(len(self.seen), 1)

    def test_the_stored_chain_is_not_modified_so_it_can_run_again(self):
        steps = [{"operation": "step", "params": {"a": 2}}]
        self.chain(steps, suffix="_1")
        self.chain(steps, suffix="_2")
        self.assertEqual(steps, [{"operation": "step", "params": {"a": 2}}])
        self.assertEqual([s[2] for s in self.seen], ["_1", "_2"])

    def test_steps_run_in_order(self):
        self.chain([{"operation": "step", "params": {"a": 1}}, {"operation": "step", "params": {"a": 2}}])
        self.assertEqual([s[3] for s in self.seen], [1, 2])


if __name__ == "__main__":
    unittest.main()
