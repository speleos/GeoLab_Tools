"""dfdas_to_mseed: DataFrame -> Stream conversion, int32 scaling and the three ways of writing."""
import datetime as dt
import os
import tempfile
import unittest

import numpy as np

from _support import LogCapture, package, patched
from fakes import FakeStream, FakeTime, FakeTrace, das_frame

pkg = package()
dp, scaling = pkg.das_processor, pkg.scaling

NETWORK = dict(network="XX", location="00", mseed="D", channel="HSF", station_prefix="DAS")


def utc(seconds):
    return FakeTime(dt.datetime.fromtimestamp(seconds, dt.timezone.utc).replace(tzinfo=None))


class Converter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.calls = []
        owner = self

        class Processor(dp.DASProcessor):
            def __init__(self):
                pass

            def get_current_params(self):
                owner.calls.append(("params",))
                return {"current": True}

            def decimate_st(self):
                owner.calls.append(("decimate", len(self.mseed_stream)))
                return FakeStream(self.mseed_stream[:2])

        self.Processor = Processor
        self.logs = LogCapture()                       # keeps the package's warnings off the test output
        self.logs.__enter__()
        self.addCleanup(self.logs.__exit__)
        patcher = patched(
            dp, Trace=FakeTrace, Stream=FakeStream, UTCDateTime=utc, AttribDict=dict,
            encode_station_name=lambda prefix, code, params: f"{prefix}{code}x",
            get_coordinates=self.get_coordinates, degrade_coordinates=self.degrade,
            station_xml_creation=lambda st, params: self.calls.append(("stationxml", len(st), params)))
        patcher.start()
        self.addCleanup(patcher.stop)

    def get_coordinates(self, channel, params, roi_channel=False):
        self.calls.append(("coords", int(channel)))
        return 10.0 + channel / 1000, -17.0 - channel / 1000, 5.0 + channel

    def degrade(self, lat, lon, precision=None, error_metres=None):
        self.calls.append(("degrade", precision, error_metres))
        return round(lat, 2), round(lon, 2)

    def processor(self, frame, **exec_params):
        p = self.Processor()
        p.exec_params = exec_params
        p.acquisition_params = dict(dx=12.5, sensitivity=3.3)
        p.path_params = dict(MSEED_path=os.path.join(self.tmp.name, "ms"))
        p.trace_header = {"XX": dict(NETWORK)}
        p.network = "XX"
        p.stationxml_params = {}
        p.dfdas_decimation_steps = []
        p.dfdas = frame
        p.mseed_stream = None
        return p

    def convert(self, frame=None, ep=None, **kw):
        frame = das_frame(first_channel=100, step=3) if frame is None else frame
        p = self.processor(frame, **(ep or {}))
        return p, p.dfdas_to_mseed("EV 1", **kw)


class Conversion(Converter):
    def test_one_trace_per_channel_with_the_data_and_header_fields(self):
        frame = das_frame(n_ch=5, first_channel=100, step=3)
        p, stream = self.convert(frame)
        self.assertEqual(len(stream), 5)
        self.assertIs(stream, p.mseed_stream)
        for i, (channel, tr) in enumerate(zip(frame.columns, stream)):
            np.testing.assert_array_equal(tr.data, frame[channel].to_numpy().astype(float))
            self.assertEqual(tr.data.dtype, np.float64)
            self.assertEqual(tr.stats.station, str(int(channel * 12.5)).zfill(5))
            self.assertEqual(tr.stats.distance, int(channel * 12.5))
            self.assertEqual((tr.stats.network, tr.stats.location, tr.stats.mseed, tr.stats.channel),
                             ("XX", "00", "D", "HSF"))
            self.assertAlmostEqual(tr.stats.sampling_rate, 250.0)
            self.assertEqual(tr.stats.coordinates, dict(latitude=10.0 + channel / 1000,
                                                        longitude=-17.0 - channel / 1000, elevation=5.0 + channel))
            self.assertEqual(tr.stats.paz, {"sensitivity": 3.3})
            self.assertEqual(tr.stats.starttime.datetime, dt.datetime(2023, 11, 14, 22, 13, 20))

    def test_integer_dtype_columns_convert_the_same_way(self):
        frame = das_frame(n_ch=3)
        frame[frame.columns[0]] = np.arange(len(frame))              # an int column among floats
        _, stream = self.convert(frame)
        np.testing.assert_array_equal(stream[0].data, np.arange(len(frame), dtype=float))

    def test_no_data_returns_none_with_a_warning(self):
        p = self.processor(None)
        with LogCapture() as logs:
            self.assertIsNone(p.dfdas_to_mseed("EV 1"))
        self.assertTrue(logs.has("No data loaded", "WARNING"))
        self.assertIsNone(p.mseed_stream)

    def test_the_dataframe_decimation_history_survives_the_conversion(self):
        """The new stream is built from decimated data, so the StationXML needs those steps.
        (The real history helper runs here: it used to be missing, and a fake hid that.)"""
        step = dict(factor=5, input_sampling_rate=1000.0)
        p = self.processor(das_frame())
        p.dfdas_decimation_steps = [step]
        old = p.mseed_stream = FakeStream()                       # a stream that was never decimated
        stream = p.dfdas_to_mseed("EV 1")
        self.assertIsNot(stream, old)
        self.assertEqual(p.get_decimation_steps(), [step])

    def test_converting_twice_does_not_touch_the_old_streams_history(self):
        p = self.processor(das_frame())
        first = p.dfdas_to_mseed("EV 1")
        first.decimation_steps = [dict(factor=2, input_sampling_rate=500.0)]
        second = p.dfdas_to_mseed("EV 1")
        self.assertEqual(first.decimation_steps, [dict(factor=2, input_sampling_rate=500.0)])
        self.assertEqual(getattr(second, "decimation_steps", []), [])

    def test_current_params_are_built_once_not_per_channel(self):
        self.convert(das_frame(n_ch=40))
        self.assertEqual(self.calls.count(("params",)), 1)
        self.assertEqual(len([c for c in self.calls if c[0] == "coords"]), 40)

    def test_optional_station_name_encoding_and_coordinate_degrading(self):
        _, stream = self.convert(ep=dict(encode_station_name=True, degrade_coordinates=True, precision=2, error_metres=100))
        tr = stream[0]
        self.assertTrue(tr.stats.station.startswith("DAS") and tr.stats.station.endswith("x"))
        self.assertEqual(tr.stats.decoded_station, str(int(100 * 12.5)).zfill(5))
        self.assertEqual(tr.stats.coordinates["latitude"], round(10.0 + 100 / 1000, 2))
        self.assertIn(("degrade", 2, 100), self.calls)

    def test_decimate_and_stationxml_options(self):
        p, stream = self.convert(decimate=True, stationXML=True)
        self.assertEqual(len(stream), 2)                              # what decimate_st returned
        self.assertIs(p.mseed_stream, stream)
        self.assertIn(("decimate", 5), self.calls)
        self.assertIn(("stationxml", 2, {"current": True}), self.calls)


class Int32Output(Converter):
    def test_data_are_scaled_rounded_and_stored_as_int32(self):
        frame = das_frame(n_ch=3, amplitude=1e-9)
        converted = 0
        for resolution, scale in scaling.INT32_SCALES.items():
            with self.subTest(resolution=resolution):
                try:
                    _, stream = self.convert(frame, dType="int", int_resolution=resolution)
                except OverflowError:
                    continue                                   # a scale too large for this data
                converted += 1
                for channel, tr in zip(frame.columns, stream):
                    expected = np.rint(frame[channel].to_numpy().astype(float) * scale).astype(np.int32)
                    np.testing.assert_array_equal(tr.data, expected)
                    self.assertEqual(tr.data.dtype, np.int32)
        self.assertGreaterEqual(converted, 2, "the test data should fit at least two resolutions")

    def test_resolution_is_recorded_for_the_stationxml_and_cleared_for_float_output(self):
        p = self.processor(das_frame())
        p.dfdas_to_mseed("EV 1", dType="int", int_resolution="nanostrain")
        self.assertEqual(p.stationxml_params["int32_resolution"], "nanostrain")
        p.dfdas_to_mseed("EV 1")
        self.assertNotIn("int32_resolution", p.stationxml_params)

    def test_unknown_resolution_is_rejected_before_anything_is_built(self):
        p = self.processor(das_frame())
        sentinel = p.mseed_stream = "previous stream"
        with self.assertRaises(ValueError):
            p.dfdas_to_mseed("EV 1", dType="int", int_resolution="furlongs")
        self.assertEqual(p.mseed_stream, sentinel)

    def test_data_that_would_overflow_or_is_not_finite_is_rejected(self):
        with self.assertRaises(OverflowError):
            self.convert(das_frame(amplitude=1.0), dType="int", int_resolution="nanostrain")
        bad = das_frame()
        bad.iloc[3, 1] = np.nan
        with self.assertRaises(ValueError):
            self.convert(bad, dType="int", int_resolution="nanostrain")


class Writing(Converter):
    def files_under(self, root):
        return sorted(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")
                      for d, _, fs in os.walk(root) for f in fs)

    def test_in_memory_only_by_default(self):
        p, stream = self.convert()
        self.assertEqual(stream.written, [])
        self.assertFalse(os.path.exists(p.path_params["MSEED_path"]))

    def test_whole_stream_in_one_file(self):
        p, stream = self.convert(write=True)
        path, kwargs = stream.written[0]
        self.assertEqual(os.path.basename(path), "EV 1_250.0Hz.mseed")        # event and sample rate
        self.assertEqual(kwargs, {"format": "MSEED"})
        _, stream = self.convert(write="stream", filename="mine.mseed")
        self.assertEqual(os.path.basename(stream.written[0][0]), "mine.mseed")

    def test_one_file_per_channel_in_a_folder_per_day(self):
        p, stream = self.convert(write="channels")
        paths = [t.written[0][0] for t in stream]
        self.assertEqual(len(paths), 5)
        folder = os.path.dirname(paths[0])
        self.assertEqual(os.path.basename(folder), "2023.318")                # year.day-of-year
        self.assertTrue(os.path.isdir(folder))
        self.assertRegex(os.path.basename(paths[0]), r"^XX\.\d{5}\.00\.HSF\.D\.20231114T221320\.mseed$")
        self.assertEqual(stream[0].written[0][1], {"format": "MSEED", "reclen": 512})

    def test_julian_date_names_and_int32_folder(self):
        _, stream = self.convert(ep=dict(julian_date=True), write="channels")
        self.assertTrue(os.path.basename(stream[0].written[0][0]).endswith(".2023.318.mseed"))
        p, stream = self.convert(write="channels", dType="int", int_resolution="nanostrain")
        folder = os.path.dirname(stream[0].written[0][0])
        self.assertEqual(os.path.relpath(folder, p.path_params["MSEED_path"]).replace(os.sep, "/"), "int32/2023.318_int")

    def test_a_missing_folder_is_created_and_one_that_cannot_be_stops_the_step(self):
        frame = das_frame(first_channel=100, step=3)
        for write in (True, "channels"):
            with self.subTest(write=write):
                p = self.processor(frame)
                p.path_params["MSEED_path"] = os.path.join(self.tmp.name, f"new_{write}", "deeper")
                with LogCapture() as logs:
                    p.dfdas_to_mseed("EV 1", write=write)
                self.assertTrue(os.path.isdir(p.path_params["MSEED_path"]))
                self.assertTrue(logs.has("Created the MiniSEED folder", "INFO"))
        blocker = os.path.join(self.tmp.name, "a_file")
        open(blocker, "w").close()
        p = self.processor(frame)
        p.path_params["MSEED_path"] = os.path.join(blocker, "ms")           # under a file: cannot exist
        with self.assertRaisesRegex(OSError, "Cannot create the MiniSEED folder"):
            p.dfdas_to_mseed("EV 1", write="channels")
        self.assertIsNone(p.mseed_stream, "stopped before the conversion")
        p.path_params["MSEED_path"] = None
        with self.assertRaisesRegex(ValueError, "MSEED_path"):
            p.dfdas_to_mseed("EV 1", write=True)
        p.dfdas_to_mseed("EV 1")                                           # in memory: no folder needed

    def test_an_unrecognised_write_value_writes_nothing(self):
        p, stream = self.convert(write="bogus")
        self.assertEqual(stream.written, [])
        self.assertTrue(all(t.written == [] for t in stream))


if __name__ == "__main__":
    unittest.main()
