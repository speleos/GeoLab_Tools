"""Seismic Unix and SEG-Y output: the header layouts, round trips, and dfdas_to_su's
header words."""
import datetime as dt
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from _support import LogCapture, package, patched
from fakes import FakeUTC, das_frame

pkg = package()
dp = pkg.das_processor
from importlib import import_module  # noqa: E402

su = import_module(f"{pkg.name}.su")

# 0-based byte offsets from SU's segy.h
OFFSETS = dict(tracl=0, fldr=8, tracf=12, cdp=20, trid=28, offset=36, gelev=40, sdepth=48,
               scalel=68, scalco=70, sx=72, sy=76, gx=80, gy=84, counit=88, delrt=108, ns=114,
               dt=116, year=156, day=158, hour=160, minute=162, sec=164, timbas=166,
               d1=180, f1=184, d2=188, f2=192, ntr=204, mark=208)


class Format(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_the_header_words_sit_where_segy_h_puts_them(self):
        dtype = su.header_dtype()
        self.assertEqual(dtype.itemsize, 240)
        for name, offset in OFFSETS.items():
            self.assertEqual(dtype.fields[name][1], offset, name)

    def test_both_byte_orders_round_trip_and_are_detected(self):
        data = np.arange(12, dtype="f4").reshape(4, 3)
        for order, fmt in (("<", "<i4"), (">", ">i4")):
            with self.subTest(order=order):
                path = os.path.join(self.tmp.name, f"x{order == '>'}.su")
                su.write_su(path, data, {"offset": [0, 10, 20], "dt": 4000}, byte_order=order)
                raw = open(path, "rb").read()
                self.assertEqual(len(raw), 3 * (240 + 4 * 4))
                self.assertEqual(int(np.frombuffer(raw[292:296], fmt)[0]), 10)   # trace 2 starts at 256; offset word +36
                headers, back = su.read_su(path)
                np.testing.assert_array_equal(back, data)
                self.assertEqual(list(headers["offset"]), [0, 10, 20])
                self.assertEqual((headers["ns"][0], headers["dt"][0]), (4, 4000))

    def test_too_many_samples_or_unknown_words_are_refused(self):
        with self.assertRaisesRegex(ValueError, "at most 65535"):
            su.write_su(os.path.join(self.tmp.name, "a.su"), np.zeros((70000, 1), "f4"), {})
        with self.assertRaisesRegex(ValueError, "unknown SU header word 'ofset'"):
            su.write_su(os.path.join(self.tmp.name, "a.su"), np.zeros((5, 1), "f4"), {"ofset": 1})


class SegyFormat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_binary_header_words_sit_at_the_rev1_offsets(self):
        dtype = su.binary_header_dtype()
        self.assertEqual(dtype.itemsize, 400)
        for name, offset in dict(hdt=16, hns=20, format=24, mfeet=54, rev=300, fixed=302).items():
            self.assertEqual(dtype.fields[name][1], offset, name)

    def test_file_layout_is_text_binary_then_big_endian_traces(self):
        data = np.arange(12, dtype="f4").reshape(4, 3)
        path = os.path.join(self.tmp.name, "a", "x.sgy")
        su.write_segy(path, data, {"offset": [0, 10, 20], "dt": 4000, "d2": 5.0, "ntr": 3},
                      text=["HELLO", "x" * 100])
        raw = open(path, "rb").read()
        self.assertEqual(len(raw), 3600 + 3 * (240 + 4 * 4))
        text = raw[:3200].decode("cp037")
        self.assertEqual(text[:80].rstrip(), "C 1 HELLO")
        self.assertEqual(len(text[80:160].rstrip()), 80)                # long lines are cut
        self.assertEqual(text[3120:3200].rstrip(), "C40 END TEXTUAL HEADER")
        self.assertEqual(int(np.frombuffer(raw[3216:3218], ">u2")[0]), 4000)   # sample interval
        self.assertEqual(int(np.frombuffer(raw[3220:3222], ">u2")[0]), 4)      # samples per trace
        self.assertEqual(int(np.frombuffer(raw[3224:3226], ">i2")[0]), 5)      # IEEE float
        self.assertEqual(int(np.frombuffer(raw[3600 + 256 + 36:3600 + 256 + 40], ">i4")[0]), 10)
        text, binary, headers, back = su.read_segy(path)
        np.testing.assert_array_equal(back, data)
        self.assertEqual(list(headers["offset"]), [0, 10, 20])
        self.assertEqual((headers["d2"][0], headers["ntr"][0]), (0.0, 0))      # SU-only words left out
        self.assertEqual(int(binary["rev"]), 0x0100)


class DfdasToSu(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patched(dp, UTCDateTime=FakeUTC)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.logs = LogCapture()
        self.logs.__enter__()
        self.addCleanup(self.logs.__exit__)
        pd.DataFrame({"CHANNEL": [100, 101, 102], "LATITUDE": [32.5, 32.51, 32.52],
                      "LONGITUDE": [-16.9, -16.91, -16.92], "ALTITUDE": [-100.4, -150.6, -200.0],
                      "AZIMUTH": [0, 0, 0], "DIP": [0, 0, 0]}).to_csv(os.path.join(self.tmp.name, "c.csv"),
                                                                       index=False)
        pkg.coords.clear_coords_cache()
        self.addCleanup(pkg.coords.clear_coords_cache)

    def processor(self, frame=None, **attrs):
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(dict(
            exec_params={}, sources={}, event_info={}, event="EV 1", filename_suffix="",
            path_params={"SGY_path": os.path.join(self.tmp.name, "SGY"),
                         "coords_path": self.tmp.name, "coords_DAS": "c.csv"},
            dfdas=frame if frame is not None else self.frame()))
        p.__dict__.update(attrs)
        return p

    @staticmethod
    def frame(first_channel=100, n_ch=4, step=1):
        frame = das_frame(n_ch=n_ch, n_s=50, dt_s=0.004, dx=12.5, first_channel=first_channel, step=step)
        start = dt.datetime(2026, 4, 13, 8, 30, 5, 123456, tzinfo=dt.timezone.utc)
        frame.meta["time"] = start.timestamp()
        return frame

    def test_the_file_holds_the_data_and_the_cable_distance(self):
        p = self.processor()
        path = p.dfdas_to_su()
        self.assertEqual(path, os.path.join(self.tmp.name, "SGY", "EV_1.su"))
        h, data = su.read_su(path)
        np.testing.assert_array_equal(data, p.dfdas.to_numpy().astype("f4"))
        self.assertEqual(list(h["offset"]), [1250, 1262, 1275, 1288])     # channel x 12.5 m, rounded
        self.assertEqual(list(h["tracf"]), [100, 101, 102, 103])
        self.assertEqual(list(h["cdp"]), [100, 101, 102, 103])
        self.assertEqual(list(h["tracl"]), [1, 2, 3, 4])
        self.assertEqual((h["f2"][0], h["d2"][0]), (1250.0, 12.5))
        self.assertEqual((h["ntr"][0], h["trid"][0], h["fldr"][0]), (4, 1, 1))

    def test_time_words(self):
        h, _ = su.read_su(self.processor().dfdas_to_su())
        self.assertEqual((h["ns"][0], h["dt"][0]), (50, 4000))
        self.assertAlmostEqual(float(h["d1"][0]), 0.004, places=7)
        self.assertEqual([int(h[k][0]) for k in ("year", "day", "hour", "minute", "sec", "timbas")],
                         [2026, 103, 8, 30, 5, 4])
        self.assertEqual(h["delrt"][0], 123)                               # the milliseconds
        self.assertAlmostEqual(float(h["f1"][0]), 0.123, places=6)

    def test_receiver_coordinates_in_hundredths_of_arc_seconds(self):
        h, _ = su.read_su(self.processor().dfdas_to_su())
        self.assertEqual((h["counit"][0], h["scalco"][0], h["scalel"][0]), (2, -100, 1))
        self.assertEqual(list(h["gy"][:3]), [round(32.5 * 360000), round(32.51 * 360000), round(32.52 * 360000)])
        self.assertEqual(list(h["gx"][:3]), [round(-16.9 * 360000), round(-16.91 * 360000), round(-16.92 * 360000)])
        self.assertEqual(list(h["gelev"][:3]), [-100, -151, -200])
        self.assertEqual((h["gx"][3], h["gy"][3], h["gelev"][3]), (0, 0, 0))   # channel 103 is not in the CSV
        self.assertTrue(self.logs.has("No coordinates for 1 of 4 channels (e.g. 103)", "WARNING"))

    def test_a_missing_coordinates_file_leaves_zeros(self):
        p = self.processor()
        p.path_params["coords_DAS"] = "missing.csv"
        h, _ = su.read_su(p.dfdas_to_su())
        self.assertEqual(set(h["gx"]) | set(h["gy"]), {0})
        h, _ = su.read_su(p.dfdas_to_su(coordinates=False))
        self.assertEqual(set(h["gx"]), {0})

    def test_an_earthquake_fills_the_source_words(self):
        eq = dict(latitude=31.51, longitude=-16.21, depth=10.0, magnitude=2.7)
        h, _ = su.read_su(self.processor(event_info={"earthquake": eq}).dfdas_to_su())
        self.assertEqual((h["sx"][0], h["sy"][0], h["sdepth"][0]),
                         (round(-16.21 * 360000), round(31.51 * 360000), 10000))
        h, _ = su.read_su(self.processor().dfdas_to_su())
        self.assertEqual((h["sx"][0], h["sdepth"][0]), (0, 0))

    def test_uneven_channels_have_no_d2(self):
        frame = self.frame()
        frame = frame[[100, 101, 103]]
        frame.meta = self.frame().meta
        h, _ = su.read_su(self.processor(frame).dfdas_to_su())
        self.assertEqual(h["d2"][0], 0.0)
        self.assertEqual(list(h["offset"]), [1250, 1262, 1288])

    def test_names_suffix_byte_order_and_record_number(self):
        p = self.processor(filename_suffix="_20260413_0830")
        path = p.dfdas_to_su(byte_order=">", fldr=7)
        self.assertTrue(path.endswith("EV_1_20260413_0830.su"))
        h, _ = su.read_su(path)
        self.assertEqual(h.dtype["offset"].byteorder, ">")
        self.assertEqual((h["fldr"][0], h["ep"][0]), (7, 7))
        own = os.path.join(self.tmp.name, "out", "mine.su")
        self.assertEqual(p.dfdas_to_su(filename=own, suffix=""), own)

    def test_a_long_sample_interval_goes_to_d1(self):
        frame = self.frame()
        frame.meta["dt"] = 0.1                              # 100000 us does not fit 16 bits
        h, _ = su.read_su(self.processor(frame).dfdas_to_su())
        self.assertEqual(h["dt"][0], 0)
        self.assertAlmostEqual(float(h["d1"][0]), 0.1, places=7)
        self.assertTrue(self.logs.has("does not fit the dt header word", "WARNING"))

    def test_segy_option(self):
        eq = dict(latitude=31.51, longitude=-16.21, depth=10.0, magnitude=2.7)
        p = self.processor(event_info={"earthquake": eq})
        path = p.dfdas_to_su(segy=True)
        self.assertEqual(path, os.path.join(self.tmp.name, "SGY", "EV_1.sgy"))
        text, binary, h, data = su.read_segy(path)
        np.testing.assert_array_equal(data, p.dfdas.to_numpy().astype("f4"))
        self.assertEqual((int(binary["hdt"]), int(binary["hns"])), (4000, 50))
        self.assertEqual(list(h["offset"]), [1250, 1262, 1275, 1288])
        self.assertEqual(list(h["tracf"]), [100, 101, 102, 103])
        self.assertEqual((h["delrt"][0], h["sdepth"][0], h["counit"][0]), (123, 10000, 2))
        self.assertEqual((h["f2"][0], h["d2"][0], h["ntr"][0]), (0.0, 0.0, 0))
        self.assertIn("EVENT: EV 1", text)
        self.assertIn("CABLE DISTANCE: 1250.0-1287.5 M EVERY 12.5 M", text)
        self.assertIn("DEPTH 10 KM M2.7", text)
        with self.assertRaisesRegex(ValueError, "big-endian"):
            p.dfdas_to_su(segy=True, byte_order="<")

    def test_without_data_nothing_is_written(self):
        p = self.processor()
        p.dfdas = None
        self.assertIsNone(p.dfdas_to_su())
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "SGY")))


if __name__ == "__main__":
    unittest.main()
