"""Noise spectral density: the calculation, NSD files, channel-range sets and plots."""
import glob
import os
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _support import LogCapture, package  # noqa: E402
from fakes import das_frame  # noqa: E402

pkg = package()
dp = pkg.das_processor
nsd = pkg.nsd


class ComputeNsd(unittest.TestCase):
    def test_white_noise_has_the_expected_level(self):
        # white noise of std s sampled at fs has a one-sided PSD of 2 s^2 / fs
        rng = np.random.default_rng(1)
        fs, sigma = 100.0, 3.0
        data = rng.normal(0, sigma, (60000, 6))
        table = nsd.compute_nsd(data, fs, segment_s=10)
        self.assertEqual(list(table.columns), ["median", "mean", "p10", "p90"])
        self.assertAlmostEqual(table.index[1], 0.1)                     # 1 / segment_s
        self.assertAlmostEqual(table.index[-1], 50.0)
        band = table.loc[1:40]
        np.testing.assert_allclose(band["median"].mean(), sigma * np.sqrt(2 / fs), rtol=0.03)
        self.assertTrue((band["p10"] <= band["median"]).all() and (band["median"] <= band["p90"]).all())

    def test_a_tone_shows_up_at_its_frequency(self):
        fs = 200.0
        t = np.arange(20000) / fs
        data = np.column_stack([np.sin(2 * np.pi * 12.5 * t)] * 3) + 1e-3 * np.random.default_rng(0).normal(size=(20000, 3))
        table = nsd.compute_nsd(data, fs, segment_s=4)
        self.assertAlmostEqual(table["median"].idxmax(), 12.5)

    def test_more_channels_than_a_chunk_and_bad_arguments(self):
        data = np.random.default_rng(2).normal(size=(400, 300))
        table = nsd.compute_nsd(data, 50.0, segment_s=2, percentiles=(5, 95))
        self.assertIn("p95", table.columns)
        with self.assertRaisesRegex(ValueError, "overlap"):
            nsd.compute_nsd(data, 50.0, overlap=1.0)
        with self.assertRaisesRegex(ValueError, "2-D"):
            nsd.compute_nsd(data[:, 0], 50.0)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_round_trip_with_metadata(self):
        table = nsd.compute_nsd(np.random.default_rng(3).normal(size=(1000, 4)), 100.0, segment_s=2)
        path = nsd.write_nsd(os.path.join(self.tmp.name, "a", "x.csv"), table,
                             {"label": "set 1-2", "nsd_unit": "rad/sqrt(Hz)"})
        back, meta = nsd.read_nsd(path)
        np.testing.assert_allclose(back.to_numpy(), table.to_numpy(), rtol=1e-7)
        np.testing.assert_allclose(back.index, table.index)
        self.assertEqual(meta, {"label": "set 1-2", "nsd_unit": "rad/sqrt(Hz)"})
        self.assertEqual(back.attrs, meta)
        table.attrs.update(label="from attrs")
        _, meta = nsd.read_nsd(nsd.write_nsd(os.path.join(self.tmp.name, "y.csv"), table))
        self.assertEqual(meta, {"label": "from attrs"})

    def test_globs_expand_in_order_without_duplicates(self):
        for name in ("b.csv", "a.csv", "c.txt"):
            open(os.path.join(self.tmp.name, name), "w").close()
        d = self.tmp.name
        self.assertEqual(nsd.expand_nsd_files([os.path.join(d, "c.txt"), os.path.join(d, "*.csv"),
                                               os.path.join(d, "a.csv")]),
                         [os.path.join(d, n) for n in ("c.txt", "a.csv", "b.csv")])


class CalculateAndPlot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")

    def processor(self, frame, **attrs):
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(dict(
            exec_params={}, event_info={"channel_ranges": "two"}, event="EV 1",
            filename_suffix="", roi_step=1, nsd_files=[], nsd_tables=[], dfdas=frame,
            path_params={"nsd_path": os.path.join(self.tmp.name, "NSD"),
                         "figures_path": os.path.join(self.tmp.name, "FIG")},
            channel_ranges={"two": {"channel_min": [100, 120], "channel_max": [109, 139],
                                    "channel_step": [1, 4]},
                            "none": {"channel_min": [0], "channel_max": [50], "channel_step": [1]}}))
        p.__dict__.update(attrs)
        return p

    @staticmethod
    def frame():
        frame = das_frame(n_ch=40, n_s=2500, dt_s=0.01, first_channel=100)
        frame[list(range(120, 140))] *= 10.0                 # the second set is noisier
        frame.meta["unit"] = "rad/(s m)"
        return frame

    def test_each_triplet_of_the_channel_range_is_a_file(self):
        p = self.processor(self.frame())
        files = p.calculate_nsd(segment_s=5)
        d = os.path.join(self.tmp.name, "NSD")
        self.assertEqual(files, [os.path.join(d, "EV_1_NSD_two_100-109.csv"),
                                 os.path.join(d, "EV_1_NSD_two_120-139.csv")])
        self.assertEqual(p.nsd_files, files)
        (t1, m1), (t2, m2) = (nsd.read_nsd(f) for f in files)
        self.assertEqual(m1["channels"], "10 (100-109)")
        self.assertEqual(m2["channels"], "5 (120-136)")       # every 4th channel
        self.assertEqual((m1["label"], m1["nsd_unit"], m1["frequency_resolution_hz"]),
                         ("two 100-109", "rad/(s m)/sqrt(Hz)", "0.2"))
        ratio = (t2["median"] / t1["median"]).iloc[1:].median()
        self.assertAlmostEqual(ratio, 10.0, delta=1.0)

    def test_named_range_suffix_nan_channels_and_empty_sets(self):
        frame = self.frame()
        frame.iloc[3, 2] = np.nan                              # channel 102
        p = self.processor(frame, filename_suffix="_20260101_0000")
        with LogCapture() as logs:
            files = p.calculate_nsd(channel_range="two", segment_s=100)
        self.assertTrue(files[0].endswith("EV_1_20260101_0000_NSD_two_100-109.csv"))
        self.assertTrue(logs.has("1 channels with NaN or inf samples left out (e.g. 102)", "WARNING"))
        self.assertTrue(logs.has("longer than the data", "WARNING"))
        self.assertEqual(nsd.read_nsd(files[0])[1]["channels"], "9 (100-109)")
        with LogCapture() as logs:
            self.assertEqual(p.calculate_nsd(channel_range="none"), [])
        self.assertTrue(logs.has("no loaded channels in this range", "WARNING"))
        with self.assertRaisesRegex(ValueError, "'nope' is not in channel_ranges"):
            p.calculate_nsd(channel_range="nope")
        p.dfdas = None
        with LogCapture():
            self.assertEqual(p.calculate_nsd(), [])

    def test_plot_draws_one_colour_per_file_and_saves(self):
        p = self.processor(self.frame())
        p.calculate_nsd(segment_s=5)
        other = self.processor(self.frame(), event="EV 2").calculate_nsd(segment_s=5)[:1]
        fig = p.plot_nsd(p.nsd_files + other, show=False)
        ax = fig.axes[0]
        lines = ax.get_lines()
        self.assertEqual([ln.get_label() for ln in lines], ["two 100-109", "two 120-139", "two 100-109"])
        self.assertEqual(len({ln.get_color() for ln in lines}), 3)
        self.assertEqual(len(ax.collections), 3)              # percentile bands
        self.assertEqual((ax.get_xscale(), ax.get_yscale()), ("log", "log"))
        self.assertIn("rad/(s m)/sqrt(Hz)", ax.get_ylabel())
        self.assertEqual(ax.get_title(), "")                   # two events: no default title
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*"))),
                         ["EV_1_NSD.pdf", "EV_1_NSD.png"])

    def test_tables_without_files(self):
        p = self.processor(self.frame())
        tables = p.calculate_nsd(segment_s=5, write=False)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "NSD")))
        self.assertEqual(p.nsd_files, [])
        self.assertEqual(len(tables), 2)
        self.assertIs(tables[0], p.nsd_tables[0])
        self.assertEqual((tables[0].attrs["label"], tables[0].attrs["channels"]), ("two 100-109", "10 (100-109)"))
        fig = p.plot_nsd(tables, show=False)                     # the returned tables
        self.assertEqual([ln.get_label() for ln in fig.axes[0].get_lines()], ["two 100-109", "two 120-139"])
        self.assertIn("rad/(s m)/sqrt(Hz)", fig.axes[0].get_ylabel())
        self.assertEqual(fig.axes[0].get_title(), "EV 1")
        fig = p.plot_nsd(show=False)                             # default: the last tables
        self.assertEqual(len(fig.axes[0].get_lines()), 2)

    def test_files_tables_and_pairs_mix(self):
        p = self.processor(self.frame())
        files = p.calculate_nsd(segment_s=5)
        bare = nsd.compute_nsd(self.frame().to_numpy(), 100.0, segment_s=5)
        fig = nsd.plot_nsd([files[0], p.nsd_tables[1], bare, (bare, {"label": "pair"})], show=False)
        self.assertEqual([ln.get_label() for ln in fig.axes[0].get_lines()],
                         ["two 100-109", "two 120-139", "NSD 3", "pair"])
        self.assertEqual(len({ln.get_color() for ln in fig.axes[0].get_lines()}), 4)
        self.assertEqual(fig.axes[0].get_lines()[2].get_xdata()[-1], 50.0)   # no fs: Nyquist kept
        self.assertLess(fig.axes[0].get_lines()[0].get_xdata()[-1], 50.0)
        fig = nsd.plot_nsd(bare, show=False)                     # a single table
        self.assertEqual(len(fig.axes[0].get_lines()), 1)
        with self.assertRaisesRegex(ValueError, "'median' column"):
            nsd.plot_nsd(bare.drop(columns="median"), show=False)

    def test_plot_defaults_globs_labels_and_errors(self):
        p = self.processor(self.frame())
        p.calculate_nsd(segment_s=5)
        fig = p.plot_nsd(show=False, band=False, statistic="mean")
        self.assertEqual(fig.axes[0].get_title(), "EV 1")
        self.assertEqual(len(fig.axes[0].collections), 0)
        fig = nsd.plot_nsd(os.path.join(self.tmp.name, "NSD", "*.csv"), labels=["A", "B"], show=False)
        self.assertEqual([ln.get_label() for ln in fig.axes[0].get_lines()], ["A", "B"])
        with self.assertRaisesRegex(ValueError, "1 labels for 2 NSDs"):
            nsd.plot_nsd(p.nsd_files, labels=["A"], show=False)
        with self.assertRaisesRegex(ValueError, "statistic"):
            nsd.plot_nsd(p.nsd_files, statistic="max", show=False)
        p.nsd_files, p.nsd_tables = [], []
        with LogCapture():
            self.assertIsNone(p.plot_nsd(show=False))


if __name__ == "__main__":
    unittest.main()
