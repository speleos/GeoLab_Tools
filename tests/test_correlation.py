"""Correlation with an external signal (time alignment, lags, polarity, inputs, files,
plot), autocorrelations, and cross-correlation against a reference channel."""
import glob
import os
import tempfile
import unittest
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.signal as sps  # noqa: E402

from _support import LogCapture, package  # noqa: E402
from fakes import das_frame  # noqa: E402

pkg = package()
dp = pkg.das_processor
corr = pkg.correlation

T0 = pd.Timestamp("2026-01-01").timestamp()          # das_frame starts here (naive = UTC)


def band_noise(n, fs, seed, lo=1.0, hi=10.0):
    sos = sps.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, np.random.default_rng(seed).normal(size=n))


class Fixture:
    """External record at 400 Hz from T0 - 5 s; DAS at 100 Hz from T0 for 60 s.
    Channel 105 = external delayed 0.3 s; 103 = -0.8 x external delayed 0.1 s."""
    fs_ext, fs_das = 400.0, 100.0

    def __init__(self):
        self.t_ext = T0 - 5 + np.arange(int(80 * self.fs_ext)) / self.fs_ext
        self.ext = band_noise(self.t_ext.size, self.fs_ext, 1)
        self.frame = das_frame(n_ch=12, n_s=6000, dt_s=0.01, dx=10.0, first_channel=100, amplitude=0.05)
        t_das = T0 + np.arange(6000) / self.fs_das
        self.frame[105] = self.frame[105].to_numpy() + np.interp(t_das - 0.3, self.t_ext, self.ext)
        self.frame[103] = self.frame[103].to_numpy() - 0.8 * np.interp(t_das - 0.1, self.t_ext, self.ext)

    def trace(self):
        return SimpleNamespace(data=self.ext.copy(), id="XX.HYD..HDH",
                               stats=SimpleNamespace(sampling_rate=self.fs_ext, starttime=T0 - 5))


class Helpers(unittest.TestCase):
    def test_times(self):
        self.assertEqual(corr.to_seconds(12.5), 12.5)
        self.assertEqual(corr.to_seconds("2026-01-01T00:00:01"), T0 + 1)
        self.assertEqual(corr.to_seconds(SimpleNamespace(timestamp=T0)), T0)
        idx = pd.date_range("2026-01-01", periods=3, freq="10ms", tz="UTC")
        np.testing.assert_allclose(corr.index_seconds(idx), T0 + np.array([0, 0.01, 0.02]))

    def test_inputs(self):
        s = pd.Series([1.0, 2, 3], index=pd.date_range("2026-01-01", periods=3, freq="500ms"))
        t, x, fs = corr.external_series(s)
        self.assertEqual((t[0], fs, list(x)), (T0, 2.0, [1, 2, 3]))
        t, x, fs = corr.external_series(np.zeros(4), fs=10, starttime="2026-01-01")
        self.assertAlmostEqual(t[-1], T0 + 0.3)
        with self.assertRaisesRegex(ValueError, "fs and starttime"):
            corr.external_series(np.zeros(4))
        with self.assertRaisesRegex(ValueError, "not regularly sampled"):
            corr.external_series(pd.Series([1.0, 2, 3], index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04"])))

    def test_xcorr_lag_sign(self):
        x = band_noise(4000, 100.0, 3)
        lags, cc = corr.xcorr(np.roll(x, 25)[:, None], x, 100.0, 1.0)     # DAS 0.25 s later
        self.assertAlmostEqual(lags[np.argmax(cc[:, 0])], 0.25)
        self.assertGreater(cc.max(), 0.95)


class CorrelateExternal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")
        self.fx = Fixture()

    def processor(self):
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event_info={}, event="EV 1", filename_suffix="",
                          external_correlation=None, dfdas=self.fx.frame,
                          path_params={"correlation_path": os.path.join(self.tmp.name, "CORR"),
                                       "figures_path": os.path.join(self.tmp.name, "FIG")})
        return p

    def test_best_channel_lag_and_resampling(self):
        p = self.processor()
        r = p.correlate_external(self.fx.trace(), channel=104, n_neighbours=3, max_lag_s=1)
        self.assertIs(r, p.external_correlation)
        self.assertEqual(r.best_channel, 105)
        self.assertGreater(r.correlation, 0.9)
        self.assertAlmostEqual(r.lag_s, 0.3, places=2)
        self.assertEqual(list(r.table.index), list(range(101, 108)))
        self.assertLess(r.table.loc[103, "correlation"], -0.8)            # inverted polarity
        self.assertAlmostEqual(r.table.loc[103, "lag_s"], 0.1, places=2)
        self.assertLess(abs(r.table.loc[101, "correlation"]), 0.2)
        self.assertEqual(r.table.loc[105, "distance_m"], 1050.0)
        self.assertEqual(r.meta["fs_hz"], "100")                         # the lower rate
        self.assertTrue(r.meta["start"].startswith("2026-01-01T00:00:00"))
        self.assertAlmostEqual(r.times[1] - r.times[0], 0.01, places=6)

    def test_signed_ranking_band_and_short_lag_window(self):
        p = self.processor()
        r = p.correlate_external(self.fx.trace(), channel=103, n_neighbours=0, absolute=False,
                                 max_lag_s=1, write=False)
        self.assertEqual(r.best_channel, 103)
        self.assertGreater(r.correlation, 0)                             # largest positive value
        r = p.correlate_external(self.fx.trace(), channel=105, max_lag_s=0.1, freqmin=2, freqmax=8,
                                 write=False)
        self.assertLessEqual(abs(r.lag_s), 0.1)                          # true lag 0.3 s is outside
        self.assertEqual(r.meta["band"], "2-8 Hz")
        self.assertNotIn("file", r.meta)

    def test_series_and_array_inputs_agree(self):
        p = self.processor()
        idx = pd.to_datetime(self.fx.t_ext, unit="s")
        a = p.correlate_external(pd.Series(self.fx.ext, index=idx, name="tide"), channel=105, write=False)
        b = p.correlate_external(self.fx.ext, channel=105, fs=400, starttime=T0 - 5, write=False)
        self.assertAlmostEqual(a.correlation, b.correlation, places=6)
        self.assertEqual(a.meta["external"], "tide")
        self.assertEqual(b.meta["external"], "external")

    def test_file_nearest_channel_and_errors(self):
        p = self.processor()
        with LogCapture() as logs:
            r = p.correlate_external(self.fx.trace(), channel=105.4, n_neighbours=1)
        self.assertTrue(logs.has("Channel 105.4 is not loaded: using the nearest, 105", "WARNING"))
        self.assertEqual(r.meta["file"], os.path.join(self.tmp.name, "CORR", "EV_1_xcorr_XX.HYD..HDH_ch105.csv"))
        back = corr.read_table(r.meta["file"])
        self.assertEqual(list(back.index), [104, 105, 106])
        self.assertEqual(back.attrs["best_channel"], "105")
        late = self.fx.trace()
        late.stats.starttime = T0 + 3600
        with self.assertRaisesRegex(ValueError, "do not overlap"):
            p.correlate_external(late, channel=105)
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.correlate_external(self.fx.trace(), channel=105))

    def test_plot(self):
        p = self.processor()
        p.correlate_external(self.fx.trace(), channel=104, n_neighbours=3)
        fig = p.plot_external_correlation(show=False)
        self.assertEqual(len(fig.axes), 3)
        self.assertIn("best channel 105", fig._suptitle.get_text())
        self.assertEqual(fig.axes[0].get_xlabel(), "Cable distance (m)")
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*"))),
                         ["EV_1_xcorr_104.pdf", "EV_1_xcorr_104.png"])
        p.external_correlation = None
        with LogCapture():
            self.assertIsNone(p.plot_external_correlation(show=False))


class Autocorrelation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")

    def test_known_shapes(self):
        fs = 100.0
        t = np.arange(6000) / fs
        tone = np.sin(2 * np.pi * 2 * t)                          # period 0.5 s
        noise = np.random.default_rng(4).normal(size=6000)
        echo = noise + 0.5 * np.roll(noise, 100)                  # echo after 1 s
        lags, acf = corr.autocorrelation(np.column_stack([tone, noise, echo, np.zeros(6000)]), fs, 1.5)
        self.assertEqual((lags[0], lags[-1], acf.shape), (0.0, 1.5, (151, 4)))
        np.testing.assert_allclose(acf[0, :3], 1.0)
        self.assertGreater(acf[50, 0], 0.98)                       # one period
        self.assertLess(acf[25, 0], -0.98)                         # half a period
        self.assertLess(np.abs(acf[5:, 1]).max(), 0.1)             # white noise
        self.assertAlmostEqual(acf[100, 2], 0.4, delta=0.05)       # 0.5 / (1 + 0.5^2)
        self.assertTrue(np.isnan(acf[:, 3]).all())                 # no energy

    def test_segments_and_limits(self):
        x = np.random.default_rng(5).normal(size=(1000, 2))
        lags, acf = corr.autocorrelation(x, 100.0, 5.0, segment_s=2.0)
        self.assertEqual(lags[-1], 1.99)                           # cut to the segment
        np.testing.assert_allclose(acf[0], 1.0)
        with self.assertRaisesRegex(ValueError, "shorter than one sample"):
            corr.autocorrelation(x, 100.0, 0.001)

    def processor(self):
        frame = das_frame(n_ch=10, n_s=3000, dt_s=0.01, dx=10.0, first_channel=100)
        t = np.arange(3000) / 100.0
        frame[103] = np.sin(2 * np.pi * 4 * t).astype("f4")
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event_info={}, event="EV 1", filename_suffix="",
                          roi_step=1, autocorrelation=None, autocorrelation_file=None, dfdas=frame,
                          channel_ranges={"r": {"channel_min": [102], "channel_max": [105], "channel_step": [1]}},
                          path_params={"correlation_path": os.path.join(self.tmp.name, "CORR"),
                                       "figures_path": os.path.join(self.tmp.name, "FIG")})
        return p

    def test_processor_table_file_and_plot(self):
        p = self.processor()
        acf = p.calculate_autocorrelation(1.0, freqmin=1, freqmax=10)
        self.assertIs(acf, p.autocorrelation)
        self.assertEqual(acf.shape, (101, 10))
        self.assertEqual((acf.index[0], acf.index[-1]), (0.0, 1.0))
        self.assertGreater(acf.loc[0.25, 103], 0.95)               # period of 4 Hz
        self.assertEqual(acf.attrs["band"], "1-10 Hz")
        self.assertEqual(p.autocorrelation_file, os.path.join(self.tmp.name, "CORR", "EV_1_autocorr_all_channels.csv"))
        back = corr.read_table(p.autocorrelation_file)
        np.testing.assert_allclose(back.to_numpy(), acf.to_numpy(), rtol=1e-5, atol=1e-6)
        self.assertEqual(list(back.columns), list(range(100, 110)))
        fig = p.plot_autocorrelation(show=False)
        self.assertEqual(len(fig.axes), 3)                         # mean, image, colour bar
        self.assertEqual(fig.axes[1].images[0].get_array().shape, (101, 10))
        self.assertEqual((fig.axes[1].get_xlabel(), fig.axes[0].get_title()), ("Cable distance (km)", "EV 1  1-10 Hz"))
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*"))),
                         ["EV_1_autocorr.pdf", "EV_1_autocorr.png"])
        fig = corr.plot_autocorrelation(p.autocorrelation_file, distance=False, show=False)
        self.assertEqual(fig.axes[1].get_xlabel(), "Channel")

    def test_range_cut_lag_and_no_data(self):
        p = self.processor()
        with LogCapture() as logs:
            acf = p.calculate_autocorrelation(100, channel_range="r", segment_s=5, write=False)
        self.assertEqual(list(acf.columns), [102, 103, 104, 105])
        self.assertAlmostEqual(acf.index[-1], 4.99)
        self.assertTrue(logs.has("max_lag_s = 100 s cut to 4.99 s", "WARNING"))
        self.assertIsNone(p.autocorrelation_file)
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.calculate_autocorrelation(1.0))
            self.assertIsNone(p.plot_autocorrelation(show=False) if p.autocorrelation is None else None)


class CrossCorrelate(unittest.TestCase):
    """12 channels of independent noise, fibre channels 30000-30220 in steps of 20 (a ROI
    step of 5 that the reference must not depend on)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")

    def processor(self):
        frame = das_frame(n_ch=12, n_s=2000, dt_s=0.01, dx=1.0213, first_channel=30000, step=20,
                          amplitude=1.0)
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event="EV 1", dfdas=frame, roi_step=5, dfdas_offsets=None,
                          path_params={"figures_path": os.path.join(self.tmp.name, "FIG")},
                          offset_ranges={"every 40": {"offset_min": [30120], "offset_max": [30200],
                                                      "offset_step": [40]},
                                         "every 10": {"offset_min": [30120], "offset_max": [30200],
                                                      "offset_step": [10]}})
        return p

    def figures(self):
        return sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*")))

    @staticmethod
    def reference(p, results):
        """The channel whose zero-lag correlation is its own energy: the reference."""
        found = [ch for ch, r in results.items()
                 if np.isclose(r["correlation"][np.flatnonzero(r["lags"] == 0)[0]],
                               np.sum(p.dfdas[ch].to_numpy(dtype=float) ** 2), rtol=1e-4)]
        return found[0] if len(found) == 1 else found

    def test_reference_is_the_channel_number_along_the_cable(self):
        p = self.processor()
        with LogCapture() as logs:
            results = p.cross_correlate(reference=30160, max_lag_seconds=2)
        self.assertEqual(self.reference(p, results), 30160)
        self.assertTrue(logs.has("Distance for reference channel: 30802 metres", "INFO"))
        self.assertEqual(sorted(results), list(p.dfdas.columns))
        self.assertAlmostEqual(results[30000]["lags"].max(), 2.0)

        with LogCapture() as logs:                                   # not loaded: the nearest one
            self.assertEqual(self.reference(p, p.cross_correlate(reference=30147)), 30140)
        self.assertTrue(logs.has("Reference channel 30147 is not loaded: using the nearest channel, 30140",
                                 "WARNING"))
        for reference in (None, 6032, 40000):                        # none or outside: the middle one
            with LogCapture() as logs:
                self.assertEqual(self.reference(p, p.cross_correlate(reference=reference)), 30100)
            self.assertEqual(logs.has("outside the loaded channels", "WARNING"), reference is not None)

    def test_the_plots_are_saved(self):
        p = self.processor()
        with LogCapture() as logs:
            self.assertIsNone(p.plot_cross_correlation_heatmap(show=False))
        self.assertTrue(logs.has("Run cross_correlate() first", "WARNING"))
        with LogCapture():
            p.cross_correlate(reference=30100, max_lag_seconds=1)
            heatmap = p.plot_cross_correlation_heatmap(show=False)
            lines = p.plot_cross_correlation_lines(show=False)
            p.plot_cross_correlation_lines([30000, 30100], suffix="_two", title="Two", show=False)
            p.plot_cross_correlation_heatmap(filename=os.path.join(self.tmp.name, "mine"), show=False)
        self.assertEqual(self.figures(), ["EV_1_crosscorr.pdf", "EV_1_crosscorr.png",
                                          "EV_1_crosscorr_lines.pdf", "EV_1_crosscorr_lines.png",
                                          "EV_1_two_crosscorr_lines.pdf", "EV_1_two_crosscorr_lines.png"])
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "mine.png")))
        left, right, bottom, top = heatmap.axes[0].images[0].get_extent()
        self.assertEqual((left, right, bottom, top), (-1.0, 1.0, int(30220 * 1.0213), int(30000 * 1.0213)))
        self.assertEqual(len(lines.axes[0].get_lines()), 4)              # 3 channels and the zero-lag line

    def test_missing_channels_save_a_channel_map(self):
        p = self.processor()
        with LogCapture() as logs:
            p.extract_channel_subset("every 10")                         # 30130, 30150, ... are not loaded
        self.assertTrue(logs.has("4 requested channels were not found", "WARNING"))
        self.assertEqual(list(p.dfdas.columns), [30120, 30140, 30160, 30180, 30200])
        self.assertEqual(self.figures(), ["EV_1_every_10_channel_map.pdf", "EV_1_every_10_channel_map.png"])
        fig = p.plot_channel_map([30000, 30010], [30000], filename=os.path.join(self.tmp.name, "map"),
                                 show=False)
        self.assertEqual(fig.axes[0].get_ylabel(), "Line start offset")
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "map.pdf")))
        with LogCapture():
            self.assertIsNone(p.plot_channel_map([], [30000], show=False))

    def test_reference_survives_a_channel_subset(self):
        p = self.processor()
        with LogCapture():
            p.extract_channel_subset("every 40")
            self.assertEqual(list(p.dfdas.columns), [30120, 30160, 30200])
            self.assertEqual(p.dfdas.meta["dx"], 1.0213)
            self.assertEqual(self.reference(p, p.cross_correlate(reference=30160)), 30160)
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.cross_correlate(reference=30160))


if __name__ == "__main__":
    unittest.main()
