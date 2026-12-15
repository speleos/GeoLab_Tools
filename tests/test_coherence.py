"""Coherence matrix (agreement with scipy, known cases, files, channel selection, plots)
and the coherence spectrum of a channel pair."""
import glob
import os
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.signal as sps  # noqa: E402

from _support import LogCapture, package  # noqa: E402
from fakes import das_frame  # noqa: E402

pkg = package()
dp = pkg.das_processor
coh = pkg.coherence


def correlated(n=6000, seed=0):
    """Columns: s, s filtered + a little noise, independent noise."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    filtered = sps.lfilter([0.5, 0.3, 0.2], [1.0], s) + 0.05 * rng.normal(size=n)
    return np.column_stack([s, filtered, rng.normal(size=n)])


class Compute(unittest.TestCase):
    def test_a_pair_matches_scipy_coherence_averaged_over_the_band(self):
        data = correlated()
        fs, seg = 100.0, 2.0
        m, freqs, nseg = coh.compute_coherence_matrix(data, fs, freqmin=5, freqmax=30, segment_s=seg)
        f, c = sps.coherence(data[:, 0], data[:, 2], fs=fs, nperseg=200, noverlap=100)
        band = (f >= 5) & (f <= 30)
        np.testing.assert_allclose(freqs, f[band])
        self.assertAlmostEqual(m[0, 2], c[band].mean(), places=10)
        self.assertEqual(nseg, 59)

    def test_known_cases(self):
        m, _, _ = coh.compute_coherence_matrix(correlated(), 100.0, segment_s=2)
        np.testing.assert_allclose(np.diag(m), 1.0)
        np.testing.assert_allclose(m, m.T)
        self.assertGreater(m[0, 1], 0.95)          # a filtered copy
        self.assertLess(m[0, 2], 0.1)              # independent noise
        self.assertTrue(((m >= 0) & (m <= 1)).all())

    def test_a_dead_channel_has_zero_coherence(self):
        data = correlated()
        data[:, 2] = 0.0
        m, _, _ = coh.compute_coherence_matrix(data, 100.0, segment_s=2)
        self.assertEqual((m[0, 2], m[2, 2]), (0.0, 1.0))

    def test_errors(self):
        data = correlated(n=300)
        with self.assertRaisesRegex(ValueError, "only 1 segment"):
            coh.compute_coherence_matrix(data, 100.0, segment_s=10)
        with self.assertRaisesRegex(ValueError, "no frequency"):
            coh.compute_coherence_matrix(data, 100.0, freqmin=60, segment_s=1)
        with self.assertRaisesRegex(ValueError, "overlap"):
            coh.compute_coherence_matrix(data, 100.0, overlap=1)


class Processor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")

    def processor(self, frame=None, **attrs):
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(dict(
            exec_params={}, event_info={}, event="EV 1", filename_suffix="", roi_step=1,
            coherence_matrix=None, coherence_file=None, dfdas=frame if frame is not None else self.frame(),
            path_params={"coherence_path": os.path.join(self.tmp.name, "COH"),
                         "figures_path": os.path.join(self.tmp.name, "FIG")},
            channel_ranges={"two": {"channel_min": [100, 110], "channel_max": [103, 119],
                                    "channel_step": [1, 5]}}))
        p.__dict__.update(attrs)
        return p

    @staticmethod
    def frame():
        frame = das_frame(n_ch=20, n_s=3000, dt_s=0.01, dx=10.0, first_channel=100)
        common = np.random.default_rng(5).normal(size=3000)
        for ch in (100, 101, 102):                    # three channels share a signal
            frame[ch] = (frame[ch].to_numpy() * 1e8 + common).astype("f4")
        return frame

    def test_matrix_file_and_metadata(self):
        p = self.processor()
        m = p.calculate_coherence_matrix(freqmin=1, freqmax=20, segment_s=2)
        self.assertIs(m, p.coherence_matrix)
        self.assertEqual(m.shape, (20, 20))
        self.assertEqual(list(m.index[:3]), [100, 101, 102])
        self.assertGreater(m.loc[100, 102], 0.9)
        self.assertLess(m.loc[100, 110], 0.2)
        self.assertEqual((m.attrs["freqmin_hz"], m.attrs["freqmax_hz"], m.attrs["segments"]), ("1", "20", 29))
        self.assertEqual(p.coherence_file, os.path.join(self.tmp.name, "COH", "EV_1_coherence_1-20Hz.csv"))
        back = coh.read_coherence(p.coherence_file)
        np.testing.assert_allclose(back.to_numpy(), m.to_numpy(), rtol=1e-5)
        self.assertEqual(list(back.columns), list(m.columns))
        self.assertEqual((back.attrs["event"], back.attrs["dx"]), ("EV 1", "10.0"))

    def test_channel_range_step_nan_and_no_file(self):
        frame = self.frame()
        frame.iloc[4, 1] = np.nan                          # channel 101
        p = self.processor(frame)
        with LogCapture() as logs:
            m = p.calculate_coherence_matrix(channel_range="two", segment_s=2, write=False)
        self.assertEqual(list(m.index), [100, 102, 103, 110, 115])   # 101 left out; 110-119 every 5th
        self.assertTrue(logs.has("1 channels with NaN or inf samples left out (e.g. 101)", "WARNING"))
        self.assertIsNone(p.coherence_file)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "COH")))
        m = p.calculate_coherence_matrix(channel_step=4, segment_s=2, write=False)
        self.assertEqual(list(m.index), [100, 104, 108, 112, 116])
        with self.assertRaisesRegex(ValueError, "'nope' is not in channel_ranges"):
            p.calculate_coherence_matrix(channel_range="nope")
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.calculate_coherence_matrix())

    def test_plot_from_the_last_matrix_a_frame_or_a_file(self):
        p = self.processor()
        p.calculate_coherence_matrix(freqmin=1, freqmax=20, segment_s=2)
        fig = p.plot_coherence_matrix(show=False)
        ax = fig.axes[0]
        self.assertEqual((ax.get_xlabel(), ax.get_title()), ("Cable distance (km)", "EV 1  1-20 Hz"))
        self.assertEqual(ax.images[0].get_array().shape, (20, 20))
        self.assertEqual(ax.xaxis.get_major_formatter()(0, None), "1.00")   # channel 100 x 10 m
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*"))),
                         ["EV_1_coherence.pdf", "EV_1_coherence.png"])
        fig = coh.plot_coherence_matrix(p.coherence_file, distance=False, title="T", show=False)
        self.assertEqual((fig.axes[0].get_xlabel(), fig.axes[0].get_title()), ("Channel", "T"))
        self.assertEqual(fig.axes[0].xaxis.get_major_formatter()(3, None), "103")
        p.coherence_matrix = None
        with LogCapture():
            self.assertIsNone(p.plot_coherence_matrix(show=False))


def band(n, fs, seed, lo=2.0, hi=10.0):
    sos = sps.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, np.random.default_rng(seed).normal(size=n))


class Spectrum(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")

    def test_matches_scipy_and_the_phase_gives_the_delay(self):
        fs, n = 100.0, 12000
        rng = np.random.default_rng(2)
        x = band(n, fs, 1) + 0.1 * rng.normal(size=n)
        y = np.roll(x, 5) + 0.02 * rng.normal(size=n)        # y = x delayed by 0.05 s
        t = coh.compute_coherence_spectrum(x, y, fs, segment_s=4)
        f, c = sps.coherence(x, y, fs=fs, nperseg=400, noverlap=200)
        np.testing.assert_allclose(t["coherence"], c)
        np.testing.assert_allclose(t.index, f)
        good = t.loc[3:9]
        self.assertTrue((good["coherence"] > 0.9).all())
        expected = np.angle(np.exp(-2j * np.pi * good.index * 0.05))
        np.testing.assert_allclose(np.angle(np.exp(1j * (good["phase_rad"] - expected))), 0, atol=0.1)
        self.assertEqual(t.attrs["segments"], 59)
        self.assertEqual(t.attrs["significance"], f"{1 - 0.05 ** (1 / 58):.4f}")

    def test_significance_and_errors(self):
        self.assertEqual(coh.coherence_significance(1), 1.0)
        self.assertAlmostEqual(coh.coherence_significance(11, 0.95), 1 - 0.05 ** 0.1)
        with self.assertRaisesRegex(ValueError, "only 1 segment"):
            coh.compute_coherence_spectrum(np.zeros(300), np.zeros(300), 100.0, segment_s=10)
        with self.assertRaisesRegex(ValueError, "same length"):
            coh.compute_coherence_spectrum(np.zeros(300), np.zeros(200), 100.0)

    def processor(self):
        frame = das_frame(n_ch=10, n_s=6000, dt_s=0.01, dx=10.0, first_channel=100)
        common = band(6000, 100.0, 3)
        frame[101] = (frame[101].to_numpy() * 1e8 + common).astype("f4")
        frame[104] = (frame[104].to_numpy() * 1e8 + np.roll(common, 3)).astype("f4")
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event_info={}, event="EV 1", filename_suffix="",
                          coherence_spectrum=None, dfdas=frame,
                          path_params={"coherence_path": os.path.join(self.tmp.name, "COH"),
                                       "figures_path": os.path.join(self.tmp.name, "FIG")})
        return p

    def test_processor_file_and_plot(self):
        p = self.processor()
        t = p.calculate_coherence_spectrum(101, 104, segment_s=4)
        self.assertIs(t, p.coherence_spectrum)
        self.assertGreater(t.loc[3:9, "coherence"].min(), 0.8)
        self.assertLess(t.loc[25:45, "coherence"].median(), 0.2)
        self.assertEqual((t.attrs["label"], t.attrs["separation_m"]), ("101 - 104 (30 m)", "30"))
        self.assertEqual(t.attrs["file"], os.path.join(self.tmp.name, "COH", "EV_1_coherence_ch101-ch104.csv"))
        back = pkg.correlation.read_table(t.attrs["file"])
        np.testing.assert_allclose(back["coherence"], t["coherence"], rtol=1e-5, atol=1e-7)
        other = p.calculate_coherence_spectrum(100, 102, segment_s=4, write=False)
        fig = p.plot_coherence_spectrum([t, other, t.attrs["file"]], show=False)
        ax, axp = fig.axes
        self.assertEqual([ln.get_label() for ln in ax.get_lines() if not ln.get_label().startswith("_")],
                         ["101 - 104 (30 m)", "100 - 102 (20 m)", "101 - 104 (30 m)"])
        self.assertEqual((ax.get_title(), axp.get_xscale()), ("EV 1", "log"))
        self.assertIn("95% significance", ax.get_legend().get_title().get_text())
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*"))),
                         ["EV_1_coherence_spectrum.pdf", "EV_1_coherence_spectrum.png"])
        fig = coh.plot_coherence_spectrum(t, phase=False, log_frequency=False, labels=["A"], show=False)
        self.assertEqual(len(fig.axes), 1)
        self.assertEqual(fig.axes[0].get_xscale(), "linear")

    def test_nearest_channel_and_errors(self):
        p = self.processor()
        with LogCapture() as logs:
            t = p.calculate_coherence_spectrum(101.2, 104, segment_s=4, write=False)
        self.assertTrue(logs.has("Channel 101.2 is not loaded: using the nearest, 101", "WARNING"))
        self.assertEqual(t.attrs["channel_a"], 101)
        with self.assertRaisesRegex(ValueError, "same loaded channel"):
            p.calculate_coherence_spectrum(101, 101.3)
        p.dfdas.iloc[3, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "channel 100 has NaN"):
            p.calculate_coherence_spectrum(100, 101)
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.calculate_coherence_spectrum(100, 101))
            p.coherence_spectrum = None
            self.assertIsNone(p.plot_coherence_spectrum(show=False))


if __name__ == "__main__":
    unittest.main()
