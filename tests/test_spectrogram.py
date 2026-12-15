"""Spectrogram of a single channel: the calculation, a chirp and a tone, the plot."""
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
spg = pkg.spectrogram


class Compute(unittest.TestCase):
    def test_a_tone_sits_at_its_frequency_and_the_level_is_right(self):
        fs = 100.0
        t = np.arange(6000) / fs
        f, times, psd = spg.compute_spectrogram(np.sin(2 * np.pi * 12.5 * t), fs, segment_s=2)
        self.assertEqual((f[1], f[-1], psd.shape[0]), (0.5, 50.0, 101))
        self.assertTrue(np.all(f[np.argmax(psd, axis=0)] == 12.5))
        # noise of variance s^2 has a one-sided PSD of 2 s^2 / fs (on average: one
        # segment's estimate is exponentially distributed, so its median is ln 2 lower)
        noise = np.random.default_rng(0).normal(0, 2.0, 60000)
        _, _, p = spg.compute_spectrogram(noise, fs, segment_s=2)
        self.assertAlmostEqual(np.mean(p[5:-5]), 2 * 4.0 / fs, delta=0.004)

    def test_a_chirp_rises(self):
        fs = 200.0
        t = np.arange(12000) / fs
        x = sps.chirp(t, f0=5, t1=t[-1], f1=60)
        f, times, psd = spg.compute_spectrogram(x, fs, segment_s=1)
        peak = f[np.argmax(psd, axis=0)]
        self.assertLess(peak[0], 10)
        self.assertGreater(peak[-1], 55)
        self.assertTrue(np.all(np.diff(peak) >= -1))

    def test_default_segment_and_errors(self):
        self.assertEqual(spg.default_segment(100000, 100.0), 512 / 100.0)   # 500 -> 512
        self.assertEqual(spg.default_segment(1000, 100.0), 64 / 100.0)      # at least 64
        self.assertEqual(spg.default_segment(40, 100.0), 0.4)               # at most the record
        with self.assertRaisesRegex(ValueError, "NaN"):
            spg.compute_spectrogram(np.array([1.0, np.nan, 2, 3, 4]), 10.0)
        with self.assertRaisesRegex(ValueError, "overlap"):
            spg.compute_spectrogram(np.zeros(100), 10.0, overlap=1)


class Plot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")

    def processor(self):
        frame = das_frame(n_ch=5, n_s=6000, dt_s=0.01, dx=10.0, first_channel=100)
        t = np.arange(6000) / 100.0
        frame[102] = (np.sin(2 * np.pi * 7 * t) + 0.1 * frame[102].to_numpy() * 1e9).astype("f4")
        frame.meta["unit"] = "rad/(s m)"
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event_info={}, event="EV 1", filename_suffix="",
                          channel_spectrogram=None, dfdas=frame,
                          path_params={"figures_path": os.path.join(self.tmp.name, "FIG")})
        return p

    def test_channel_spectrogram(self):
        p = self.processor()
        fig = p.plot_channel_spectrogram(102, segment_s=2, show=False)
        ax_w, ax_s = fig.axes[:2]
        self.assertEqual(ax_w.get_title(), "EV 1  channel 102 at 1.020 km")
        self.assertEqual((ax_s.get_ylabel(), ax_s.get_xlabel()), ("Frequency (Hz)", "Time (UTC)"))
        self.assertEqual(ax_s.get_ylim(), (0.5, 50.0))
        self.assertIn("rad/(s m)", fig.axes[2].get_ylabel())
        data = p.channel_spectrogram
        self.assertEqual(data["channel"], 102)
        self.assertEqual(data["frequencies"][np.argmax(np.median(data["psd"], axis=1))], 7.0)
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*"))),
                         ["EV_1_spectrogram_ch102.pdf", "EV_1_spectrogram_ch102.png"])

    def test_band_from_exec_params_and_default_channel(self):
        p = self.processor()
        p.exec_params["spectrogram_freq_params"] = {"low": {"fmin": 2, "fmax": 15},
                                                    "all": {"fmin": 0.5, "fmax": "nyquist"}}
        fig = p.plot_channel_spectrogram(102, band="low", show=False)
        self.assertEqual(fig.axes[1].get_ylim(), (2.0, 15.0))
        self.assertIn("2-15 Hz", fig.axes[0].get_title())
        fig = p.plot_channel_spectrogram(102, band="all", fmax=30, show=False)
        self.assertEqual(fig.axes[1].get_ylim(), (0.5, 30.0))
        self.assertIn("above 0.5 Hz", fig.axes[0].get_title())
        with LogCapture() as logs:
            fig = p.plot_channel_spectrogram(band="nope", show=False)      # first channel
        self.assertTrue(logs.has("Band 'nope' is not in", "WARNING"))
        self.assertEqual(p.channel_spectrogram["channel"], 100)

    def test_options_nearest_channel_and_no_data(self):
        p = self.processor()
        with LogCapture() as logs:
            fig = p.plot_channel_spectrogram(102.4, fmin=1, fmax=20, log_frequency=True, freqmin=2,
                                             freqmax=15, vmin=-60, vmax=0, show=False)
        self.assertTrue(logs.has("Channel 102.4 is not loaded: using the nearest, 102", "WARNING"))
        ax_s = fig.axes[1]
        self.assertEqual((ax_s.get_yscale(), ax_s.get_ylim()), ("log", (1.0, 20.0)))
        self.assertTrue(ax_s.collections[0].get_clim() == (-60, 0))
        self.assertIn("2-15 Hz", fig.axes[0].get_title())
        fig, _ = spg.plot_spectrogram(np.random.default_rng(1).normal(size=2000), 50.0, show=False)
        self.assertEqual(fig.axes[1].get_xlabel(), "Time (s)")
        with self.assertRaisesRegex(ValueError, "empty frequency range"):
            spg.plot_spectrogram(np.zeros(2000), 50.0, fmin=30, fmax=20, show=False)
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.plot_channel_spectrogram(102, show=False))


if __name__ == "__main__":
    unittest.main()
