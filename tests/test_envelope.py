"""Hilbert envelope: calculated along time for each channel, kept for the plot step, and plotted."""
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


class Envelope(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")

    def processor(self):
        """6 channels of noise, 4000 samples at 100 Hz; a 10 Hz burst arriving 1 s later on
        each channel, from 5 s on channel 100."""
        frame = das_frame(n_ch=6, n_s=4000, dt_s=0.01, dx=10.0, first_channel=100, amplitude=0.05)
        t = np.arange(4000) / 100.0
        for i, ch in enumerate(frame.columns):
            burst = np.exp(-((t - 5 - i) / 0.3) ** 2) * np.sin(2 * np.pi * 10 * t)
            frame[ch] = (frame[ch].to_numpy() + burst).astype("f4")
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event="EV 1", dfdas=frame, hilbert_envelope=None,
                          path_params={"figures_path": os.path.join(self.tmp.name, "FIG")})
        return p

    def test_the_envelope_follows_each_channel_in_time(self):
        p = self.processor()
        env = p.calculate_hilbert_envelope({"envelope_cmap": "magma"})
        self.assertIs(env, p.hilbert_envelope)
        self.assertEqual(env.shape, p.dfdas.shape)
        self.assertTrue((env.columns == p.dfdas.columns).all() and (env.index == p.dfdas.index).all())
        peaks = (env.to_numpy().argmax(axis=0) / 100.0)
        np.testing.assert_allclose(peaks, 5 + np.arange(6), atol=0.1)       # the moveout, channel by channel
        np.testing.assert_allclose(np.median(env.to_numpy(), axis=0), 1.0, rtol=1e-5)
        self.assertEqual(env.attrs, {"cmap": "magma"})

    def test_plot(self):
        p = self.processor()
        p.calculate_hilbert_envelope()
        fig = p.plot_hilbert_envelope(show=False)
        ax = fig.axes[0]
        image = ax.images[0]
        self.assertEqual(image.get_cmap().name, "Greys")
        self.assertEqual((image.norm.vmin, image.norm.vmax), (0.7, 2.0))
        left, right, bottom, top = image.get_extent()
        self.assertAlmostEqual(left, 0.995)
        self.assertAlmostEqual(right, 1.055)
        self.assertEqual((bottom, top), (0, 40.0))
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ("Distance (km)", "Time (s)"))
        self.assertTrue(ax.get_title().startswith("EV 1\nStart time: 2026-01-01"))
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "Envelopes", "*"))),
                         ["env_EV_1.pdf", "env_EV_1.png"])

    def test_settings_and_missing_data(self):
        p = self.processor()
        p.exec_params.update(envelope_cmap="viridis", envelope_vmax=5)
        p.calculate_hilbert_envelope({"envelope_vmin": 0.5})
        image = p.plot_hilbert_envelope(show=False, log=False).axes[0].images[0]
        self.assertEqual((image.get_cmap().name, image.norm.vmin, image.norm.vmax), ("viridis", 0.5, 5))
        image = p.plot_hilbert_envelope(cmap="gray", vmin=1, vmax=3, show=False).axes[0].images[0]
        self.assertEqual((image.get_cmap().name, image.norm.vmin, image.norm.vmax), ("gray", 1, 3))
        p.hilbert_envelope = None
        with LogCapture() as logs:
            self.assertIsNone(p.plot_hilbert_envelope(show=False))
        self.assertTrue(logs.has("run calculate_hilbert_envelope", "WARNING"))
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.calculate_hilbert_envelope())


if __name__ == "__main__":
    unittest.main()
