"""Hilbert envelope: calculated along time for each channel, kept for the plot step, and plotted;
and the band-pass step that usually comes before it."""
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
        self.assertEqual(len(fig.axes), 1, "no colour bar: the envelope is a ratio")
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


class BandPass(unittest.TestCase):
    def processor(self, n_s=6000):
        """4 channels at 100 Hz: a 2 Hz and a 20 Hz tone, both of amplitude 1."""
        frame = das_frame(n_ch=4, n_s=n_s, dt_s=0.01, dx=10.0, first_channel=100, amplitude=0.0)
        t = np.arange(n_s) / 100.0
        for ch in frame.columns:
            frame[ch] = (np.sin(2 * np.pi * 2 * t) + np.sin(2 * np.pi * 20 * t)).astype("f4")
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event="EV", dfdas=frame, hilbert_envelope=None)
        return p

    @staticmethod
    def amplitude(x, f, fs=100.0):
        """Amplitude of the tone at f Hz in the middle half of x (away from the taper)."""
        x = np.asarray(x, dtype=float)
        x = x[len(x) // 4: 3 * len(x) // 4]
        t = np.arange(len(x)) / fs
        return 2 * abs(np.mean(x * np.exp(-2j * np.pi * f * t)))

    def test_band_high_and_low_pass(self):
        for kwargs, keep, cut in (({"freqmin": 10, "freqmax": 30}, 20, 2), ({"freqmin": 10}, 20, 2),
                                  ({"freqmax": 5}, 2, 20)):
            p = self.processor()
            self.assertTrue(p.bandpass_filter(**kwargs))
            x = p.dfdas[101]
            self.assertAlmostEqual(self.amplitude(x, keep), 1.0, delta=0.02, msg=kwargs)
            self.assertLess(self.amplitude(x, cut), 0.01, msg=kwargs)
            self.assertEqual(p.dfdas.dtypes.iloc[0], np.float32)
            self.assertEqual(p.dfdas.meta["dt"], 0.01)
        p = self.processor()
        p.bandpass_filter(10, 30)
        p.bandpass_filter(freqmax=25, order=2, taper=0)
        self.assertEqual(p.dfdas.meta["filters"],
                         "bandpass 10-30 Hz, Butterworth order 4, zero phase, taper 0.05; "
                         "bandpass below 25 Hz, Butterworth order 2, zero phase, taper 0")

    def test_nyquist_nan_channels_errors_and_no_data(self):
        p = self.processor()
        with LogCapture() as logs:
            p.bandpass_filter(10, 60)                                     # 60 Hz is above Nyquist
        self.assertTrue(logs.has("not below the Nyquist frequency (50 Hz): no low-pass", "WARNING"))
        self.assertIn("above 10 Hz", p.dfdas.meta["filters"])
        p = self.processor()
        raw = p.dfdas[102].to_numpy().copy()
        raw[5] = np.nan
        p.dfdas[102] = raw
        with LogCapture() as logs:
            p.bandpass_filter(10, 30)
        self.assertTrue(logs.has("1 of 4 channels have NaN or inf samples (e.g. channel 102)", "WARNING"))
        np.testing.assert_array_equal(p.dfdas[102].to_numpy(), raw)
        self.assertLess(self.amplitude(p.dfdas[101], 2), 0.01)
        for kwargs, message in (({}, "freqmin, freqmax or both"), ({"freqmin": 30, "freqmax": 10}, "below freqmax"),
                                ({"freqmin": 50}, "Nyquist"), ({"freqmin": 1, "taper": 0.6}, "taper")):
            with self.assertRaisesRegex(ValueError, message):
                self.processor().bandpass_filter(**kwargs)
        p.dfdas = None
        with LogCapture():
            self.assertFalse(p.bandpass_filter(10, 30))

    def test_band_pass_then_envelope(self):
        p = self.processor()
        t = np.arange(6000) / 100.0
        p.dfdas[100] = (p.dfdas[100].to_numpy() * 0.01
                        + np.exp(-((t - 30) / 0.5) ** 2) * np.sin(2 * np.pi * 15 * t)).astype("f4")
        p.bandpass_filter(10, 30)
        env = p.calculate_hilbert_envelope()
        self.assertAlmostEqual(env[100].to_numpy().argmax() / 100.0, 30.0, delta=0.05)

    def test_fk_filter_and_band_pass_then_envelope(self):
        """100 channels 10 m apart at 100 Hz: a fast 15 Hz wave (3000 m/s, at 10 s), a slow
        15 Hz wave (500 m/s, at 20 s) and a fast 3 Hz wave (3000 m/s, at 30 s). The f-k filter
        removes the slow one, the band-pass the 3 Hz one; together they keep only the first."""
        waves = ((10, 3000, 15), (20, 500, 15), (30, 3000, 3))         # (time s, velocity m/s, Hz)

        def processor():
            frame = das_frame(n_ch=100, n_s=4000, dt_s=0.01, dx=10.0, first_channel=100,
                              amplitude=0.01)
            t = np.arange(4000) / 100.0
            for i, ch in enumerate(frame.columns):
                s = frame[ch].to_numpy().astype(float)
                for t0, v, f in waves:
                    tau = t - t0 - 10.0 * i / v
                    s += np.exp(-(tau / 0.5) ** 2) * np.sin(2 * np.pi * f * tau)
                frame[ch] = s.astype("f4")
            p = dp.DASProcessor.__new__(dp.DASProcessor)
            p.__dict__.update(exec_params={}, event="EV", dfdas=frame, hilbert_envelope=None,
                              mseed_stream=None)
            return p

        def peaks(steps):
            """Envelope peaks of the three waves on channel 150 (500 m along the cable)."""
            p = processor()
            with LogCapture():
                if "fk" in steps:
                    p.fk_filter(vmin=1400, taper=0.1)
                if "bp" in steps:
                    p.bandpass_filter(10, 30)
                env = p.calculate_hilbert_envelope()[150].to_numpy()
            at = [int(round((t0 + 500.0 / v) * 100)) for t0, v, _ in waves]
            return np.array([env[i - 30:i + 30].max() for i in at]) / env.max(), env.argmax() / 100.0

        fk, _ = peaks({"fk"})
        bp, _ = peaks({"bp"})
        both, t_max = peaks({"fk", "bp"})
        self.assertGreater(fk[2], 0.2)                    # the f-k filter keeps the fast 3 Hz wave
        self.assertGreater(bp[1], 0.5)                    # the band-pass keeps the slow 15 Hz wave
        self.assertAlmostEqual(t_max, 10 + 500 / 3000, delta=0.1)
        self.assertEqual(both[0], 1.0)
        self.assertLess(both[1], 0.1)
        self.assertLess(both[2], 0.05)


class FKSpacing(unittest.TestCase):
    """The f-k filter's trace spacing is dx times the step between the column numbers."""

    @staticmethod
    def kept(step, dx, velocity):
        """A 15 Hz wave at ``velocity`` m/s on 100 traces 10 m apart, as channels ``step``
        apart with a fibre channel spacing ``dx`` (step * dx = 10 m). Returns the share of
        its amplitude that a 1400 m/s f-k filter keeps on the middle channel, and the logs."""
        frame = das_frame(n_ch=100, n_s=4000, dt_s=0.01, dx=dx, first_channel=1000, step=step,
                          amplitude=0.0)
        t = np.arange(4000) / 100.0
        for i, ch in enumerate(frame.columns):
            tau = t - 20 - 10.0 * (i - 50) / velocity
            frame[ch] = (np.exp(-(tau / 0.5) ** 2) * np.sin(2 * np.pi * 15 * tau)).astype("f4")
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event="EV", dfdas=frame, mseed_stream=None)
        middle = frame.columns[50]
        before = np.abs(frame[middle].to_numpy()).max()
        with LogCapture() as logs:
            p.fk_filter(vmin=1400, taper=0.1)
        return np.abs(p.dfdas[middle].to_numpy()).max() / before, logs

    def test_velocities_do_not_depend_on_the_channel_step(self):
        for step, dx in ((1, 10.0), (20, 0.5), (5, 2.0)):
            with self.subTest(step=step):
                fast, logs = self.kept(step, dx, 4000)
                slow, _ = self.kept(step, dx, 500)
                self.assertGreater(fast, 0.5)           # the edge of the mask is smoothed (sigma)
                self.assertLess(slow, 0.1)
                self.assertTrue(logs.has("FK filter trace spacing: 10 m", "INFO"))

    def test_uneven_steps_are_reported(self):
        frame = das_frame(n_ch=4, n_s=100, dx=1.0, first_channel=0)
        frame.columns = [0, 20, 40, 100]
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(dfdas=frame)
        with LogCapture() as logs:
            self.assertEqual(p._trace_spacing(), 20.0)
        self.assertTrue(logs.has("not evenly spaced (steps 20 to 60)", "WARNING"))


if __name__ == "__main__":
    unittest.main()
