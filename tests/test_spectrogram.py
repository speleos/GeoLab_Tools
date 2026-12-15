"""Spectrogram of a single channel: the calculation, a chirp and a tone, the plot."""
import glob
import os
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace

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
                          channel_spectrogram=None, channels_spectrogram=None, dfdas=frame,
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


def fake_trace(data, fs, distance=None, station="", decoded=None, start=datetime(2026, 4, 12, 8, 30)):
    """Enough of an ObsPy Trace for plot_channel_spectrogram (works without ObsPy)."""
    stats = SimpleNamespace(sampling_rate=fs, starttime=SimpleNamespace(datetime=start), station=station)
    if distance is not None:
        stats.distance = distance
    if decoded is not None:
        stats.decoded_station = decoded
    return SimpleNamespace(stats=stats, data=data, id=f"5V.{station}..HSF")


class StreamInput(unittest.TestCase):
    """plot_channel_spectrogram on a MiniSEED stream instead of dfdas."""
    setUp, processor = Plot.setUp, Plot.processor

    def stream(self, fs=50.0):
        t = np.arange(int(60 * fs)) / fs
        rng = np.random.default_rng(3)
        return [fake_trace((np.sin(2 * np.pi * f * t) + 0.1 * rng.normal(size=t.size)).astype("f4"), fs,
                           distance=ch * 10, station=f"{ch * 10:05d}")
                for ch, f in ((100, 4.0), (101, 9.0), (102, 13.0))]

    def test_mseed_stream_of_the_processor(self):
        p = self.processor()
        p.mseed_stream = self.stream()
        fig = p.plot_channel_spectrogram(101, stream="mseed", segment_s=2, show=False)
        data = p.channel_spectrogram
        self.assertEqual((data["channel"], data["trace"]), (101, "5V.01010..HSF"))
        self.assertEqual(data["frequencies"][np.argmax(np.mean(data["psd"], axis=1))], 9.0)
        self.assertEqual(fig.axes[1].get_ylim(), (0.5, 25.0))           # the stream's own Nyquist
        self.assertEqual(fig.axes[0].get_title(), "EV 1  5V.01010..HSF, channel 101 at 1.010 km")
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "FIG", "EV_1_spectrogram_mseed_ch101.png")))

    def test_a_stream_or_trace_given_nearest_channel_and_fallback(self):
        p = self.processor()
        with LogCapture() as logs:
            p.plot_channel_spectrogram(102.3, stream=self.stream(), segment_s=2, show=False)
        self.assertTrue(logs.has("Channel 102.3 is not in the stream: using the nearest, 102", "WARNING"))
        self.assertEqual(p.channel_spectrogram["frequencies"][np.argmax(np.mean(p.channel_spectrogram["psd"], axis=1))], 13.0)
        p.plot_channel_spectrogram(stream=self.stream()[0], segment_s=2, show=False)
        self.assertEqual(p.channel_spectrogram["channel"], 100)
        p.dfdas, p.mseed_stream = None, self.stream()                  # no DataFrame: the stream is used
        p.acquisition_params = {"dx": 10.0}
        p.plot_channel_spectrogram(101, segment_s=2, show=False)
        self.assertEqual(p.channel_spectrogram["trace"], "5V.01010..HSF")

    def test_station_codes_integer_data_and_errors(self):
        p = self.processor()
        p.dfdas, p.acquisition_params = None, {"dx": 10.0}
        tr = fake_trace(np.arange(3000, dtype=np.int32) % 7, 50.0, station="ABC", decoded="01020")
        fig = p.plot_channel_spectrogram(stream=[tr], show=False)
        self.assertEqual(p.channel_spectrogram["channel"], 102)
        self.assertIn("counts", fig.axes[2].get_ylabel())
        bare = fake_trace(np.zeros(3000), 50.0, station="ABC")
        with self.assertRaisesRegex(ValueError, "cannot tell which trace"):
            p.plot_channel_spectrogram(5, stream=[bare], show=False)
        p.plot_channel_spectrogram(stream=[bare], show=False)          # no channel asked: first trace
        self.assertIsNone(p.channel_spectrogram["channel"])
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "FIG", "EV_1_spectrogram_mseed_5V.ABC..HSF.png")))
        p.mseed_stream = None
        with LogCapture() as logs:
            self.assertIsNone(p.plot_channel_spectrogram(stream="mseed", show=False))
        self.assertTrue(logs.has("No MiniSEED stream", "WARNING"))


class Several(unittest.TestCase):
    """plot_spectrograms and plot_channels_spectrogram: several channels in one figure."""
    setUp, processor = Plot.setUp, Plot.processor

    def test_module_function_panels_scale_and_axes(self):
        fs = 50.0
        t = np.arange(3000) / fs
        records = [np.sin(2 * np.pi * f * t) for f in (3.0, 8.0, 17.0)]
        fig, results = spg.plot_spectrograms(records, fs, labels=["a", "b", "c"], segment_s=2, show=False)
        self.assertEqual(len(results), 3)
        for (freqs, _, psd), f in zip(results, (3.0, 8.0, 17.0)):
            self.assertEqual(freqs[np.argmax(np.mean(psd, axis=1))], f)
        meshes = [ax.collections[0] for ax in fig.axes[:3]]
        self.assertEqual(len({m.get_clim() for m in meshes}), 1)               # one colour scale
        self.assertEqual(len(fig.axes), 4)                                     # 3 panels, 1 colour bar
        self.assertEqual(fig.axes[2].get_xlabel(), "Time (s)")
        self.assertEqual([ax.texts[0].get_text() for ax in fig.axes[:3]], ["a", "b", "c"])
        fig, _ = spg.plot_spectrograms([records[0], 10 * records[1]], fs, common_scale=False,
                                       waveforms=True, starts="2026-04-12 08:30", show=False)
        self.assertEqual(len(fig.axes), 6)                                     # 2 x (wave, spec) + 2 bars
        self.assertNotEqual(fig.axes[1].collections[0].get_clim(), fig.axes[3].collections[0].get_clim())
        self.assertEqual(fig.axes[3].get_xlabel(), "Time (UTC)")
        with self.assertRaisesRegex(ValueError, "no records"):
            spg.plot_spectrograms([], fs, show=False)
        with self.assertRaisesRegex(ValueError, "labels"):
            spg.plot_spectrograms(records, fs, labels=["a"], show=False)

    def test_channels_of_the_dataframe(self):
        p = self.processor()
        p.exec_params["spectrogram_freq_params"] = {"low": {"fmin": 2, "fmax": 15}}
        fig = p.plot_channels_spectrogram([100, 102], band="low", segment_s=2, show=False)
        data = p.channels_spectrogram
        self.assertEqual(data["channels"], [100, 102])
        self.assertEqual(data["frequencies"][1][np.argmax(np.mean(data["psd"][1], axis=1))], 7.0)
        self.assertEqual(fig.axes[0].get_title(), "EV 1  2 channels, 2-15 Hz")
        self.assertEqual(fig.axes[1].texts[0].get_text(), "channel 102, 1.020 km")
        self.assertEqual(fig.axes[0].get_ylim(), (2.0, 15.0))
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "FIG", "EV_1_spectrogram_ch100-ch102.png")))
        p.plot_channels_spectrogram(n_channels=3, show=False)                  # evenly spaced
        self.assertEqual(p.channels_spectrogram["channels"], [100, 102, 104])
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.plot_channels_spectrogram(show=False))

    def test_channels_of_a_stream(self):
        p = self.processor()
        p.mseed_stream = StreamInput.stream(self)
        p.plot_channels_spectrogram([101, 102], stream="mseed", segment_s=2, show=False)
        self.assertEqual(p.channels_spectrogram["traces"], ["5V.01010..HSF", "5V.01020..HSF"])
        p.plot_channels_spectrogram(n_channels=2, stream="mseed", waveforms=True, show=False)
        self.assertEqual(p.channels_spectrogram["channels"], [100, 102])
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "FIG", "EV_1_spectrogram_mseed_ch100-ch102.png")))


if __name__ == "__main__":
    unittest.main()
