"""Beamforming: recovering a synthetic plane wave on a bent and on a straight cable."""
import glob
import importlib
import os
import tempfile
import unittest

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
bf = pkg.beamforming

try:
    importlib.import_module("obspy.signal.array_analysis")
    HAVE_OBSPY = hasattr(importlib.import_module("obspy"), "__version__")
except ImportError:
    HAVE_OBSPY = False

LAT0, LON0 = 32.6, -16.9
FS = 100.0


def plane_wave(x_km, y_km, slowness, backazimuth, n=4000, seed=1, noise=0.2):
    """Band-limited noise crossing the channels as a plane wave, plus incoherent noise
    (Capon inverts the cross-spectral matrix, singular for one noise-free wave)."""
    rng = np.random.default_rng(seed)
    fine = sps.sosfiltfilt(sps.butter(4, [2, 10], btype="band", fs=FS, output="sos"),
                           rng.normal(size=n + 2000))
    t_fine = (np.arange(fine.size) - 1000) / FS
    az = np.radians(backazimuth + 180)                         # direction of travel
    delays = slowness * (np.asarray(x_km) * np.sin(az) + np.asarray(y_km) * np.cos(az))
    t = np.arange(n) / FS
    wave = np.column_stack([np.interp(t - d, t_fine, fine) for d in delays])
    return wave + noise * wave.std() * rng.normal(size=wave.shape)


@unittest.skipUnless(HAVE_OBSPY, "obspy not installed")
class Beamform(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, "all")
        pkg.coords.clear_coords_cache()
        self.addCleanup(pkg.coords.clear_coords_cache)

    def processor(self, data, first_channel=100, dx=20.0, coords=None):
        frame = das_frame(n_ch=data.shape[1], n_s=data.shape[0], dt_s=1 / FS, dx=dx,
                          first_channel=first_channel)
        frame.iloc[:, :] = data.astype("f4")
        if coords is not None:
            coords.to_csv(os.path.join(self.tmp.name, "c.csv"), index=False)
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event_info={}, event="EV 1", filename_suffix="",
                          roi_step=1, beamforming=None, beamforming_file=None,
                          beamforming_maps=None, dfdas=frame,
                          channel_ranges={},
                          path_params={"coords_path": self.tmp.name, "coords_DAS": "c.csv",
                                       "beamforming_path": os.path.join(self.tmp.name, "BF"),
                                       "figures_path": os.path.join(self.tmp.name, "FIG")})
        return p

    def l_shaped(self, slowness, backazimuth):
        # 12 channels going east, then 12 going north, 50 m apart
        x = np.r_[np.arange(12) * 0.05, np.full(12, 0.55)]
        y = np.r_[np.zeros(12), 0.05 + np.arange(12) * 0.05]
        coords = pd.DataFrame({"CHANNEL": np.arange(100, 124),
                               "LATITUDE": LAT0 + y / 111.19,
                               "LONGITUDE": LON0 + x / (111.19 * np.cos(np.radians(LAT0))),
                               "ALTITUDE": -100.0, "AZIMUTH": 0, "DIP": 0})
        return self.processor(plane_wave(x, y, slowness, backazimuth), coords=coords)

    def test_bent_cable_recovers_back_azimuth_and_slowness(self):
        p = self.l_shaped(0.5, 225.0)                              # 2 km/s from the south-west
        table = p.beamform(2, 10, win_len_s=4, slowness_max=1.0, slowness_step=0.02)
        self.assertIs(table, p.beamforming)
        self.assertGreater(len(table), 10)
        self.assertAlmostEqual(table["backazimuth"].median(), 225.0, delta=3)
        self.assertAlmostEqual(table["slowness"].median(), 0.5, delta=0.03)
        self.assertAlmostEqual(table["velocity"].median(), 2.0, delta=0.15)
        self.assertTrue(((table["rel_power"] > 0.8) & (table["rel_power"] <= 1)).all())
        self.assertNotIn("cable_slowness", table.columns)
        self.assertEqual(table.attrs["method"], "bartlett")

    def test_capon_runs(self):
        # ObsPy's Capon uses one snapshot per frequency (a rank-one covariance), so only
        # its output, not its accuracy, is checked
        table = self.l_shaped(0.5, 225.0).beamform(2, 10, win_len_s=4, method="capon", write=False)
        self.assertEqual(table.attrs["method"], "capon")
        self.assertTrue(np.isfinite(table[["rel_power", "backazimuth", "slowness"]].to_numpy()).all())
        self.assertTrue(((table["backazimuth"] >= 0) & (table["backazimuth"] < 360)).all())

    def test_straight_cable_gives_the_signed_slowness_along_it(self):
        x = np.arange(30) * 0.02
        for back, sign in ((270.0, 1), (90.0, -1)):              # travelling east / west
            with self.subTest(backazimuth=back):
                p = self.processor(plane_wave(x, np.zeros(30), 0.4, back), first_channel=0, dx=20.0)
                table = p.beamform(2, 10, win_len_s=4, slowness_max=1.0, geometry="line", write=False)
                self.assertAlmostEqual(table["cable_slowness"].median(), sign * 0.4, delta=0.04)
                self.assertIsNone(p.beamforming_file)

    def test_file_plot_and_missing_coordinates(self):
        p = self.l_shaped(0.5, 225.0)
        coords = pd.read_csv(os.path.join(self.tmp.name, "c.csv")).iloc[2:]   # 100, 101 missing
        coords.to_csv(os.path.join(self.tmp.name, "c.csv"), index=False)
        pkg.coords.clear_coords_cache()
        with LogCapture() as logs:
            table = p.beamform(2, 10, win_len_s=4)
        self.assertTrue(logs.has("2 of 24 channels have no coordinates", "WARNING"))
        self.assertEqual(table.attrs["channels"], "22 (102-123)")
        self.assertEqual(p.beamforming_file, os.path.join(self.tmp.name, "BF", "EV_1_beam_bartlett_2-10Hz.csv"))
        back = bf.read_beamforming(p.beamforming_file)
        np.testing.assert_allclose(back["slowness"], table["slowness"], rtol=1e-5)
        self.assertIsInstance(back.index, pd.DatetimeIndex)
        fig = p.plot_beamforming(show=False)
        self.assertEqual(len(fig.axes), 5)                         # 4 panels + colour bar
        self.assertEqual(fig.axes[0].get_title(), "EV 1  bartlett beamforming  2-10 Hz")
        self.assertEqual(sorted(os.path.basename(f) for f in glob.glob(os.path.join(self.tmp.name, "FIG", "*"))),
                         ["EV_1_beam.pdf", "EV_1_beam.png"])
        fig = bf.plot_beamforming(p.beamforming_file, show=False)
        self.assertEqual(fig.axes[2].get_ylabel(), "Back azimuth (°)")

    def test_maps_and_2d_plots(self):
        p = self.l_shaped(0.5, 225.0)
        table = p.beamform(2, 10, win_len_s=4)
        maps = p.beamforming_maps
        self.assertEqual(maps.power.shape, (len(table), 101, 101))
        self.assertEqual((maps.slowness_x[0], maps.slowness_x[-1]), (-1.0, 1.0))
        self.assertTrue(maps.times.equals(table.index))
        self.assertEqual(maps.meta["method"], "bartlett")
        # the map peak of each window is the table's slowness vector
        ix, iy = np.unravel_index(np.argmax(maps.power[0]), maps.power[0].shape)
        self.assertAlmostEqual(float(np.hypot(maps.slowness_x[ix], maps.slowness_y[iy])), table["slowness"].iloc[0], places=6)
        npz = os.path.splitext(p.beamforming_file)[0] + ".npz"
        back = bf.BeamMaps.load(npz)
        np.testing.assert_array_equal(back.power, maps.power)
        self.assertTrue(back.times.equals(maps.times))
        self.assertEqual((back.geometry, back.meta["band"]), ("coords", "2-10 Hz"))

        fig = p.plot_beamforming_map(show=False)
        ax = fig.axes[0]
        self.assertIn("mean of", ax.get_title())
        peak = [ln for ln in ax.get_lines() if ln.get_marker() == "+"][0]
        x, y = peak.get_xdata()[0], peak.get_ydata()[0]
        self.assertLess(x, 0)                                      # source to the south-west
        self.assertLess(y, 0)
        self.assertIn("back azimuth 22", peak.get_label())
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "FIG", "EV_1_beam_map.png")))
        fig = bf.plot_beamforming_map(npz, window=2, show=False)
        self.assertIn("window 2", fig.axes[0].get_title())
        fig = bf.plot_beamforming_map(maps, window=str(maps.times[3]), show=False)
        self.assertIn("window 3", fig.axes[0].get_title())
        with self.assertRaises(IndexError):
            bf.plot_beamforming_map(maps, window=999, show=False)

    def test_line_map_and_no_maps(self):
        x = np.arange(30) * 0.02
        p = self.processor(plane_wave(x, np.zeros(30), 0.4, 270.0), first_channel=0, dx=20.0)
        p.beamform(2, 10, win_len_s=4, geometry="line", write=False)
        self.assertEqual(p.beamforming_maps.power.shape[2], 1)
        fig = p.plot_beamforming_map(show=False)
        ax = fig.axes[0]
        self.assertEqual(ax.images[0].get_array().shape, (101, len(p.beamforming)))
        self.assertAlmostEqual(np.median(ax.get_lines()[0].get_ydata()), 0.4, delta=0.03)
        p.beamform(2, 10, win_len_s=4, geometry="line", write=False, keep_maps=False)
        self.assertIsNone(p.beamforming_maps)
        with LogCapture():
            self.assertIsNone(p.plot_beamforming_map(show=False))

    def test_errors(self):
        p = self.l_shaped(0.5, 225.0)
        with self.assertRaisesRegex(ValueError, "0 < freqmin < freqmax"):
            p.beamform(10, 2)
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            p.beamform(2, 80)
        with self.assertRaisesRegex(ValueError, "method"):
            p.beamform(2, 10, method="music")
        with self.assertRaisesRegex(ValueError, "geometry"):
            p.beamform(2, 10, geometry="ring")
        with self.assertRaisesRegex(ValueError, "shorter than one window"):
            p.beamform(2, 10, win_len_s=100)
        p.dfdas = None
        with LogCapture():
            self.assertIsNone(p.beamform(2, 10))
            p.beamforming = None
            self.assertIsNone(p.plot_beamforming(show=False))


class Helpers(unittest.TestCase):
    def test_map_memory(self):
        # 10 s, 2 s windows every 1 s: 9 windows of 101 x 101 float32
        self.assertEqual(bf.maps_bytes(10, 2, 0.5, 1.0, 0.02, "coords"), 9 * 101 * 101 * 4)
        self.assertEqual(bf.maps_bytes(10, 2, 0.5, 1.0, 0.02, "line"), 9 * 101 * 4)

    def test_steering_size(self):
        # 1 s at 100 Hz -> nfft 128, df 0.78125 Hz: bins 3..13 = 11 frequencies
        self.assertEqual(bf.steering_bytes(10, 100.0, 1.0, 2.0, 10.0, 101), 11 * 101 * 10 * 16)


if __name__ == "__main__":
    unittest.main()
