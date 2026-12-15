"""Event map (cartopy): the extent, reading elevation grids, and the drawing when cartopy is installed."""
import importlib.util
import math
import os
import tempfile
import unittest

import numpy as np
from scipy.io import netcdf_file

from _support import package

pkg = package()
maps = pkg.maps

try:
    HAVE_CARTOPY = importlib.util.find_spec("cartopy") is not None
except (ImportError, ValueError):
    HAVE_CARTOPY = False
try:                                                    # the tests may have put in an empty stand-in
    import h5py
    HAVE_H5PY = hasattr(h5py, "__version__")
except ImportError:
    HAVE_H5PY = False


def km_width(extent):
    lat_mid = (extent[2] + extent[3]) / 2
    return (extent[1] - extent[0]) * math.cos(math.radians(lat_mid))


class Extent(unittest.TestCase):
    def test_all_points_are_inside_with_a_margin(self):
        extent = maps.map_extent([-16.9, -16.2], [31.5, 32.7])
        self.assertLess(extent[0], -16.9)
        self.assertGreater(extent[1], -16.2)
        self.assertLess(extent[2], 31.5)
        self.assertGreater(extent[3], 32.7)

    def test_a_north_south_line_gives_a_landscape_map(self):
        extent = maps.map_extent([-16.6, -16.6], [31.0, 33.0])
        self.assertAlmostEqual(km_width(extent) / (extent[3] - extent[2]), 1.25)

    def test_a_single_point_gets_the_minimum_span(self):
        extent = maps.map_extent([-16.0], [32.0], min_span=2.0)
        self.assertAlmostEqual(extent[3] - extent[2], 2.0)
        self.assertAlmostEqual(np.mean(extent[:2]), -16.0)

    def test_latitudes_stay_inside_mercator(self):
        extent = maps.map_extent([0.0], [84.5], min_span=4.0)
        self.assertLessEqual(extent[3], 85.0)

    def test_no_points_is_an_error(self):
        with self.assertRaises(ValueError):
            maps.map_extent([], [])


class Grids(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lon = np.arange(-20.0, -10.0 + 1e-9, 0.5)
        self.lat = np.arange(30.0, 35.0 + 1e-9, 0.5)
        self.z = (self.lat[:, None] * 100 + self.lon[None, :]).astype("f4")   # rows: lat, columns: lon

    def write_netcdf3(self, lon=None, names=("lon", "lat", "elevation"), fill=None):
        path = os.path.join(self.tmp.name, "grid.nc")
        lon = self.lon if lon is None else lon
        with netcdf_file(path, "w") as f:
            f.createDimension("x", lon.size)
            f.createDimension("y", self.lat.size)
            f.createVariable(names[0], "d", ("x",))[:] = lon
            f.createVariable(names[1], "d", ("y",))[:] = self.lat
            z = f.createVariable(names[2], "f", ("y", "x"))
            data = self.z.copy()
            if fill is not None:
                z._FillValue = fill
                data[0, 0] = fill
            z[:] = data
        return path

    def test_the_part_inside_the_extent_is_read(self):
        lon, lat, z = maps.read_grid(self.write_netcdf3(), [-15.0, -13.0, 31.0, 32.0])
        np.testing.assert_array_equal(lon, [-15.0, -14.5, -14.0, -13.5, -13.0])
        np.testing.assert_array_equal(lat, [31.0, 31.5, 32.0])
        self.assertEqual(z.shape, (3, 5))
        self.assertEqual(z[0, 0], 31.0 * 100 - 15.0)

    def test_gmt_style_names_are_found(self):
        lon, lat, z = maps.read_grid(self.write_netcdf3(names=("x", "y", "z")), [-15.0, -13.0, 31.0, 32.0])
        self.assertEqual(z.shape, (3, 5))

    def test_large_grids_are_decimated(self):
        lon, lat, z = maps.read_grid(self.write_netcdf3(), [-20.0, -10.0, 30.0, 35.0], max_size=5)
        self.assertLessEqual(max(z.shape), 5)
        self.assertEqual(z[0, 0], self.z[0, 0])

    def test_longitudes_0_360_are_shifted(self):
        lon, _, z = maps.read_grid(self.write_netcdf3(lon=self.lon + 360.0), [-15.0, -14.0, 31.0, 31.5])
        np.testing.assert_array_equal(lon, [-15.0, -14.5, -14.0])
        self.assertEqual(z[0, 0], 31.0 * 100 - 15.0)

    def test_fill_values_become_nan(self):
        _, _, z = maps.read_grid(self.write_netcdf3(fill=-32767.0), [-20.0, -19.0, 30.0, 31.0])
        self.assertTrue(np.isnan(z[0, 0]))
        self.assertFalse(np.isnan(z[0, 1]))

    def test_a_grid_outside_the_extent_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "does not cover"):
            maps.read_grid(self.write_netcdf3(), [0.0, 1.0, 31.0, 32.0])

    def test_missing_variables_are_named(self):
        with self.assertRaisesRegex(KeyError, "elevation, z"):
            maps.read_grid(self.write_netcdf3(names=("lon", "lat", "depth")), [-15.0, -13.0, 31.0, 32.0])

    @unittest.skipUnless(HAVE_H5PY, "h5py not installed")
    def test_netcdf4_grids_are_read_with_h5py(self):
        import h5py
        path = os.path.join(self.tmp.name, "gebco.nc")
        with h5py.File(path, "w") as f:
            f["lon"], f["lat"], f["elevation"] = self.lon, self.lat, self.z.astype("i2")
        lon, lat, z = maps.read_grid(path, [-15.0, -13.0, 31.0, 32.0])
        self.assertEqual(z.shape, (3, 5))


class Colours(unittest.TestCase):
    def test_the_colour_changes_at_sea_level(self):
        cmap = maps.elevation_cmap()
        below, above = np.array(cmap(0.4985)[:3]), np.array(cmap(0.5)[:3])
        self.assertGreater(below[2], below[1])            # blue just below sea level
        self.assertGreater(above[1], above[2])            # green just above


class Drawing(unittest.TestCase):
    EQ = dict(latitude=31.51, longitude=-16.21, depth=10.0, magnitude=2.7)

    @unittest.skipIf(HAVE_CARTOPY, "cartopy is installed")
    def test_without_cartopy_it_is_an_import_error(self):
        with self.assertRaises(ImportError):
            maps.plot_event_map("x", self.EQ, show=False)

    @unittest.skipUnless(HAVE_CARTOPY, "cartopy not installed")
    def test_the_map_is_written_in_every_format(self):
        import matplotlib
        matplotlib.use("Agg")
        with tempfile.TemporaryDirectory() as tmp:
            grid = Grids("test_the_part_inside_the_extent_is_read")
            grid.setUp()
            self.addCleanup(grid.tmp.cleanup)
            base = os.path.join(tmp, "out", "EV_map")
            written = maps.plot_event_map(
                base, self.EQ, stations={"FIMU": (32.3, -16.63)},
                cable=([32.64, 32.49, 32.30], [-16.95, -16.92, -16.63]),
                grid_path=grid.write_netcdf3(), title="EV", show=False)
            self.assertEqual(written, [base + ".pdf", base + ".png"])
            self.assertTrue(all(os.path.getsize(p) > 0 for p in written))


if __name__ == "__main__":
    unittest.main()
