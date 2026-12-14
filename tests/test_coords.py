"""Coordinates: the CSV is read once, edits are noticed, and lookups behave as documented."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from _support import package

pkg = package()
coords = pkg.coords


class CoordinateLookups(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv = os.path.join(self.tmp.name, "c.csv")
        pd.DataFrame({
            "CHANNEL": [1, 2, 3, 3], "LATITUDE": [1.0, 2.0, 3.0, 99.0], "LONGITUDE": [4.0, 5.0, 6.0, 99.0],
            "ALTITUDE": [10.4, 20.6, 30.0, 99.0], "AZIMUTH": [-90, 45, 0, 5], "DIP": [0, 1, 2, 3],
        }).to_csv(self.csv, index=False)
        self.gp = {"path_params": {"coords_path": self.tmp.name, "coords_DAS": "c.csv"}}
        coords.clear_coords_cache()
        self.addCleanup(coords.clear_coords_cache)

    def test_csv_is_read_once_for_many_lookups(self):
        with mock.patch.object(coords.pd, "read_csv", wraps=pd.read_csv) as read_csv:
            for _ in range(200):
                for channel in (1, 2, 3):
                    coords.get_coordinates(channel, self.gp)
            coords.get_azimuth_dip(1, self.gp)
        self.assertEqual(read_csv.call_count, 1)

    def test_editing_the_file_is_noticed(self):
        self.assertEqual(coords.get_coordinates(1, self.gp)[0], 1.0)
        df = pd.read_csv(self.csv)
        df.loc[df.CHANNEL == 1, "LATITUDE"] = 50.0
        df.to_csv(self.csv, index=False)
        os.utime(self.csv, ns=(1, 2 * 10**18))           # a different modification time
        self.assertEqual(coords.get_coordinates(1, self.gp)[0], 50.0)

    def test_clear_cache_forces_a_reread(self):
        coords.get_coordinates(1, self.gp)
        with mock.patch.object(coords.pd, "read_csv", wraps=pd.read_csv) as read_csv:
            coords.get_coordinates(1, self.gp)
            self.assertEqual(read_csv.call_count, 0)
            coords.clear_coords_cache()
            coords.get_coordinates(1, self.gp)
            self.assertEqual(read_csv.call_count, 1)

    def test_values_and_rounding(self):
        self.assertEqual(coords.get_coordinates(2, self.gp), (2.0, 5.0, 21.0))   # altitude rounded to metres

    def test_first_row_wins_for_a_repeated_channel(self):
        self.assertEqual(coords.get_coordinates(3, self.gp)[0], 3.0)

    def test_unknown_channel_gets_the_documented_default_or_raises_when_strict(self):
        self.assertEqual(coords.get_coordinates(99, self.gp), (32.64441, -16.94396, 20))
        with self.assertRaises(KeyError):
            coords.get_coordinates(99, self.gp, strict=True)

    def test_roi_lookup_needs_the_column(self):
        with self.assertRaises(KeyError):
            coords.get_coordinates(1, self.gp, roi_channel=True)

    def test_azimuth_is_made_positive_and_unknown_channel_is_zero(self):
        self.assertEqual(coords.get_azimuth_dip(1, self.gp), (270, 0))
        self.assertEqual(coords.get_azimuth_dip(2, self.gp), (45, 1))
        self.assertEqual(coords.get_azimuth_dip(99, self.gp), (0, 0))


class StationNames(unittest.TestCase):
    def test_encoding_uses_the_remaining_digits_of_five(self):
        self.assertEqual(coords.encode_station_name("D", 12345, {}), "D1234")
        self.assertEqual(coords.encode_station_name("DA", "12345", {}), "DA123")
        self.assertEqual(coords.encode_station_name("D", 5, {}), "D0000")


class DegradeCoordinates(unittest.TestCase):
    def test_result_stays_within_the_error_radius_and_precision(self):
        np.random.seed(0)
        for _ in range(200):
            lat, lon = coords.degrade_coordinates(32.6, -16.9, precision=3, error_metres=200)
            self.assertLessEqual(abs(lat - 32.6), 200 / 111111.0 + 5e-4)
            self.assertLessEqual(abs(lon + 16.9), 200 / (111111.0 * np.cos(np.radians(32.6))) + 5e-4)
            self.assertEqual(round(lat, 3), lat)
            self.assertEqual(round(lon, 3), lon)

    def test_zero_error_only_rounds(self):
        self.assertEqual(coords.degrade_coordinates(32.64441, -16.94396, precision=2, error_metres=0), (32.64, -16.94))


if __name__ == "__main__":
    unittest.main()


class Earthquakes(unittest.TestCase):
    EQ = dict(latitude=32.0, longitude=-17.0, depth=10.0, magnitude=3.0)

    def test_the_earthquake_dict_is_returned_as_given(self):
        self.assertIs(coords.get_earthquake({"earthquake": self.EQ}), self.EQ)

    def test_events_without_one_are_not_earthquakes(self):
        for info in (None, {}, {"type": "whales", "latitude": 1.0}, {"mode": "seismic"}):
            with self.subTest(info=info):
                self.assertIsNone(coords.get_earthquake(info))
                self.assertEqual(coords.missing_earthquake_fields(info or {}), [])

    def test_the_old_flat_layout_is_still_read(self):
        info = dict(self.EQ, type="seismic", local=False)
        self.assertTrue(coords.is_legacy_earthquake(info))
        self.assertEqual(coords.get_earthquake(info), dict(self.EQ, local=False))
        self.assertFalse(coords.is_legacy_earthquake(dict(info, earthquake=self.EQ)))

    def test_missing_and_empty_fields_are_reported(self):
        info = {"earthquake": dict(latitude=1.0, longitude=" ", magnitude=None)}
        self.assertEqual(coords.missing_earthquake_fields(info), ["longitude", "depth", "magnitude"])

    def test_travel_times_refuse_an_event_that_is_not_an_earthquake(self):
        with self.assertRaises(ValueError):
            coords.get_travel_times("EV", {"sources": {"EV": {"start_time": "x"}}}, 0.0, 0.0)
