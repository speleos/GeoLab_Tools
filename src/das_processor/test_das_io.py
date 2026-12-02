"""Loading DAS files (against a fake HDF5 layer), legacy metadata repair and file discovery."""
import calendar
import copy
import datetime as dt
import os
import random
import tempfile
import time
import unittest
import warnings

import numpy as np

from _support import LogCapture, package, patched
from fakes import H5Registry, das_meta

pkg = package()
io = pkg.das_io


class LoaderCase(unittest.TestCase):
    """A temporary directory, a fake file registry and the patches to use them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = H5Registry()
        self.rng = np.random.default_rng(1)
        self.logs = LogCapture()                      # keeps the loader's warnings off the test output
        self.logs.__enter__()
        self.addCleanup(self.logs.__exit__)
        patcher = patched(io, DictFile=self.registry.file_class(),
                          _fix_meta_back_compability=lambda *a, **k: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def files(self, shapes, meta=None):
        meta = meta or das_meta(shapes[0][1])
        paths, blocks = [], []
        for i, (n_samples, n_channels) in enumerate(shapes):
            path = os.path.join(self.tmp.name, f"f{len(self.registry.files)}_{i}.h5")
            data = self.rng.integers(-5000, 5000, size=(n_samples, n_channels)).astype(np.int32)
            self.registry.add(path, data, meta)
            paths.append(path)
            blocks.append(data)
        return paths, np.vstack(blocks), meta

    def load(self, paths, **kw):
        kw.setdefault("integrate", False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            frame = io.load_DAS_files(paths, **kw)
        self.caught = [(w.category, str(w.message)) for w in caught]
        return frame


class LoadValues(LoaderCase):
    def test_values_are_scaled_by_the_selected_sensitivity(self):
        paths, raw, meta = self.files([(200, 12)])
        frame = self.load(paths)
        header = meta["header"]
        expected = raw * (header["dataScale"] / header["sensitivities"][0])
        np.testing.assert_allclose(frame.values, expected, rtol=1e-5)
        self.assertEqual(frame.values.dtype, np.float32)
        self.assertEqual(frame.shape, (200, 12))

    def test_files_are_joined_in_time_and_listed_in_meta(self):
        paths, raw, meta = self.files([(200, 12), (150, 12), (100, 12)])
        frame = self.load(paths)
        self.assertEqual(frame.shape, (450, 12))
        np.testing.assert_allclose(frame.values, raw * (meta["header"]["dataScale"] / meta["header"]["sensitivities"][0]), rtol=1e-5)
        self.assertEqual(frame.meta["filepaths"], paths)

    def test_a_single_path_string_is_accepted(self):
        paths, _, _ = self.files([(50, 12)])
        self.assertEqual(self.load(paths[0]).shape, (50, 12))

    def test_sample_count_limits_the_rows(self):
        paths, raw, _ = self.files([(200, 12), (150, 12), (100, 12)])
        self.assertEqual(self.load(paths, samples=250).shape[0], 250)
        self.assertEqual(self.load(paths, samples=0).shape[0], 0)

    def test_sample_slice_and_range_across_files(self):
        paths, raw, meta = self.files([(200, 12), (150, 12), (100, 12)])
        scale = meta["header"]["dataScale"] / meta["header"]["sensitivities"][0]
        for samples in (slice(150, 420), range(150, 420)):
            with self.subTest(samples=samples):
                np.testing.assert_allclose(self.load(paths, samples=samples).values, raw[150:420] * scale, rtol=1e-5)
        np.testing.assert_allclose(self.load(paths, samples=slice(30, None)).values, raw[30:] * scale, rtol=1e-5)

    def test_time_step_above_one_is_rejected(self):
        paths, _, _ = self.files([(50, 12)])
        with self.assertRaises(ValueError):
            self.load(paths, samples=slice(0, 50, 2))

    def test_channel_selections(self):
        paths, raw, meta = self.files([(60, 12)])
        scale = meta["header"]["dataScale"] / meta["header"]["sensitivities"][0]
        cases = {"slice": slice(2, 8, 2), "regular list": [2, 4, 6], "irregular list": [1, 5, 6],
                 "single": [3], "array": np.array([0, 1, 2, 3])}
        for name, selection in cases.items():
            with self.subTest(selection=name):
                columns = np.arange(12)[selection if not isinstance(selection, list) else np.array(selection)]
                np.testing.assert_allclose(self.load(paths, chIndex=selection).values,
                                           (raw * scale)[:, columns], rtol=1e-5)

    def test_regularly_spaced_channels_become_a_slice(self):
        self.assertEqual(io._normalize_channels([2, 4, 6]), slice(2, 7, 2))
        self.assertEqual(io._normalize_channels([3]), slice(3, 4, 1))
        self.assertIsInstance(io._normalize_channels([1, 5, 6]), np.ndarray)
        self.assertEqual(io._normalize_channels(None), slice(None))
        with self.assertRaises(ValueError):
            io._normalize_channels([])

    def test_complex_h5py_selection_falls_back_with_a_warning(self):
        paths, raw, meta = self.files([(120, 12)])
        frame = self.load(paths, chIndex=[1, 5, 6], samples=60)
        self.assertTrue(any("complex slices" in m for _, m in self.caught))
        scale = meta["header"]["dataScale"] / meta["header"]["sensitivities"][0]
        np.testing.assert_allclose(frame.values, (raw * scale)[:60][:, [1, 5, 6]], rtol=1e-5)

    def test_channel_outside_the_data_is_an_error(self):
        paths, _, _ = self.files([(20, 12)])
        with self.assertRaises(IndexError):
            self.load(paths, chIndex=[50])

    def test_more_than_two_dimensions_is_rejected(self):
        path = os.path.join(self.tmp.name, "cube.h5")
        self.registry.add(path, np.zeros((5, 4, 2), dtype=np.int32), das_meta(4))
        with self.assertRaises(IndexError):
            self.load([path])

    def test_missing_or_no_files(self):
        with self.assertRaises(FileNotFoundError):
            self.load([os.path.join(self.tmp.name, "nope.h5")])
        for nothing in ([], None):
            with self.subTest(value=nothing), self.assertRaises(ValueError):
                self.load(nothing)


class SensitivityModes(LoaderCase):
    def setUp(self):
        super().setUp()
        self.paths, self.raw, self.meta = self.files([(40, 12)])
        self.h = self.meta["header"]

    def test_row_of_the_file_sensitivities(self):
        for row in (0, 1):
            with self.subTest(row=row):
                np.testing.assert_allclose(self.load(self.paths, sensitivitySelect=row).values,
                                           self.raw * (self.h["dataScale"] / self.h["sensitivities"][row]), rtol=1e-5)

    def test_minus_one_applies_no_sensitivity(self):
        np.testing.assert_allclose(self.load(self.paths, sensitivitySelect=-1).values, self.raw * self.h["dataScale"], rtol=1e-5)

    def test_minus_two_multiplies_by_the_gauge_length(self):
        np.testing.assert_allclose(self.load(self.paths, sensitivitySelect=-2).values,
                                   self.raw * self.h["dataScale"] * self.h["gaugeLength"], rtol=1e-5)

    def test_minus_three_uses_the_user_sensitivity(self):
        user = {"sensitivity": 4.0, "sensitivityUnit": "V"}
        frame = self.load(self.paths, sensitivitySelect=-3, userSensitivity=user)
        np.testing.assert_allclose(frame.values, self.raw * self.h["dataScale"] / 4.0, rtol=1e-5)

    def test_invalid_selections(self):
        with self.assertRaises(ValueError):
            self.load(self.paths, sensitivitySelect=-3)             # no userSensitivity given
        with self.assertRaises(ValueError):
            self.load(self.paths, sensitivitySelect=-4)
        with self.assertRaises(IndexError):
            self.load(self.paths, sensitivitySelect=5)

    def test_zero_or_mismatched_sensitivities_are_rejected(self):
        for name, meta in {"zero vector": das_meta(12, sens=np.zeros((2, 12))),
                           "zero scalar": das_meta(12, sens=np.array([[0.0], [3.0]])),
                           "wrong length": das_meta(12, sens_cols=11)}.items():
            with self.subTest(case=name):
                paths, _, _ = self.files([(10, 12)], meta)
                with self.assertRaises(ValueError):
                    self.load(paths)

    def test_a_single_sensitivity_for_all_channels(self):
        meta = das_meta(12, sens=np.array([[2.0], [3.0]]))
        paths, raw, _ = self.files([(30, 12)], meta)
        np.testing.assert_allclose(self.load(paths).values, raw * (meta["header"]["dataScale"] / 2.0), rtol=1e-5)


class PostProcessing(LoaderCase):
    def test_integration_is_a_cumulative_sum_times_dt(self):
        paths, _, meta = self.files([(80, 12)])                     # rad/m/s with nm/m: integrable
        plain, integrated = self.load(paths), self.load(paths, integrate=True)
        np.testing.assert_allclose(integrated.values, np.cumsum(plain.values, axis=0) * meta["header"]["dt"], rtol=1e-4)
        self.assertEqual(integrated.meta["name"], "Strain")          # " rate" dropped from the name
        self.assertEqual(integrated.meta["unit"], "rad/nm")

    def test_data_that_is_not_differentiated_is_left_alone_with_a_warning(self):
        meta = das_meta(12, unit="rad/m")
        paths, _, _ = self.files([(30, 12)], meta)
        plain, integrated = self.load(paths), self.load(paths, integrate=True)
        np.testing.assert_allclose(integrated.values, plain.values)
        self.assertTrue(any("not differentiated" in m for _, m in self.caught))

    def test_spike_threshold_zeroes_large_samples(self):
        paths, _, _ = self.files([(80, 12)])
        plain = self.load(paths)
        threshold = float(np.percentile(np.abs(plain.values), 90))
        despiked = self.load(paths, spikeThr=threshold)
        self.assertTrue(np.all(np.abs(despiked.values[despiked.values != 0]) <= threshold * 1.0001) or
                        np.any(despiked.values == 0))
        self.assertGreater((despiked.values == 0).sum(), 0)

    def test_options_not_meant_for_this_data_type_are_ignored_with_a_warning(self):
        """dataType 2 is not time-differentiated phase: unwr, spikeThr and integrate must be
        ignored. (They used to wipe the data: the disabled spike filter was left at 0.)"""
        meta = das_meta(12, data_type=2)
        paths, _, _ = self.files([(30, 12)], meta)
        plain = self.load(paths, integrate=False)
        self.assertGreater(np.abs(plain.values).max(), 0)
        for options in ({}, dict(integrate=True), dict(unwr=True), dict(spikeThr=1.0),
                        dict(integrate=True, unwr=True, spikeThr=1.0)):
            with self.subTest(options=options):
                frame = self.load(paths, **dict(dict(integrate=False), **options))
                np.testing.assert_allclose(frame.values, plain.values)
                if options:
                    self.assertTrue(any("time differentiated phase data" in m for _, m in self.caught))

    def test_columns_are_sensor_labels_only_when_they_match_the_channel_count(self):
        paths, _, _ = self.files([(10, 12)])
        self.assertEqual(list(self.load(paths).columns)[:2], ["S0", "S1"])
        self.assertEqual(list(self.load(paths, useLabeledColumns=False).columns)[:2], [100, 101])
        mismatch, _, _ = self.files([(10, 12)], das_meta(12, sensor_len=7))
        self.assertEqual(list(self.load(mismatch).columns)[:2], [100, 101])
        with self.assertRaises(ValueError):
            self.load(mismatch, useLabeledColumns=True)

    def test_time_axis_starts_at_the_file_time(self):
        paths, _, meta = self.files([(10, 12)])
        frame = self.load(paths, samples=slice(5, None))
        start = io._utc_naive(meta["header"]["time"] + 5 * meta["header"]["dt"])
        self.assertEqual(frame.index[0], start)
        self.assertEqual(frame.meta["time"], start)


class TimeHelper(unittest.TestCase):
    def setUp(self):
        """Run in a time zone far from UTC, so a stray local-time conversion would show."""
        if not hasattr(time, "tzset"):
            self.skipTest("time zones cannot be switched on this platform")
        saved = os.environ.get("TZ")
        os.environ["TZ"] = "Pacific/Honolulu"
        time.tzset()

        def restore():
            if saved is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = saved
            time.tzset()
        self.addCleanup(restore)

    def test_unix_time_to_naive_utc(self):
        self.assertEqual(io._utc_naive(1.7e9), dt.datetime(2023, 11, 14, 22, 13, 20))
        self.assertEqual(io._utc_naive(0.5), dt.datetime(1970, 1, 1, 0, 0, 0, 500000))
        self.assertIsNone(io._utc_naive(1.7e9).tzinfo)


class LegacyMetadata(unittest.TestCase):
    """_fix_meta_back_compability fills what older file versions lack."""

    C = 2.99792458e8

    @staticmethod
    def legacy(**header):
        base = {"dt": 0.001, "time": 1.7e9, "dataType": 0}
        base.update(header)
        return {"header": base, "demodSpec": {"dTau": 2e-8, "nDiffTau": 4, "roiStart": 5, "roiEnd": 104, "roiDec": 2}}

    def test_geometry_comes_from_the_demodulator_settings(self):
        meta = self.legacy()
        io._fix_meta_back_compability(meta, 1000, 50)
        dx_fiber = 2e-8 * self.C / (2 * 1.4677)
        self.assertAlmostEqual(meta["header"]["dx"], dx_fiber / 1.0)
        self.assertAlmostEqual(meta["header"]["gaugeLength"], 4 * dx_fiber)
        self.assertEqual(meta["cableSpec"], {"fiberOverLength": 1.0, "refractiveIndex": 1.4677, "zeta": 0.78})

    def test_scaling_and_unwrapping_range_come_from_dt_and_gauge_length(self):
        meta = self.legacy(dx=10.2, gaugeLength=20.4)
        io._fix_meta_back_compability(meta, 1000, 50)
        self.assertAlmostEqual(meta["header"]["dataScale"], np.pi / 2**29 / 0.001 / 20.4)
        self.assertAlmostEqual(meta["header"]["spatialUnwrRange"], 8 * np.pi / 0.001 / 20.4)
        self.assertEqual(meta["header"]["unit"], "rad/m/s")

    def test_channels_follow_the_last_processing_step(self):
        meta = self.legacy(dx=10.2, gaugeLength=20.4)
        meta["processingChain"] = {"step-0": {"cols": {"roiStart": 10, "roiEnd": 89, "roiDec": 1}},
                                   "step-1": {"cols": {"roiStart": 20, "roiEnd": 59, "roiDec": 1}}}
        io._fix_meta_back_compability(meta, 1000, 40)
        np.testing.assert_array_equal(meta["header"]["channels"], np.arange(20, 60))
        self.assertEqual(meta["header"]["dimensionRanges"]["dimension1"]["size"], 40)

    def test_without_a_chain_the_demodulator_columns_are_used(self):
        for chain in (None, {"other": 1}, "absent"):
            with self.subTest(chain=chain):
                meta = self.legacy(dx=10.2, gaugeLength=20.4)
                if chain != "absent":
                    meta["processingChain"] = chain
                io._fix_meta_back_compability(meta, 1000, 50)
                self.assertEqual(len(meta["header"]["channels"]), 50)
                self.assertEqual(meta["header"]["channels"][0], 5)

    def test_sensitivity_defaults_from_the_laser_wavelength(self):
        for monitoring, itu in ((None, 51), ({"Laser": {"itu": "23"}}, 23), ({"Laser": {"itu": "xx"}}, 51), ({}, 51)):
            with self.subTest(itu=itu):
                meta = self.legacy(dx=10.2, gaugeLength=20.4)
                if monitoring is not None:
                    meta["monitoring"] = monitoring
                io._fix_meta_back_compability(meta, 1000, 50)
                wavelength = self.C / (190e12 + itu * 1e11)
                expected = 4 * np.pi * 0.78 * 1.4677 / wavelength
                np.testing.assert_allclose(meta["header"]["sensitivities"], [[expected]])
                self.assertEqual(list(meta["header"]["sensitivityUnits"]), ["rad/m/strain"])

    def test_legacy_single_sensitivity_becomes_arrays(self):
        meta = self.legacy(dx=10.2, gaugeLength=20.4, sensitivity=3.0, sensitivityUnit="nm/ε")
        io._fix_meta_back_compability(meta, 1000, 50)
        self.assertEqual(meta["header"]["sensitivities"].shape, (1, 1))
        self.assertNotIn("sensitivity", meta["header"])
        units = [str(u) for u in meta["header"]["sensitivityUnits"]]
        self.assertTrue(units and all("ε" not in u and "strain" in u for u in units), units)   # ε spelled out

    def test_experiment_is_renamed_and_sensor_type_defaulted(self):
        meta = self.legacy(dx=10.2, gaugeLength=20.4, exp="E1")
        io._fix_meta_back_compability(meta, 1000, 50)
        self.assertEqual(meta["header"]["experiment"], "E1")
        self.assertNotIn("exp", meta["header"])
        self.assertEqual(meta["header"]["sensorType"], ["D"])

    def test_missing_demodulator_settings_are_an_error_when_needed(self):
        meta = {"header": {"dt": 0.001}}
        with self.assertRaises(KeyError):
            io._fix_meta_back_compability(meta, 1000, 50)

    def test_a_current_format_header_is_left_as_it_is(self):
        meta = das_meta(12, sensitivity_unit="nm/m")
        meta["header"].pop("sensitivity"), meta["header"].pop("sensitivityUnit")
        meta["header"]["dimensionRanges"]["dimension1"] = {"min": np.array([0]), "max": np.array([11]),
                                                           "size": np.array([12]), "unitScale": 10.0}
        before = copy.deepcopy(meta)
        io._fix_meta_back_compability(meta, 100, 12)
        for key in ("dx", "gaugeLength", "dataScale", "spatialUnwrRange", "channels", "sensorType", "experiment"):
            np.testing.assert_array_equal(meta["header"][key], before["header"][key])

    def test_random_legacy_variants_end_up_complete_and_stable(self):
        rng = random.Random(11)
        required = ("experiment", "dx", "gaugeLength", "dataScale", "spatialUnwrRange", "dimensionRanges",
                    "channels", "sensitivities", "sensitivityUnits", "sensorType")
        done = 0
        for _ in range(300):
            header = {"dt": 0.001, "time": 1.7e9, "dataType": 0, rng.choice(["experiment", "exp"]): "E"}
            if rng.random() < .5:
                header.update(dx=10.2, gaugeLength=20.4)
            if rng.random() < .5:
                header.update(sensitivity=3.0, sensitivityUnit=rng.choice(["nm/ε", "NA", "rad/m/ε"]))
            if rng.random() < .4:
                header["unit"] = rng.choice(["rad/m/s", "ε·m", "μ·m"])
            meta = self.legacy(**header)
            if rng.random() < .5:
                meta["processingChain"] = {"step-0": {"cols": {"roiStart": 3, "roiEnd": 42, "roiDec": 1}}}
            io._fix_meta_back_compability(meta, 500, 40)
            for key in required:
                self.assertIn(key, meta["header"], key)
            self.assertEqual(np.atleast_2d(meta["header"]["sensitivities"]).ndim, 2)
            channels = np.asarray(meta["header"]["channels"])
            self.assertTrue(np.all(np.diff(channels) > 0), "channels must be sorted and unique")
            self.assertNotIn("ε", meta["header"].get("unit", ""))
            done += 1
        self.assertEqual(done, 300)


class FindFiles(unittest.TestCase):
    """find_DAS_files on a real directory tree with fake file headers."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = H5Registry()
        self.calls = []

        def get_data_indexes(filepaths, time_range, channels, show):
            self.calls.append((time_range, channels, show))
            return "CH", "SAMPLES"

        patcher = patched(io, DictFile=self.registry.file_class(), get_data_indexes=get_data_indexes)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = os.path.join(self.tmp.name, "exp")
        for hms in ("115950", "120000", "120010", "120020", "120030", "235950"):
            self.add(f"{self.root}/20260101/dphi/{hms}.hdf5", "20260101", hms)
        open(f"{self.root}/20260101/dphi/junk.txt", "w").close()          # not a data file name
        for hms in ("120000", "120010"):
            self.add(f"{self.root}/20260101/other/{hms}.hdf5", "20260101", hms)
        for hms in ("000000", "000010", "120000"):
            self.add(f"{self.root}/20260102/dphi/{hms}.hdf5", "20260102", hms)
        # named 12:00:40 but the header says 12:01:20: the header decides
        self.add(f"{self.root}/20260101/dphi/120040.hdf5", "20260101", "120040", offset=100.0)
        os.makedirs(f"{self.root}/notes")
        self.flat = os.path.join(self.tmp.name, "flat")
        for hms in ("115955", "120000", "120010", "120020", "120030"):
            self.add(f"{self.flat}/{hms}.hdf5", "20260303", hms)

    def add(self, path, date, hms, offset=0.4):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        moment = dt.datetime.strptime(date + hms, "%Y%m%d%H%M%S")
        self.registry.add(path, None, None, time=calendar.timegm(moment.timetuple()) + offset)

    def find(self, path, start, duration, **kw):
        self.calls.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            paths, ch, samples = io.find_DAS_files(path, start, duration, **kw)
        self.warned = [str(w.message) for w in caught if w.category is UserWarning]
        return [os.path.relpath(p, self.tmp.name).replace(os.sep, "/") for p in paths]

    def test_files_overlapping_the_window(self):
        found = self.find(self.root, dt.datetime(2026, 1, 1, 12, 0, 5), 25)
        self.assertEqual(found, ["exp/20260101/dphi/120000.hdf5", "exp/20260101/dphi/120010.hdf5",
                                 "exp/20260101/dphi/120020.hdf5"])
        self.assertEqual(self.calls, [((0.0, 25.0), None, True)])

    def test_a_time_of_day_string_is_placed_on_the_first_date(self):
        self.assertEqual(self.find(self.root, "120005", 25),
                         self.find(self.root, dt.datetime(2026, 1, 1, 12, 0, 5), 25))

    def test_a_window_can_span_midnight(self):
        self.assertEqual(self.find(self.root, dt.datetime(2026, 1, 1, 23, 59, 40), 40),
                         ["exp/20260101/dphi/235950.hdf5", "exp/20260102/dphi/000000.hdf5",
                          "exp/20260102/dphi/000010.hdf5"])

    def test_full_date_string_and_timedelta_duration(self):
        self.assertEqual(self.find(self.root, "20260102 000000", dt.timedelta(seconds=30)),
                         ["exp/20260102/dphi/000000.hdf5", "exp/20260102/dphi/000010.hdf5"])

    def test_the_header_time_overrides_the_file_name(self):
        found = self.find(self.root, dt.datetime(2026, 1, 1, 12, 0, 35), 20)
        self.assertNotIn("exp/20260101/dphi/120040.hdf5", found)

    def test_datatype_folder(self):
        self.assertEqual(self.find(self.root, dt.datetime(2026, 1, 1, 12, 0, 0), 15, datatype="other"),
                         ["exp/20260101/other/120000.hdf5", "exp/20260101/other/120010.hdf5"])

    def test_path_may_point_inside_the_experiment(self):
        expected = ["exp/20260101/dphi/120000.hdf5", "exp/20260101/dphi/120010.hdf5", "exp/20260101/dphi/120020.hdf5"]
        self.assertEqual(self.find(f"{self.root}/20260101", "120005", 25), expected)
        self.assertEqual(self.find(f"{self.root}/20260101/dphi", "120005", 25), expected)
        self.assertEqual(self.find(f"{self.root}/20260101/other", "120000", 15),
                         ["exp/20260101/other/120000.hdf5", "exp/20260101/other/120010.hdf5"])

    def test_a_folder_of_files_without_dates(self):
        self.assertEqual(self.find(self.flat, "120005", 25),
                         ["flat/115955.hdf5", "flat/120000.hdf5", "flat/120010.hdf5", "flat/120020.hdf5"])
        self.assertEqual(self.find(self.flat, dt.datetime(2026, 3, 3, 12, 0, 5), 25), [])   # real date: no match
        self.assertTrue(self.warned)

    def test_starting_inside_a_file_gives_the_offset_into_it(self):
        found = self.find(self.root, dt.datetime(2026, 1, 1, 12, 0, 13), 20, load_file_from_start=False)
        self.assertEqual(found[0], "exp/20260101/dphi/120010.hdf5")
        (start, stop), _, _ = self.calls[0]
        self.assertAlmostEqual(start, 2.6)               # 12:00:13 minus the 12:00:10.4 header time
        self.assertAlmostEqual(stop, 22.6)

    def test_channels_and_header_flag_are_passed_on(self):
        self.find(self.root, "120005", 25, channels=slice(3, 9), show_header_info=False)
        self.assertEqual(self.calls[0][1:], (slice(3, 9), False))

    def test_no_files_warns_and_returns_nothing(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = io.find_DAS_files(self.root, dt.datetime(2026, 1, 1, 5, 0, 0), 10)
        self.assertEqual(result, ([], None, None))
        self.assertTrue(any("did not find any files" in str(w.message) for w in caught))

    def test_missing_path_and_bad_start(self):
        with self.assertRaises(FileNotFoundError):
            io.find_DAS_files(os.path.join(self.tmp.name, "nope"), dt.datetime(2026, 1, 1), 10)
        with self.assertRaises(ValueError):
            io.find_DAS_files(self.root, "garbage", 10)


if __name__ == "__main__":
    unittest.main()
