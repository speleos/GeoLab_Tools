"""Filter design, anti-alias filtering and the int32 scaling safety checks."""
import unittest

import numpy as np

from _support import LogCapture, package
from fakes import FakeTrace

pkg = package()
filters, scaling = pkg.filters, pkg.scaling


class Int32Scaling(unittest.TestCase):
    def test_returns_the_scaled_peak(self):
        peak = scaling.check_int32_scaling(np.array([1e-6, -2e-6]), 1e12)
        self.assertAlmostEqual(peak, 2e6)

    def test_overflow_is_an_error_before_any_conversion(self):
        with self.assertRaises(OverflowError):
            scaling.check_int32_scaling(np.array([1.0]), 1e12)

    def test_nan_or_inf_is_an_error(self):
        for bad in (np.nan, np.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scaling.check_int32_scaling(np.array([1e-9, bad]), 1e12)

    def test_tiny_dynamic_range_only_warns(self):
        with LogCapture() as logs:
            scaling.check_int32_scaling(np.array([1e-12]), 1e12)       # peak of 1 count
        self.assertTrue(logs.has("little dynamic range", "WARNING"))

    def test_scale_tables_agree(self):
        """Every resolution that scales the data also has a StationXML description."""
        self.assertEqual(set(scaling.INT32_SCALES), set(scaling._INT32_STAGE_TEXT))
        self.assertEqual(scaling.INT32_MAX, 2**31 - 1)


class DecimationFilters(unittest.TestCase):
    def test_fir_is_symmetric_with_unit_dc_gain(self):
        for factor in (2, 5, 10):
            with self.subTest(factor=factor):
                fir = filters.design_decimation_fir(factor)
                self.assertEqual(len(fir), 20 * factor + 1)
                np.testing.assert_allclose(fir, fir[::-1])
                self.assertAlmostEqual(fir.sum(), 1.0, places=6)

    def test_chebyshev_coefficients_are_stable_and_low_order(self):
        for ratio in (2, 4, 8):
            with self.subTest(ratio=ratio):
                b, a = filters.get_cheby2_coeffs(nyquist=100.0, freqmax=100.0 / ratio)
                self.assertLessEqual(len(a) - 1, 12)
                self.assertTrue(np.all(np.abs(np.roots(a)) < 1))

    def test_effective_fir_of_the_zero_phase_filter(self):
        b, a = filters.get_cheby2_coeffs(100.0, 25.0)
        fir = filters.zerophase_effective_fir(b, a)
        self.assertEqual(len(fir) % 2, 1)
        np.testing.assert_allclose(fir, fir[::-1], atol=1e-12)
        self.assertAlmostEqual(fir.sum(), 1.0, places=3)

    def test_lowpass_keeps_low_frequencies_removes_high_and_adds_no_delay(self):
        fs, n = 200.0, 4000
        t = np.arange(n) / fs
        low, high = np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 80 * t)
        trace = FakeTrace(low + high, fs)
        filters.zerophase_chebyshev_lowpass_filter(trace, freqmax=20.0)
        core = slice(500, -500)                                      # away from the edges
        np.testing.assert_allclose(trace.data[core], low[core], atol=0.02)
        lag = np.argmax(np.correlate(trace.data[core], low[core], "full")) - (len(low[core]) - 1)
        self.assertEqual(lag, 0)


if __name__ == "__main__":
    unittest.main()
