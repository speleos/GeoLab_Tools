"""Spatial decimation: decimate_channels keeps every n-th trace, with its channel number."""
import unittest

import numpy as np

from _support import LogCapture, package
from fakes import das_frame

pkg = package()
dp = pkg.das_processor


class DecimateChannels(unittest.TestCase):
    def processor(self):
        """12 channels, fibre channels 30000-30220 in steps of 20, 1.0213 m apart."""
        frame = das_frame(n_ch=12, n_s=400, dt_s=0.01, dx=1.0213, first_channel=30000, step=20,
                          amplitude=1.0)
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event="EV", dfdas=frame, dfdas_offsets=frame.columns.to_numpy(),
                          mseed_stream="STREAM")
        return p

    def test_every_nth_trace_with_its_channel_number(self):
        p = self.processor()
        before = p.dfdas.copy()
        with LogCapture() as logs:
            out = p.decimate_channels(4)
        self.assertIs(out, p.dfdas)
        self.assertEqual(type(out).__name__, "DASDataFrame")
        self.assertEqual(list(out.columns), [30000, 30080, 30160])
        for ch in out.columns:
            np.testing.assert_array_equal(out[ch].to_numpy(), before[ch].to_numpy())
        self.assertTrue((out.index == before.index).all())
        self.assertEqual((out.meta["dx"], out.meta["dt"], out.meta["channel_decimation"]), (1.0213, 0.01, 4))
        self.assertEqual(tuple(out.meta["dimensionSizes"]), out.shape)
        self.assertEqual(list(p.dfdas_offsets), [30000, 30080, 30160])
        self.assertIsNone(p.mseed_stream)
        self.assertTrue(logs.has("Kept one channel in 4, from 30000: 12 -> 3 channels; trace spacing 81.704 m",
                                 "INFO"))

    def test_first_channel_and_repeated_decimation(self):
        p = self.processor()
        p.decimate_channels(factor=4, first=30020)
        self.assertEqual(list(p.dfdas.columns), [30020, 30100, 30180])
        p = self.processor()
        with LogCapture() as logs:
            p.decimate_channels(4, first=30027)                       # not loaded: the nearest one
        self.assertEqual(list(p.dfdas.columns), [30020, 30100, 30180])
        self.assertTrue(logs.has("Channel 30027 is not loaded: starting from the nearest channel, 30020",
                                 "WARNING"))
        p = self.processor()
        with LogCapture():
            p.decimate_channels(2)
            p.decimate_channels(3)
        self.assertEqual(list(p.dfdas.columns), [30000, 30120])
        self.assertEqual(p.dfdas.meta["channel_decimation"], 6)
        with LogCapture():
            p.decimate_channels(1)
        self.assertEqual(list(p.dfdas.columns), [30000, 30120])

    def test_the_f_k_filter_uses_the_new_spacing(self):
        p = self.processor()
        with LogCapture() as logs:
            p.decimate_channels(2)
            p.fk_filter(vmin=1400)
        self.assertTrue(logs.has("FK filter trace spacing: 40.852 m", "INFO"))

    def test_errors_and_no_data(self):
        for factor in (0, -2, 1.5, True, "2"):
            with self.subTest(factor=factor), self.assertRaisesRegex((ValueError, TypeError), "factor|not supported"):
                self.processor().decimate_channels(factor)
        p = self.processor()
        p.dfdas = None
        with LogCapture() as logs:
            self.assertFalse(p.decimate_channels(2))
        self.assertTrue(logs.has("No data loaded", "WARNING"))


if __name__ == "__main__":
    unittest.main()
