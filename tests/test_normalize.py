"""normalize_traces: rms and std scaling per channel, bad traces, metadata."""
import unittest

import numpy as np

from _support import LogCapture, package
from fakes import das_frame

pkg = package()
dp = pkg.das_processor


def processor(frame):
    p = dp.DASProcessor.__new__(dp.DASProcessor)
    p.__dict__.update(dfdas=frame)
    return p


class NormalizeTraces(unittest.TestCase):
    def test_rms_makes_every_trace_unit_rms(self):
        frame = das_frame(n_ch=4, n_s=200, first_channel=100, step=2)
        frame[102] *= 50.0
        p = processor(frame)
        self.assertTrue(p.normalize_traces())
        data = p.dfdas.to_numpy(dtype=float)
        np.testing.assert_allclose(np.sqrt(np.mean(data ** 2, axis=0)), 1.0, rtol=1e-5)
        self.assertEqual(list(p.dfdas.columns), [100, 102, 104, 106])
        self.assertEqual(p.dfdas.dtypes.iloc[0], np.float32)
        self.assertEqual(p.dfdas.meta["normalization"], "rms")
        self.assertEqual(p.dfdas.meta["dt"], 0.004)
        self.assertTrue(p.dfdas.index.equals(frame.index))

    def test_std_matches_pandas(self):
        frame = das_frame(n_ch=3, n_s=200)
        frame[1] += 1e-8                                   # an offset: std and rms differ
        expected = frame.astype(float) / frame.astype(float).std()
        p = processor(frame)
        p.normalize_traces(normalization_strategy="std")
        np.testing.assert_allclose(p.dfdas.to_numpy(dtype=float), expected.to_numpy(), rtol=1e-5)
        np.testing.assert_allclose(p.dfdas.std().to_numpy(), 1.0, rtol=1e-5)

    def test_dead_traces_are_left_alone(self):
        frame = das_frame(n_ch=3, n_s=50)
        frame[1] = 0.0
        frame.iloc[5, 2] = np.nan
        p = processor(frame)
        with LogCapture() as logs:
            p.normalize_traces()
        self.assertTrue(logs.has("1 of 3 traces have no rms amplitude (e.g. channel 1)", "WARNING"))
        self.assertEqual(set(p.dfdas[1]), {0.0})
        self.assertTrue(np.isnan(p.dfdas.iloc[5, 2]))      # NaN kept, ignored in the scale
        rest = p.dfdas[2].drop(p.dfdas.index[5]).to_numpy(dtype=float)
        self.assertAlmostEqual(float(np.sqrt(np.mean(rest ** 2))), 1.0, places=4)

    def test_unknown_strategy_and_no_data(self):
        with self.assertRaisesRegex(ValueError, "normalization_strategy must be one of"):
            processor(das_frame()).normalize_traces("max")
        with LogCapture():
            self.assertFalse(processor(None).normalize_traces())


if __name__ == "__main__":
    unittest.main()
