"""Baleen whale detection: the detector on synthetic data with planted calls, its inputs and
outputs, and the ``detect_whales`` process-chain step."""
import contextlib
import datetime as dt
import io
import os
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from _support import LogCapture, package, patched
from fakes import FakeStream, FakeTrace, das_frame, fake_correlate, planted_stream, whale_template

pkg = package()
whale, dp = pkg.whale, pkg.das_processor

PLANTED = (20, 50, 80)


class WhaleCase(unittest.TestCase):
    """Fakes for the ObsPy classes and cross-correlation, a scratch directory with a template."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.cwd)
        for module in (whale, dp):
            patcher = patched(module, Stream=FakeStream, Trace=FakeTrace)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patched(whale, obspy_cc=fake_correlate)
        patcher.start()
        self.addCleanup(patcher.stop)
        show = mock.patch.object(whale.plt, "show")
        self.show = show.start()
        self.addCleanup(show.stop)
        self.logs = LogCapture()
        self.logs.__enter__()
        self.addCleanup(self.logs.__exit__)
        whale._load_template.cache_clear()
        np.savetxt("FIN_100Hz.txt", whale_template(100.0))
        np.savetxt("T_50Hz.txt", whale_template(100.0)[::2])

    def detect(self, stream=None, **kw):
        kw.setdefault("template", "FIN_100Hz.txt")
        kw.setdefault("report", False)
        kw.setdefault("plot", False)
        return whale.detect_baleen_whales(planted_stream() if stream is None else stream, **kw)

    def times_of(self, result, channel=0):
        return sorted(d["time_s"] for d in result.detections if d["channel_idx"] == channel)

    def assertPlanted(self, times):
        self.assertGreaterEqual(len(times), 3, times)
        for found, planted in zip(times[:3], PLANTED):
            self.assertAlmostEqual(found, planted, delta=1.0)


class Detection(WhaleCase):
    def test_planted_calls_are_found_in_every_mode(self):
        for mode, kw in (("single", dict(channel_idx=0)), ("auto", {}), ("all", {})):
            with self.subTest(mode=mode):
                result = self.detect(detection_mode=mode, **kw)
                self.assertPlanted(self.times_of(result))

    def test_every_detection_has_the_documented_fields(self):
        detection = self.detect(detection_mode="single", channel_idx=0).detections[0]
        self.assertEqual(set(detection), {"sample", "time_s", "datetime", "corr", "shift_s", "amp_max",
                                          "signal_rms", "noise_rms", "snr", "channel_idx", "channel_label"})
        self.assertEqual(detection["channel_label"], "S0")
        self.assertGreaterEqual(detection["corr"], whale.DetectionParams().corr_thresh)
        self.assertGreater(detection["snr"], 3)
        self.assertGreater(detection["amp_max"], 0)

    def test_auto_picks_the_channel_with_the_calls_and_all_mode_covers_every_channel(self):
        self.assertEqual({d["channel_idx"] for d in self.detect(detection_mode="auto").detections}, {0})
        processed = self.detect(detection_mode="all").processed
        self.assertEqual([p["idx"] for p in processed], [0, 1])

    def test_noise_alone_gives_no_detections(self):
        result = self.detect(planted_stream(calls_at=()), detection_mode="all")
        self.assertEqual(result.detections, [])

    def test_a_template_at_another_sampling_rate_is_resampled(self):
        result = self.detect(template="T_50Hz.txt", template_fs=50, detection_mode="auto")
        self.assertPlanted(self.times_of(result))

    def test_a_channel_without_a_station_is_labelled_by_its_index(self):
        stream = planted_stream(stations=("", ""))
        result = self.detect(stream, detection_mode="single", channel_idx=0)
        self.assertEqual(result.detections[0]["channel_label"], "channel_0")

    def test_the_stream_is_not_modified(self):
        stream = planted_stream()
        before = [t.data.copy() for t in stream]
        self.detect(stream, detection_mode="all")
        for tr, original in zip(stream, before):
            np.testing.assert_array_equal(tr.data, original)

    def test_a_single_trace_is_accepted(self):
        result = self.detect(planted_stream()[0], detection_mode="single", channel_idx=0)
        self.assertPlanted(self.times_of(result))

    def test_traces_with_different_sampling_rates(self):
        rng = np.random.default_rng(1)
        low = FakeTrace(rng.normal(0, 1, 6000), 50.0, station="LOW")
        stream = FakeStream([planted_stream()[0], low])
        result = self.detect(stream, detection_mode="all")
        self.assertEqual({p["fs"] for p in result.processed}, {100.0, 50.0})

    def test_mode_and_channel_errors(self):
        with self.assertRaises(ValueError):
            self.detect(detection_mode="single")                       # no channel_idx
        with self.assertRaises(IndexError):
            self.detect(detection_mode="single", channel_idx=5)
        with self.assertRaises(ValueError):
            self.detect(detection_mode="sometimes")

    def test_the_amplitude_threshold_is_a_multiple_of_the_median_envelope(self):
        """Documented in DetectionParams: robust to strong calls, unlike a mean-based level."""
        for thresh in (3.0, 6.0):
            with self.subTest(thresh=thresh):
                p = self.detect(detection_mode="single", channel_idx=0,
                                params=whale.DetectionParams(thresh=thresh)).processed[0]
                self.assertAlmostEqual(p["thr"], thresh * np.median(np.abs(p["x_det"])))
        mean_based = 3.0 * np.mean(np.abs(p["x_det"]))
        self.assertGreater(abs(mean_based - 3.0 * np.median(np.abs(p["x_det"]))), 0.01, "the two levels differ here")

    def test_candidates_must_pass_both_the_amplitude_and_the_correlation_threshold(self):
        base = self.detect(detection_mode="auto")
        self.assertGreaterEqual(len(base.processed[0]["raw_picks"]), 3)
        impossible_corr = self.detect(detection_mode="auto", params=whale.DetectionParams(corr_thresh=1.5))
        self.assertEqual(impossible_corr.detections, [])                         # candidates found, all rejected
        self.assertGreaterEqual(len(impossible_corr.processed[0]["raw_picks"]), 3)
        huge_amplitude = self.detect(detection_mode="auto", params=whale.DetectionParams(thresh=1e6))
        self.assertEqual(len(huge_amplitude.processed[0]["raw_picks"]), 0)
        self.assertEqual(huge_amplitude.detections, [])

    def test_peaks_closer_than_min_dist_count_once(self):
        stream = planted_stream(calls_at=(20.0, 23.0, 60.0))
        near = self.detect(stream, detection_mode="auto", params=whale.DetectionParams(min_dist=8.0))
        self.assertEqual(len(near.processed[0]["raw_picks"]), 2)
        apart = self.detect(stream, detection_mode="auto", params=whale.DetectionParams(min_dist=1.0))
        self.assertEqual(len(apart.processed[0]["raw_picks"]), 3)


class TemplateHandling(WhaleCase):
    def test_template_is_read_once_for_all_channels(self):
        self.detect(detection_mode="all")
        info = whale._load_template.cache_info()
        self.assertEqual((info.misses, info.hits), (1, 1))             # two channels, one file read

    def test_a_changed_template_file_is_noticed(self):
        self.detect(detection_mode="auto")
        np.savetxt("FIN_100Hz.txt", whale_template(100.0) * 2)
        os.utime("FIN_100Hz.txt", ns=(1, 2 * 10**18))
        self.detect(detection_mode="auto")
        self.assertEqual(whale._load_template.cache_info().misses, 2)

    def test_callers_cannot_corrupt_the_cached_template(self):
        first = whale._prepare_template("FIN_100Hz.txt", 100, 100.0, 1.0)
        first[0][:] = 0
        second = whale._prepare_template("FIN_100Hz.txt", 100, 100.0, 1.0)
        self.assertGreater(np.abs(second[0]).max(), 0)

    def test_resolution_of_the_template_file(self):
        self.assertEqual(whale.resolve_template(None, "FIN_100Hz.txt", 100), "FIN_100Hz.txt")
        self.assertEqual(whale.resolve_template("Fin", None, 100), "FIN_100Hz.txt")       # case-insensitive
        with self.assertRaises(ValueError):
            whale.resolve_template(None, None, 100)
        with self.assertRaises(ValueError):
            whale.resolve_template("narwhal", None, 100)

    def test_a_missing_template_installs_the_defaults_and_raises(self):
        with mock.patch.object(whale, "init_whale_templates") as init, self.assertRaises(FileNotFoundError):
            whale.resolve_template("blue", None, 100)
        init.assert_called_once()


class Settings(unittest.TestCase):
    def test_detection_params_validate(self):
        self.assertEqual(whale.DetectionParams(band_detect=[15, 25]).band_detect, (15, 25))
        for bad in (dict(band_detect=(25, 15)), dict(band_detect=(0, 10)), dict(band_detect=(1, 2, 3)),
                    dict(env_win=0), dict(search_win_sec=-1), dict(min_dist=-1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                whale.DetectionParams(**bad)

    def test_defaults_match_the_documented_values(self):
        d = whale.DetectionParams()
        self.assertEqual((d.band_detect, d.env_win, d.thresh, d.min_dist, d.search_win_sec, d.corr_thresh),
                         ((15, 25), 0.2, 4.5, 8.0, 1.0, 0.15))
        s = whale.SpectrogramParams()
        self.assertEqual((s.source, s.fmin, s.fmax, s.nperseg, s.noverlap, s.nfft, s.dr, s.cmap),
                         ("raw", 10, 40, 1042, 900, 2048, 15, "jet"))

    def test_as_params_accepts_none_instances_and_mappings(self):
        D = whale.DetectionParams
        instance = D(thresh=3)
        self.assertEqual(whale.as_params(D, None, "d"), D())
        self.assertIs(whale.as_params(D, instance, "d"), instance)
        self.assertEqual(whale.as_params(D, {"thresh": 3}, "d"), instance)
        with self.assertRaises(ValueError) as caught:
            whale.as_params(D, {"thresh": 3, "treshold": 1}, "detection")
        self.assertIn("treshold", str(caught.exception))
        self.assertIn("valid settings", str(caught.exception))
        with self.assertRaises(TypeError):
            whale.as_params(D, [1], "detection")

    def test_validate_stream(self):
        stream = FakeStream([FakeTrace(np.zeros(5))])
        with patched(whale, Stream=FakeStream, Trace=FakeTrace):
            self.assertIs(whale.validate_stream(stream), stream)
            self.assertIsInstance(whale.validate_stream(FakeTrace(np.zeros(5))), FakeStream)
            with self.assertRaises(ValueError):
                whale.validate_stream(FakeStream())
            with self.assertRaises(TypeError):
                whale.validate_stream("not a stream")
            with self.assertRaises(ValueError):
                whale.validate_stream(FakeStream([FakeTrace(np.ma.masked_array([1.0, 2.0], [0, 1]))]))


class ReportAndFigure(WhaleCase):
    def test_report_for_one_channel_lists_the_detections(self):
        result = self.detect(detection_mode="single", channel_idx=0)
        text = whale.format_report("single", result.processed, result.detections, whale.DetectionParams())
        self.assertIn("Chosen channel label : S0", text)
        self.assertIn(f"Kept detections      : {len(result.detections)}", text)
        self.assertIn(f"Number of lines found {len(result.detections)}", text)
        for line in ("Cmax Mean:", "Shift Median:", "SNR Std:"):
            self.assertIn(line, text)

    def test_report_for_all_channels_summarises_those_with_picks(self):
        result = self.detect(detection_mode="all")
        text = whale.format_report("all", result.processed, result.detections, whale.DetectionParams())
        self.assertIn("Processed channels   : 2", text)
        self.assertIn("Channels with picks", text)

    def test_report_without_detections_says_n_a(self):
        result = self.detect(planted_stream(calls_at=()), detection_mode="auto")
        text = whale.format_report("auto", result.processed, result.detections, whale.DetectionParams())
        self.assertIn("Number of lines found 0", text)
        self.assertNotIn("Cmax", text)

    def test_the_report_is_printed_only_when_asked(self):
        for report in (True, False):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.detect(detection_mode="auto", report=report)
            self.assertEqual("Number of lines found" in buffer.getvalue(), report)

    def test_figure_is_saved_closed_and_returned(self):
        result = self.detect(detection_mode="auto", plot=True, save_path="fig.png", show=False)
        self.assertGreater(os.path.getsize("fig.png"), 5000)
        self.assertIsNotNone(result.figure)
        self.assertNotIn(result.figure.number, whale.plt.get_fignums())     # closed: no figure build-up
        self.show.assert_not_called()

    def test_show_and_no_save(self):
        result = self.detect(detection_mode="auto", plot=True, save_path=None, show=True)
        self.show.assert_called_once()
        self.assertFalse(os.path.exists("Whale_detector.png"))
        self.assertIsNotNone(result.figure)

    def test_nothing_is_drawn_or_written_when_plot_is_off(self):
        result = self.detect(detection_mode="auto", plot=False, save_path="never.png")
        self.assertIsNone(result.figure)
        self.assertFalse(os.path.exists("never.png"))

    def test_the_figure_function_does_not_save_show_or_close(self):
        result = self.detect(detection_mode="auto")
        figure = whale.plot_detections(whale._choose_plot_result(result.processed))
        self.assertIn(figure.number, whale.plt.get_fignums())
        self.show.assert_not_called()
        whale.plt.close(figure)

    def test_the_plot_channel_is_the_one_with_most_kept_detections(self):
        result = self.detect(detection_mode="all")
        self.assertEqual(whale._choose_plot_result(result.processed)["idx"], 0)


class ProcessorWrapper(WhaleCase):
    def processor(self, stream=None, dfdas="RAW", paths=True):
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.exec_params, p.mseed_stream, p.dfdas, p.event = {}, stream, dfdas, "Event 1"
        p.whale_figure = p.whale_result = None
        p.path_params = dict(figures_path=os.path.join(self.tmp.name, "figs"),
                             csv_out_path=os.path.join(self.tmp.name, "csv")) if paths else {}
        p.converted = 0

        def convert(self_, event, write=False, **kw):
            self_.converted += 1
            self_.mseed_stream = planted_stream()
            return self_.mseed_stream
        p.dfdas_to_mseed = convert.__get__(p)
        return p

    def test_baleen_whale_detector_wraps_the_function_and_keeps_the_figure(self):
        p = self.processor()
        result = p.baleen_whale_detector(stream=planted_stream(), template="FIN_100Hz.txt", detection_mode="auto",
                                         report=False, plot=True, save_path="w.png", show=False)
        self.assertIsInstance(result, list)
        self.assertPlanted(sorted(d["time_s"] for d in result))
        self.assertIsNotNone(p.whale_figure)
        self.assertIsNone(p.mseed_stream, "a supplied stream is analysed without being stored")

    def test_the_wrapper_converts_dfdas_when_no_stream_is_loaded(self):
        p = self.processor()
        p.baleen_whale_detector(event="Event 1", template="FIN_100Hz.txt", detection_mode="auto",
                                report=False, plot=False)
        self.assertEqual(p.converted, 1)

    def test_the_wrapper_needs_some_data(self):
        p = self.processor(dfdas=None)
        with self.assertRaises(ValueError):
            p.baleen_whale_detector(template="FIN_100Hz.txt", detection_mode="auto")


class ChainStep(WhaleCase):
    BASE = dict(species="fin", detection_mode="auto", detection={"band_detect": [15, 25]},
                spectrogram={"fmax": 40})

    processor = ProcessorWrapper.processor

    def run_chain(self, p, suffix="", **params):
        p.event_info = {"process_chain": [{"operation": "detect_whales", "params": dict(self.BASE, **params)}]}
        p.run_process_chain(suffix=suffix)

    def paths(self, suffix=""):
        return (os.path.join(self.tmp.name, "csv", f"Event_1_whale-detections{suffix}.csv"),
                os.path.join(self.tmp.name, "figs", f"Event_1_whale-detections{suffix}.png"))

    def test_raw_data_is_converted_detected_and_saved_per_event(self):
        p = self.processor()
        self.run_chain(p)
        csv, png = self.paths()
        self.assertEqual(p.converted, 1)
        frame = pd.read_csv(csv)
        self.assertEqual(list(frame.columns), dp.DASProcessor._WHALE_CSV_COLUMNS)
        self.assertGreaterEqual(len(frame), 3)
        self.assertTrue((frame.channel_idx == 0).all())
        self.assertPlanted(sorted(frame.time_s))
        self.assertGreater(os.path.getsize(png), 5000)
        self.show.assert_not_called()
        self.assertIs(p.whale_figure, p.whale_result.figure)

    def test_the_report_is_logged_not_printed(self):
        p = self.processor()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.run_chain(p)
        self.assertEqual(buffer.getvalue(), "")
        self.assertTrue(self.logs.has("Number of lines found"))

    def test_time_lapse_suffix_names_the_files_and_the_stream_is_reused(self):
        p = self.processor()
        self.run_chain(p)
        self.run_chain(p, suffix="_20260101_0000")
        self.assertEqual(p.converted, 1)
        for path in self.paths("_20260101_0000"):
            self.assertTrue(os.path.exists(path), path)

    def test_a_loaded_stream_needs_no_dfdas(self):
        p = self.processor(stream=planted_stream(), dfdas=None)
        self.run_chain(p)
        self.assertEqual(p.converted, 0)
        self.assertTrue(p.whale_result.detections)

    def test_no_data_skips_with_a_warning(self):
        p = self.processor(dfdas=None)
        self.run_chain(p)
        self.assertIsNone(p.whale_result)
        self.assertTrue(self.logs.has("no data loaded", "WARNING"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "csv")))

    def test_bad_settings_fail_before_any_conversion(self):
        cases = ({"detection": {"thresh": 4, "nonsense": 1}}, {"spectrogram": {"fmaxx": 1}},
                 {"detection": {"band_detect": [25, 15]}}, {"species": None}, {"species": "narwhal"})
        for override in cases:
            with self.subTest(override=override):
                p = self.processor()
                with self.assertRaises(ValueError):
                    self.run_chain(p, **override)
                self.assertEqual(p.converted, 0)

    def test_outputs_can_be_switched_off(self):
        p = self.processor()
        self.run_chain(p, plot=False, save_detections=False, report=False)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "csv")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "figs")))
        self.assertIsNone(p.whale_figure)
        self.assertFalse(self.logs.has("Number of lines found"))

    def test_no_detections_still_writes_a_header_only_csv(self):
        p = self.processor()
        p.dfdas_to_mseed = (lambda self_, event, write=False, **kw: setattr(self_, "mseed_stream", planted_stream(calls_at=()))
                            or self_.mseed_stream).__get__(p)
        self.run_chain(p)
        frame = pd.read_csv(self.paths()[0])
        self.assertEqual(len(frame), 0)
        self.assertEqual(list(frame.columns), dp.DASProcessor._WHALE_CSV_COLUMNS)

    def test_missing_output_folders_warn_but_detection_still_runs(self):
        p = self.processor(paths=False)
        self.run_chain(p)
        self.assertTrue(p.whale_result.detections)
        self.assertTrue(self.logs.has("figures_path is not set", "WARNING"))
        self.assertTrue(self.logs.has("csv_out_path is not set", "WARNING"))

    def test_the_figure_is_shown_only_on_request(self):
        self.run_chain(self.processor(), show=True)
        self.show.assert_called_once()


class EnvelopePlot(WhaleCase):
    """``plot_whale_envelope``: the envelope image beside the detection spectrogram."""

    CALLS = (20.0, 50.0, 80.0)

    def processor(self, delay=0.0):
        """12 channels 10 m apart, 120 s at 100 Hz, from 2026-01-01; the fin-whale template
        at CALLS on channel 100, 0.1 s later on each next channel. The stream for
        detect_whales carries the same data, starting ``delay`` s after the frame."""
        frame = das_frame(n_ch=12, n_s=12000, dt_s=0.01, dx=10.0, first_channel=100, amplitude=1.0)
        tpl = 20 * whale_template(100.0)
        for i, ch in enumerate(frame.columns):
            x = frame[ch].to_numpy().astype(float)
            for t0 in self.CALLS:
                s0 = int(round((t0 + 0.1 * i) * 100))
                x[s0:s0 + len(tpl)] += tpl
            frame[ch] = x.astype("f4")
        traces = []
        for ch in frame.columns:
            tr = FakeTrace(frame[ch].to_numpy()[int(delay * 100):], 100.0, station=str(ch),
                           start=dt.datetime(2026, 1, 1) + dt.timedelta(seconds=delay))
            tr.stats.distance = ch * 10
            traces.append(tr)
        p = dp.DASProcessor.__new__(dp.DASProcessor)
        p.__dict__.update(exec_params={}, event="EV 1", dfdas=frame, mseed_stream=FakeStream(traces),
                          hilbert_envelope=None, whale_result=None, whale_figure=None,
                          path_params={"figures_path": os.path.join(self.tmp.name, "FIG")})
        return p

    def run_steps(self, p):
        p.calculate_hilbert_envelope()
        p.detect_whales(template="FIN_100Hz.txt", detection_mode="all", report=False, plot=False,
                        save_detections=False, spectrogram={"fmin": 10, "fmax": 40, "nperseg": 128,
                                                            "noverlap": 96, "nfft": 256})

    def test_detections_on_both_panels(self):
        p = self.processor()
        self.run_steps(p)
        self.assertEqual([proc["channel"] for proc in p.whale_result.processed], list(range(100, 112)))
        fig = p.plot_whale_envelope(show=False)
        ax0, ax1 = fig.axes[:2]
        name = os.path.join(self.tmp.name, "FIG", "Envelopes", "env_whales_EV_1")
        self.assertTrue(os.path.exists(name + ".png") and os.path.exists(name + ".pdf"))
        channel = whale._choose_plot_result(p.whale_result.processed)["channel"]
        lines = [line.get_ydata()[0] for line in ax1.get_lines()]
        self.assertEqual(len(lines), sum(d["channel_idx"] == channel - 100
                                         for d in p.whale_result.detections))
        for t0 in self.CALLS:
            self.assertTrue(any(abs(t - t0) < 1.5 for t in lines), (t0, lines))
        marks = np.array([seg[0] for seg in ax0.collections[-1].get_segments()])   # "all" mode:
        self.assertEqual(len(marks), len(p.whale_result.detections))              # left ends
        km, t = marks[:, 0] + 0.005, marks[:, 1]               # + half a channel
        for t0 in self.CALLS:                                  # 0.1 s later every 10 m
            near = np.abs(t - t0 - 10 * (km - 1.0)) < 1.0
            self.assertGreaterEqual(near.sum(), 10, (t0, t, km))
        self.assertEqual(ax0.get_ylim(), (0.0, 120.0))
        self.assertEqual(ax1.get_xlim(), (40.0, 10.0))            # frequency decreasing to the right
        self.assertIn(f"Spectrogram channel ({channel})", ax0.get_legend_handles_labels()[1])
        self.assertIn(f"channel {channel}", ax1.get_title())
        self.assertIn("EV 1", fig._suptitle.get_text())
        self.assertIsNone(ax0.images[0].colorbar, "no colour bar for the envelope ratio")
        self.assertEqual(ax1.collections[0].colorbar.ax.get_xlabel(), "Amplitude (dB)")  # no unit
        self.assertEqual(ax0.get_position().height, ax1.get_position().height)
        for meta, ints, label in (({"unit": "rad"}, False, "Amplitude (dB re 1 rad)"),
                                  ({"unit": "rad", "normalization": "rms"}, False,
                                   "Amplitude (dB, normalized data)"),
                                  ({"unit": "rad"}, True, "Amplitude (dB re 1 counts)")):
            p = self.processor()
            p.dfdas.meta.update(meta)
            if ints:
                for tr in p.mseed_stream:
                    tr.data = np.round(tr.data * 100).astype(np.int32)
            self.run_steps(p)
            fig = p.plot_whale_envelope(show=False, filename=os.path.join(self.tmp.name, "u"))
            self.assertEqual(fig.axes[1].collections[0].colorbar.ax.get_xlabel(), label)
        self.assertEqual(p.whale_result.spectrogram.nperseg, 128)

    def test_a_later_stream_is_placed_by_absolute_time(self):
        p = self.processor(delay=10.0)
        self.run_steps(p)
        self.assertTrue(all(abs(d["time_s"] - 10 - t0) > 5 for d in p.whale_result.detections
                            for t0 in self.CALLS), "time_s counts from the stream start")
        p.whale_result.processed = [whale._choose_plot_result(p.whale_result.processed)]
        p.whale_result.detections = [d for d in p.whale_result.detections
                                     if d["channel_idx"] == p.whale_result.processed[0]["idx"]]
        fig = p.plot_whale_envelope(show=False, filename=os.path.join(self.tmp.name, "x"))
        lines = [line.get_ydata()[0] for line in fig.axes[0].get_lines() if line.get_linestyle() == "--"]
        self.assertEqual(len(lines), len(p.whale_result.detections))   # one channel: full lines
        for t0 in self.CALLS:
            self.assertTrue(any(abs(t - t0) < 1.5 for t in lines), (t0, lines))
        mesh = fig.axes[1].collections[0]
        self.assertGreaterEqual(mesh.get_coordinates()[0, 0, 1], 10.0)   # spectrogram starts at 10 s

    def test_missing_inputs(self):
        p = self.processor()
        with LogCapture() as logs:
            self.assertIsNone(p.plot_whale_envelope(show=False))
        self.assertTrue(logs.has("run calculate_hilbert_envelope()", "WARNING"))
        p.calculate_hilbert_envelope()
        with LogCapture() as logs:
            self.assertIsNone(p.plot_whale_envelope(show=False))
        self.assertTrue(logs.has("run detect_whales()", "WARNING"))


if __name__ == "__main__":
    unittest.main()
