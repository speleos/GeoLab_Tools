"""Plot helpers (pure numeric code) and the record-section / seismic-section methods, run
against recording stand-ins for matplotlib, TauP and ObsPy."""
import datetime as dt
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from _support import LogCapture, package, patched
from fakes import (Arrival, Call, FakeStream, FakeTrace, FakeUTC, Rec, RecPlt, Recorder, das_frame,
                   recording_line_collection)

pkg = package()
pl = pkg.plotting


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------
class SectionData(unittest.TestCase):
    def setUp(self):
        patcher = patched(pl, UTCDateTime=FakeUTC)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_window_unpacks_the_dataframe(self):
        frame = das_frame(n_ch=4, n_s=20, dt_s=0.01, dx=100.0, first_channel=300)
        window = pl._section_window(frame, dx_default=1.0)
        self.assertEqual(window.data.shape, (20, 4))
        self.assertAlmostEqual(window.fs, 100.0)
        np.testing.assert_allclose(window.absolute_offsets_km, [30.0, 30.1, 30.2, 30.3])
        np.testing.assert_allclose(window.time_axis, np.arange(20) * 0.01)
        self.assertEqual(window.dx_native, 100.0)

    def test_a_default_spacing_is_used_when_the_metadata_has_none(self):
        frame = das_frame(n_ch=3, first_channel=1000)
        del frame.meta["dx"]
        window = pl._section_window(frame, dx_default=2.0)
        np.testing.assert_allclose(window.absolute_offsets_km, [2.0, 2.002, 2.004])

    def test_cropping_keeps_the_inclusive_range(self):
        data = np.arange(12.0).reshape(3, 4)
        offsets = np.array([1.0, 2.0, 3.0, 4.0])
        sub, kept = pl._crop_offsets(data, offsets, 2.0, 3.0)
        np.testing.assert_array_equal(kept, [2.0, 3.0])
        np.testing.assert_array_equal(sub, data[:, 1:3])
        rows, time = pl._crop_time(data, np.array([0.0, 1.0, 2.0]), 1.0)
        self.assertEqual(rows.shape, (2, 4))
        np.testing.assert_array_equal(time, [0.0, 1.0])


class Bandpass(unittest.TestCase):
    def test_passes_the_band_and_rejects_the_rest_without_delay(self):
        fs, n = 100.0, 4000
        t = np.arange(n) / fs
        tones = {freq: np.sin(2 * np.pi * freq * t) for freq in (0.05, 5.0, 40.0)}
        data = np.column_stack([tones[0.05], tones[5.0], tones[40.0]])
        out = pl._bandpass_columns(data, fs)
        core = slice(500, -500)
        self.assertEqual(out.shape, data.shape)
        np.testing.assert_allclose(out[core, 1], tones[5.0][core], atol=0.05)      # in band: unchanged
        self.assertLess(np.abs(out[core, 0]).max(), 0.05)                          # below 0.5 Hz
        self.assertLess(np.abs(out[core, 2]).max(), 0.05)                          # above 20 Hz


class TracePicking(unittest.TestCase):
    def test_nearest_channel_to_each_grid_point_used_once(self):
        offsets = np.arange(30.0, 31.0, 0.1)
        indices, picked = pl._pick_traces(offsets, 30.0, 31.0, 0.25)
        self.assertEqual(len(indices), len(set(indices)))
        for target, found in zip(np.arange(30.0, 31.0, 0.25), picked):
            self.assertLessEqual(abs(found - target), 0.05 + 1e-9)

    def test_a_grid_finer_than_the_channels_does_not_repeat_channels(self):
        offsets = np.array([1.0, 2.0, 3.0])
        indices, picked = pl._pick_traces(offsets, 1.0, 3.0, 0.1)      # 20 grid points, 3 channels
        self.assertEqual([int(i) for i in indices], [0, 1, 2])
        np.testing.assert_array_equal(picked, [1.0, 2.0, 3.0])


class WiggleSegments(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.fs, self.n = 100.0, 1000
        self.time = np.arange(self.n) / self.fs
        self.data = rng.normal(0, 1, (self.n, 4)) * np.array([1, 5, 0.2, 1])
        self.offsets = np.array([30.0, 30.1, 30.2, 30.3])

    def segments(self, data=None, **kw):
        args = dict(max_deflection_km=0.04, use_agc=False, agc_window_s=2.0, agc_clip=4.0)
        args.update(kw)
        return pl._wiggle_segments(self.data if data is None else data, self.offsets, self.time, self.fs, **args)

    def test_shape_time_axis_and_deflection_bounds(self):
        for use_agc in (False, True):
            with self.subTest(use_agc=use_agc):
                seg = self.segments(use_agc=use_agc)
                self.assertEqual(seg.shape, (4, self.n, 2))
                np.testing.assert_array_equal(seg[0, :, 1], self.time)
                deflection = seg[:, :, 0] - self.offsets[:, None]
                self.assertLessEqual(np.abs(deflection).max(), 0.04 + 1e-12)

    def test_the_first_and_last_half_second_are_flat(self):
        seg = self.segments()
        edge = int(0.5 * self.fs)
        np.testing.assert_allclose(seg[:, :edge, 0], np.repeat(self.offsets[:, None], edge, axis=1))
        np.testing.assert_allclose(seg[:, -edge:, 0], np.repeat(self.offsets[:, None], edge, axis=1))

    def test_without_agc_all_traces_use_the_same_scale(self):
        seg = self.segments()
        peaks = np.abs(seg[:, :, 0] - self.offsets[:, None]).max(axis=1)
        self.assertLess(peaks.max() / peaks.min(), 1.5)       # a 25x amplitude spread is evened out

    def test_a_flat_trace_is_skipped_without_agc_and_kept_with_it(self):
        flat = self.data.copy()
        flat[:, 2] = 0.0
        self.assertEqual(len(self.segments(flat, use_agc=False)), 3)
        self.assertEqual(len(self.segments(flat, use_agc=True)), 4)

    def test_agc_limits_amplitude_by_the_clip(self):
        spike = self.data.copy()
        spike[500, :] = 1e6
        seg = self.segments(spike, use_agc=True, agc_clip=3.0)
        self.assertLessEqual(np.abs(seg[:, :, 0] - self.offsets[:, None]).max(), 0.04 + 1e-12)

    def test_enhanced_segments_centre_each_trace_on_its_offset(self):
        seg = pl._enhanced_segments(self.data, self.offsets, self.time, max_deflection=0.3)
        self.assertEqual(seg.shape, (4, self.n, 2))
        deflection = seg[:, :, 0] - self.offsets[:, None]
        np.testing.assert_allclose(np.median(deflection, axis=1), 0.0, atol=1e-9)


class Agc(unittest.TestCase):
    def test_quiet_stretches_are_lifted_in_place_by_a_limited_amount(self):
        """The boost is capped (the floor is 10% of the median level), so 100x becomes ~10x."""
        rng = np.random.default_rng(1)
        data = rng.normal(0, 1, (4000, 3))
        data[:1500] *= 0.01
        original = data.copy()
        pl._agc_normalise(data, fs=100.0)
        self.assertLessEqual(np.abs(data).max(), 3.0)
        self.assertFalse(np.allclose(data, original))
        quiet, loud = data[200:1200].std(), data[2500:3800].std()
        before = original[2500:3800].std() / original[200:1200].std()
        self.assertGreater(before, 90)
        self.assertLess(loud / quiet, 15.0)                   # lifted ...
        self.assertGreater(loud / quiet, 5.0)                 # ... but not all the way


# ---------------------------------------------------------------------------
# Record section and seismic sections
# ---------------------------------------------------------------------------
class PlotCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rec = Recorder()
        self.travel = dict(p=[Arrival("p", 25.0)], s=[Arrival("s", 42.0)], raises=False)
        self.map_raises = None
        self.distance = 50000
        rec = self.rec
        owner = self

        class PlotStream(FakeStream):
            def _c(self, name, *a, **k):
                rec.calls.append(Call(f"stream.{name}", (len(self),) + a, k))

            def filter(self, *a, **k):
                self._c("filter", *a, **k)
                return self

            def copy(self):
                self._c("copy")
                return PlotStream(list(self))

            def plot(self, *a, **k):
                self._c("plot", *a, **k)
                if owner.obspy_draws is not None:                       # simulate what ObsPy does to the figure
                    owner.obspy_draws(k["fig"])

            def trim(self, *a, **k):
                self._c("trim", *a, **k)

            def detrend(self, *a, **k):
                self._c("detrend")

            def taper(self, *a, **k):
                self._c("taper")

            def stack(self):
                self._c("stack")
                return PlotStream([_trace("STK", "stk", distance=1.0)])

            def select(self, channel=None, station=None):
                return PlotStream(FakeStream.select(self, channel, station))

            def __getitem__(self, key):
                result = list.__getitem__(self, key)
                return PlotStream(result) if isinstance(key, slice) else result

        self.PlotStream = PlotStream
        self.plt = RecPlt(rec)

        class Model:
            def __init__(self, **kw):
                pass

            def get_travel_times_geo(self, **kw):
                rec.calls.append(Call("taup", (), kw))
                lat = kw["receiver_latitude_in_deg"] or 0
                base = 100 + 3 * abs(lat)
                return [Arrival(n, base + d) for n, d in zip(["p", "P", "P", "sP", "s", "S", "PP", "SKS"],
                                                              [0, .5, 1, 20, 30, 45, 60, 90])]

        class Subprocess:
            PIPE = -1

            def run(self, *a, **k):
                rec.calls.append(Call("subprocess.run", a, k))
                return type("R", (), dict(stdout="out", stderr="err", returncode=0))()

        def event_map(filename, earthquake, **kw):
            rec.calls.append(Call("plot_event_map", (filename, earthquake), kw))
            if owner.map_raises is not None:
                raise owner.map_raises
            return [filename + ".pdf"]

        def travel_times(event, params, lat, lon):
            if owner.travel["raises"]:
                raise RuntimeError("no model")
            return owner.travel["p"], owner.travel["s"]

        patcher = patched(
            pl, plt=self.plt, LineCollection=recording_line_collection(rec), UTCDateTime=FakeUTC, Stream=PlotStream,
            GridSpec=lambda *a, **k: (rec.calls.append(Call("GridSpec", a, k)), Rec("gs", rec))[1],
            DateFormatter=lambda f: f"DF({f})", subprocess=Subprocess(), plot_event_map=event_map, TauPyModel=Model,
            gps2dist_azimuth=lambda *a: (owner.distance, 0, 0), get_travel_times=travel_times,
            degrees2kilometers=lambda d: d * 111.19, locations2degrees=lambda a, b, c, d: abs(a - c) + abs(b - d),
            mdates=type("M", (), {"date2num": staticmethod(lambda x: x.replace(tzinfo=dt.timezone.utc).timestamp() / 86400.0)}),
            read=lambda path: owner.land())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.logs = LogCapture()
        self.logs.__enter__()
        self.addCleanup(self.logs.__exit__)
        self.land = lambda: PlotStream([_trace("LAND", c, t0=1000.0, t1=1300.0, amp=7.0) for c in ("HHZ", "HHN", "HHE")])
        self.land_download = None
        self.land_raises = False
        self.obspy_draws = None

    # -- builders
    def das(self, n):
        return self.PlotStream([_trace(f"D{i:04d}", "DAS", distance=10.0 * i, lat=32 + i / 1000, lon=-16 - i / 1000,
                                       t0=DAS_T0, t1=DAS_T0 + 200)
                                for i in range(n)])

    def processor(self, **ep):
        owner = self

        class P(pl.PlottingMixin):
            clock_offset = 0.5

            def dfdas_to_mseed(self, event, write=False):
                owner.rec.calls.append(Call("dfdas_to_mseed", (event, write, self.dfdas), {}))
                return owner.das(owner.n_das)

            def download_waveform_data(self, **kw):
                owner.rec.calls.append(Call("download", (), kw))
                if owner.land_raises:
                    raise RuntimeError("boom")
                return owner.land_download

            def get_current_params(self):
                return {"k": 1}

        p = P()
        p.exec_params = dict(station="CABLE", land_station="LAND", plot_land_station=False, plot_stack=False,
                             plot_section_colour=False, verbose=False)
        p.exec_params.update(ep)
        p.path_params = dict(figures_path=os.path.join(self.tmp.name, "figs"), MSEED_path="ms", mseed_land_stations="land.mseed")
        p.freq_params = dict(land_station_min_freq=0.5, land_station_max_freq=5)
        p.station_coordinates = {"CABLE": dict(latitude=32.6, longitude=-16.9),
                                 "LAND": dict(latitude=33.1, longitude=-17.1, channels="HH?")}
        p.sources = {"EV1": dict(earthquake=dict(latitude=33.0, longitude=-17.0, depth=10, magnitude=4.2),
                                 time="1000", start_time="1000",
                                 end_time="1100", window_in=20, MSEED_file="ev1.mseed"),
                     "EV 2": dict(start_time=980.0, earthquake=dict(latitude=33.0, longitude=-17.0))}
        p.dfdas, p.mseed_stream, p.event = "LOADED", None, "EV1"
        self.n_das = 450
        return p

    def saved(self):
        return [c.args[0] for c in self.rec.named("plt.savefig")] + [c.args[0] for c in self.rec.named("FIG.savefig")]

    def segment_calls(self):
        return self.rec.named("LineCollection")


# The cable data starts window_in (20 s) before the first P (origin 1000 s + 196 s travel time).
DAS_T0 = 1000.0 + 196.0 - 20.0


def _trace(station, channel, *, distance=0.0, lat=0.0, lon=0.0, t0=1000.0, t1=1200.0, amp=3.0):
    tr = FakeTrace(np.linspace(-amp, amp, 20), 100.0, station=station, channel=channel)
    tr.stats.distance = distance
    tr.stats.coordinates.latitude, tr.stats.coordinates.longitude = lat, lon
    tr.stats.starttime, tr.stats.endtime = FakeUTC(t0), FakeUTC(t1)
    tr.stats.location = ""
    return tr


class RecordSection(PlotCase):
    def test_the_event_map_gets_the_earthquake_stations_and_cable(self):
        p = self.processor(plot_land_station=False)
        p.path_params["bathymetry_grid"] = "gebco.nc"
        p.plot_record_sections(event="EV1", suffix="w1")
        call, = self.rec.named("plot_event_map")
        filename, earthquake = call.args
        self.assertEqual(filename, os.path.join(self.tmp.name, "figs", "EV1_map_w1"))
        self.assertEqual(earthquake, p.sources["EV1"]["earthquake"])
        self.assertEqual(call.kwargs["stations"], {"CABLE": (32.6, -16.9), "LAND": (33.1, -17.1)})
        lats, lons = call.kwargs["cable"]
        self.assertEqual(len(lats), self.n_das)                 # one point per plotted cable trace
        self.assertEqual((lats[1], lons[1]), (32.001, -16.001))
        self.assertEqual(call.kwargs["grid_path"], "gebco.nc")
        self.assertEqual(call.kwargs["title"], "EV1")
        self.assertIsNone(call.kwargs["extent"])

    def test_the_gmt_script_still_runs_beside_the_cartopy_map(self):
        p = self.processor()
        p.plot_record_sections(event="EV1")
        call, = self.rec.named("subprocess.run")
        self.assertEqual(call.args[0], ["bash", "./plot_GMTmap.sh", "-17.0", "33.0", '"4.2 10km"', "EV1_map.ps"])
        self.assertEqual(len(self.rec.named("plot_event_map")), 1)

    def test_the_map_can_be_switched_off_or_given_an_extent(self):
        self.processor(plot_map=False).plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("plot_event_map"), [])
        self.processor(map_extent=[-20, -10, 30, 35]).plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("plot_event_map")[0].kwargs["extent"], [-20, -10, 30, 35])

    def test_a_failing_map_or_missing_cartopy_does_not_stop_the_section(self):
        for error, message in ((ImportError("no cartopy"), "cartopy is not installed"),
                               (RuntimeError("no coastlines"), "The event map could not be drawn")):
            with self.subTest(error=error):
                self.rec.calls.clear()
                self.map_raises = error
                self.processor().plot_record_sections(event="EV1")
                self.assertTrue(self.logs.has(message, "WARNING"))
                self.assertEqual(len(self.rec.named("plt.savefig")), 2, "the record section is still saved")

    def test_agc_normalises_copies_of_the_cable_traces(self):
        stream = self.das(5)
        originals = [tr.data.copy() for tr in stream]
        with mock.patch.object(pl, "_agc_trace", wraps=pl._agc_trace) as agc:
            self.processor().plot_record_sections(dataset=stream, event="EV1", agc=True, agc_window_s=0.5)
        self.assertEqual(agc.call_count, 5)
        self.assertEqual({c.args[2] for c in agc.call_args_list}, {0.5})
        for tr, data in zip(stream, originals):
            np.testing.assert_array_equal(tr.data, data)        # the caller's stream is untouched

    def test_without_agc_the_traces_are_not_normalised(self):
        with mock.patch.object(pl, "_agc_trace") as agc:
            self.processor().plot_record_sections(event="EV1")
        agc.assert_not_called()

    def test_the_band_pass_can_be_given(self):
        self.processor().plot_record_sections(event="EV1", freqmin=1.0, freqmax=20.0)
        kwargs = self.rec.named("stream.filter")[0].kwargs
        self.assertEqual((kwargs["freqmin"], kwargs["freqmax"]), (1.0, 20.0))

    def test_the_t_phase_curve_is_optional(self):
        p = self.processor()
        stream = self.das(3)
        info = p.sources["EV1"]
        plain = p._cable_arrival_curves(pl.TauPyModel(), stream, info, 10, 33.0, -17.0)
        self.assertNotIn("T", plain)
        curves = p._cable_arrival_curves(pl.TauPyModel(), stream, info, 10, 33.0, -17.0, t_phase=True)
        origin_after_start = (1000.0 - DAS_T0) + p.clock_offset
        expected = [[tr.stats.distance / 1000,
                     round(origin_after_start + (abs(33.0 - tr.stats.coordinates.latitude)
                                                 + abs(-17.0 - tr.stats.coordinates.longitude)) * 111.19 / 1.5, 3)]
                    for tr in stream]
        self.assertEqual(curves["T"], expected)

    def test_a_local_flag_in_the_earthquake_overrides_the_distance(self):
        p = self.processor()
        self.distance = 50000                                  # 50 km: local by distance
        self.assertFalse(p._is_local_event(dict(latitude=0, longitude=0, local=False), "CABLE"))
        self.distance = 500000
        self.assertTrue(p._is_local_event(dict(latitude=0, longitude=0, local=True), "CABLE"))
        self.assertFalse(p._is_local_event(dict(latitude=0, longitude=0), "CABLE"))

    def test_a_local_event_with_a_land_station_produces_one_saved_figure(self):
        p = self.processor(plot_land_station=True)
        p.plot_record_sections(event="EV1")
        self.assertEqual(len(self.rec.named("plt.figure")), 1, "exactly one figure is created")
        self.assertEqual(self.rec.named("plt.figure")[0].kwargs["figsize"], (40, 8))
        self.assertEqual(self.rec.named("GridSpec")[0].args, (1, 4))
        files = [c for c in self.rec.calls if c.name == "plt.savefig"]
        self.assertEqual([(c.args[0][-4:], c.kwargs["dpi"]) for c in files], [(".eps", 900), (".pdf", 300)])
        self.assertEqual(len(self.rec.named("plt.show")), 1)
        self.assertEqual(len(self.rec.named("plt.close")), 1)

    def test_the_dpi_is_set_on_the_figure_not_in_rcparams(self):
        self.processor().plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("plt.figure")[0].kwargs["dpi"], 1200)
        self.assertFalse([c for c in self.rec.calls if c.name.startswith("plt.rcParams")])

    def test_the_land_station_is_optional(self):
        """Without land_station (or its coordinates) the window comes from the cable station
        and there is no land panel, even with plot_land_station on."""
        for ep, receiver_lat, warning in ((dict(), 33.1, None),
                                          (dict(land_station=None), 32.6, None),
                                          (dict(land_station=None, plot_land_station=True), 32.6,
                                           "the land-station panel is skipped"),
                                          (dict(land_station="NOWHERE", plot_land_station=True), 32.6,
                                           "Land station NOWHERE has no coordinates")):
            with self.subTest(ep=ep):
                self.rec.calls.clear()
                p = self.processor(**ep)
                if "land_station" in ep and ep["land_station"] is None:
                    del p.exec_params["land_station"]
                with LogCapture() as logs:
                    p.plot_record_sections(event="EV1")
                self.assertEqual(self.rec.named("taup")[0].kwargs["receiver_latitude_in_deg"], receiver_lat)
                self.assertEqual(self.rec.named("GridSpec")[0].args, (1, 1))
                self.assertEqual(self.rec.named("download"), [])
                self.assertTrue(self.saved())
                if warning:
                    self.assertTrue(logs.has(warning, "WARNING"))

    def test_figure_layout_follows_the_panels(self):
        for ep, size, grid in ((dict(), (30, 8), (1, 1)), (dict(plot_land_station=True), (40, 8), (1, 4)),
                               (dict(plot_stack=True), (40, 8), (1, 5))):
            with self.subTest(ep=ep):
                self.rec.calls.clear()
                self.processor(**ep).plot_record_sections(event="EV1")
                self.assertEqual(self.rec.named("plt.figure")[0].kwargs["figsize"], size)
                self.assertEqual(self.rec.named("GridSpec")[0].args, grid)

    def test_cable_traces_are_thinned_by_distance_class(self):
        """A local event keeps up to ~400 traces, a regional/teleseismic one ~100: every n-th trace."""
        p = self.processor()
        self.n_das = 900
        p.plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("stream.plot")[0].args[0], 450)       # 900 / (900 // 400)
        self.rec.calls.clear()
        self.distance = 500000
        p = self.processor()
        self.n_das = 250
        p.plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("stream.plot")[0].args[0], 125)       # 250 / (250 // 100)
        self.rec.calls.clear()
        p = self.processor()
        self.n_das = 60                                                         # fewer than the limit: all kept
        p.plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("stream.plot")[0].args[0], 60)

    def test_the_cable_stream_is_filtered_for_the_distance(self):
        self.processor().plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("stream.filter")[0].kwargs["freqmax"], 30)
        self.rec.calls.clear()
        self.distance = 500000
        self.processor().plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("stream.filter")[0].kwargs["freqmax"], 0.1)

    def test_the_suffix_and_the_land_panel_names_end_up_in_the_file_name(self):
        self.processor(plot_land_station=True).plot_record_sections(event="EV1", suffix="w1")
        name = self.saved()[0]
        self.assertIn("EV1_record-section_w1", name)
        self.assertIn("LAND-HHZ", name)

    def test_stacks_are_added_as_side_panels_next_to_the_land_station(self):
        self.processor(plot_land_station=True, plot_stack=True).plot_record_sections(event="EV1")
        self.assertEqual(len(self.rec.named("stream.stack")), 4)
        self.assertIn("LAND-HHZ", self.saved()[0])
        self.assertIn("DAS-", self.saved()[0])

    def test_plot_stack_has_no_effect_without_plot_land_station(self):
        """Current behaviour: the side panels are only built when the land station is plotted.
        (If stacks alone should work, move the stacking in plot_record_sections out of the
        ``if ep.get("plot_land_station")`` block and change this test.)"""
        self.processor(plot_stack=True).plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("stream.stack"), [])
        self.assertNotIn("DAS-", self.saved()[0])

    def test_colour_option_changes_the_section_style(self):
        self.processor(plot_section_colour=True).plot_record_sections(event="EV1")
        self.assertIn("fillcolors", self.rec.named("stream.plot")[0].kwargs)
        self.rec.calls.clear()
        self.processor().plot_record_sections(event="EV1")
        self.assertNotIn("fillcolors", self.rec.named("stream.plot")[0].kwargs)

    def test_without_data_it_warns_and_draws_nothing_more(self):
        p = self.processor()
        p.dfdas = None
        p.plot_record_sections(event="EV1")
        self.assertTrue(self.logs.has("No Stream available", "WARNING"))
        self.assertEqual(self.rec.named("plt.savefig"), [])

    def test_a_dataframe_is_converted_and_the_original_restored(self):
        p = self.processor()
        marker = pd.DataFrame({"a": [1]})
        p.plot_record_sections(dataset=marker, event="EV1")
        self.assertIs(self.rec.named("dfdas_to_mseed")[0].args[2], marker)
        self.assertEqual(p.dfdas, "LOADED")

    def test_a_stream_is_used_as_given(self):
        p = self.processor()
        p.plot_record_sections(dataset=self.das(300), event="EV1")
        self.assertEqual(self.rec.named("dfdas_to_mseed"), [])

    def test_missing_land_data_falls_back_to_a_download(self):
        self.land_download = self.PlotStream([_trace("LAND", c, t0=1000.0, t1=1300.0) for c in ("HHZ", "HHN", "HHE")])
        p = self.processor(plot_land_station=True)
        p.station_coordinates["LAND"]["channels"] = "ZZ?"           # nothing in the file matches
        p.plot_record_sections(event="EV1")
        self.assertEqual(len(self.rec.named("download")), 1)
        self.assertTrue(self.logs.has("Successfully downloaded"))

    def test_regression_land_requested_nothing_found_download_fails_stack_on(self):
        """Used to stop with UnboundLocalError (ylim was never set)."""
        self.land_raises = True
        p = self.processor(plot_land_station=True, plot_stack=True)
        p.station_coordinates["LAND"]["channels"] = "ZZ?"
        p.plot_record_sections(event="EV1")
        self.assertTrue(self.saved())
        self.assertTrue(self.logs.has("EIDA download attempt failed", "ERROR"))

    def test_without_the_land_station_no_land_data_is_looked_for(self):
        """The EIDA download used to be attempted even with plot_land_station off."""
        self.land_download = self.PlotStream([_trace("LAND", c, t0=1000.0, t1=1300.0) for c in ("HHZ", "HHN", "HHE")])
        self.processor().plot_record_sections(event="EV1")
        self.assertEqual(self.rec.named("download"), [])
        self.assertTrue(self.saved())
        self.assertNotIn("LAND", self.saved()[0])

    def test_phase_curves_are_overlaid_on_the_cable_section(self):
        self.processor().plot_record_sections(event="EV1")
        curves = [c for c in self.rec.calls if "twin" in c.name and c.name.endswith(".plot")]
        self.assertGreaterEqual(len(curves), 3)                       # one curve per phase
        self.assertTrue(all(c.kwargs.get("color") == "red" for c in curves))
        self.assertTrue(all("twinx" in c.name for c in curves), "time is vertical: the overlay shares the y axis")
        x, y = curves[0].args
        self.assertTrue(all(x[i] <= x[i + 1] for i in range(len(x) - 1)), "x is distance along the cable")


class OffsetScale(unittest.TestCase):
    """The only thing read from ObsPy's labels: whether the distance axis is in metres."""

    @staticmethod
    def axes(xlabel, ylabel):
        return type("Ax", (), dict(get_xlabel=lambda self: xlabel, get_ylabel=lambda self: ylabel))()

    def test_scale(self):
        scale = pl.PlottingMixin._offset_scale
        self.assertEqual(scale(self.axes("Offset [km]", "Time [s]")), 1.0)
        self.assertEqual(scale(self.axes("Offset [m]", "Time [s]")), 1000.0)
        self.assertEqual(scale(self.axes("Distance [ m ]", "")), 1000.0)
        self.assertEqual(scale(self.axes("", "")), 1.0)
        self.assertEqual(scale(self.axes("Distance [deg]", "Time [s]")), 1.0)


class SectionOverlay(PlotCase):
    """The phase curves follow what ObsPy actually drew (axes, time axis, units)."""

    def setUp(self):
        super().setUp()
        self.distances_km = [0.01 * i for i in range(60)]                # the DAS traces: 10 m apart

    def section(self, draw, **ep):
        self.obspy_draws = draw
        p = self.processor(**ep)
        self.n_das = 60
        p.plot_record_sections(event="EV1")

    def curves(self):
        return [c for c in self.rec.calls if c.name.endswith(".plot") and c.kwargs.get("color") == "red"]

    @staticmethod
    def on(index, xlabel="Offset [km]", ylabel="Time [s]", artists=5):
        def draw(fig):
            ax = fig.axes[index]
            ax.lines.extend([object()] * artists)
            ax.labels = {"x": xlabel, "y": ylabel}
        return draw

    def assertTimeVertical(self, curves):
        """Distance on the horizontal axis (x), time on the vertical axis (y), sharing the section's y."""
        self.assertTrue(curves)
        self.assertTrue(all("twinx" in c.name and "twiny" not in c.name for c in curves))
        x, y = curves[0].args
        np.testing.assert_allclose(x, self.distances_km, atol=1e-9)             # distance on x
        self.assertTrue(all(5 < t < 200 for t in y), "time (seconds) on y")
        self.assertTrue(any(c.name.endswith(".sharey") for c in self.rec.calls))
        self.assertFalse(any(c.name.endswith(".sharex") for c in self.rec.calls))

    def test_distance_is_on_x_and_time_on_y(self):
        self.section(self.on(-1))
        self.assertTimeVertical(self.curves())

    def test_that_is_also_the_default_when_obspy_sets_no_labels(self):
        self.section(self.on(-1, xlabel="", ylabel=""))
        self.assertTimeVertical(self.curves())

    def test_time_stays_vertical_even_if_the_labels_say_otherwise(self):
        """In these sections time is always the vertical axis; labels never move it."""
        self.section(self.on(-1, xlabel="Time [s]", ylabel="Offset [km]"))
        self.assertTimeVertical(self.curves())

    def test_an_offset_axis_in_metres_scales_the_curves(self):
        self.section(self.on(-1, xlabel="Offset [m]"))
        x, y = self.curves()[0].args
        np.testing.assert_allclose(x, np.array(self.distances_km) * 1000, atol=1e-6)
        self.assertTrue(all(5 < t < 200 for t in y), "time is not scaled")

    def test_curves_keep_the_moveout_between_traces(self):
        """Each station's own travel time is kept: nothing re-references every trace to its own P."""
        self.section(self.on(-1))
        x, y = self.curves()[0].args                      # the first phase, one point per trace
        lat = [32 + i / 1000 for i in range(60)]
        expected = [100 + 3 * la + 0.5 for la in lat]     # travel time + clock offset (model: 100 + 3*lat)
        np.testing.assert_allclose(np.array(y) - y[0], np.array(expected) - expected[0], atol=2e-3)
        self.assertGreater(y[-1] - y[0], 0.1)

    def test_curves_are_in_seconds_after_the_start_of_the_data(self):
        self.section(self.on(-1))
        x, y = self.curves()[0].args
        self.assertAlmostEqual(y[0], 20.5, places=2)       # data starts window_in=20 s before P (+0.5 s clock offset)

    def test_phases_differ_by_their_travel_time_differences(self):
        self.section(self.on(-1))
        by_first = {c.args[1][0] for c in self.curves()}
        self.assertEqual(len(by_first), len(self.curves()))
        ys = sorted(round(c.args[1][0] - self.curves()[0].args[1][0], 2) for c in self.curves())
        self.assertEqual(ys[:3], [0.0, 0.5, 20.0])

    def test_land_station_labels_sit_at_the_window_start_plus_the_arrival_time(self):
        self.obspy_draws = self.on(-1)
        p = self.processor(plot_land_station=True)
        self.n_das = 60
        p.plot_record_sections(event="EV1")
        lines = [c for c in self.rec.calls if c.name.endswith(".axhline")]
        self.assertTrue(lines)
        land_lat = p.station_coordinates[p.exec_params["land_station"]]["latitude"]
        window_start = 1000.0 + (100 + 3 * land_lat) - 20           # origin + land P - window_in (no DAS clock offset)
        seconds = [c.kwargs["y"] * 86400.0 - window_start for c in lines]
        self.assertAlmostEqual(seconds[0], 20.0, places=1)          # P sits window_in after the window start
        for earlier, later in zip(seconds, seconds[1:]):
            self.assertGreater(later, earlier)

    def test_shifting_arrivals_puts_p_at_window_in_and_keeps_the_differences(self):
        arr = [Arrival("p", 150.123456), Arrival("S", 190.123456)]
        pl.PlottingMixin._shift_arrivals_to_window(arr, dict(start_time="1000", window_in=20))
        self.assertAlmostEqual(arr[0].time, 20.0, places=3)
        self.assertAlmostEqual(arr[1].time - arr[0].time, 40.0, places=3)

    def test_annotations_have_distance_first_and_time_second(self):
        self.section(self.on(-1))
        notes = [c for c in self.rec.calls if c.name.endswith(".annotate")]
        self.assertTrue(notes)
        for c in notes:
            distance, time_s = c.kwargs["xy"]
            self.assertLess(distance, 1.0)
            self.assertGreater(time_s, 5)

    def test_when_obspy_adds_its_own_axes_the_curves_go_on_those(self):
        def draw(fig):
            extra = fig.add_subplot("ObsPy's own axes")
            extra.lines.extend([object()] * 5)
            extra.labels = {"x": "Offset [km]", "y": "Time [s]"}
            draw.axes = extra
        self.section(draw)
        extra = draw.axes
        self.assertTrue(all(c.name.startswith(extra._n + ".twinx") for c in self.curves()))
        self.assertTrue(any(c.name == extra._n + ".set_title" for c in self.rec.calls))
        self.assertTrue(self.logs.has("different axes", "WARNING"))

    def test_when_obspy_draws_on_a_side_panel_the_curves_follow_it(self):
        self.section(self.on(0), plot_land_station=True)            # fig.axes[0] is the first side panel
        panel = self.plt.fig.axes[0]
        self.assertTrue(all(c.name.startswith(panel._n + ".twinx") for c in self.curves()))
        self.assertTrue(self.logs.has("different axes", "WARNING"))

    def test_without_any_new_artists_the_expected_axes_are_used(self):
        self.section(None)
        ax0 = self.plt.fig.axes[-1]
        self.assertTrue(all(c.name.startswith(ax0._n + ".twinx") for c in self.curves()))
        self.assertTimeVertical(self.curves())
        self.assertFalse(self.logs.has("different axes", "WARNING"))

    def test_the_side_panel_shares_the_time_axis(self):
        self.section(self.on(-1), plot_land_station=True)
        shared = [c for c in self.rec.calls if c.name.endswith(".sharey") and "twin" not in c.name]
        self.assertEqual(len(shared), 1)                                       # the first side panel
        self.assertTrue(self.rec.named("plt.setp"), "its duplicate time labels are hidden")

    def test_the_layout_that_was_found_is_logged_for_diagnosis(self):
        self.section(self.on(-1, xlabel="Offset [m]"))
        self.assertTrue(self.logs.has("Section drawn on the expected axes (xlabel='Offset [m]', ylabel='Time [s]'), offset scale x1000", "DEBUG"))


class SeismicSection(PlotCase):
    def frame(self, **kw):
        kw.setdefault("n_ch", 600)
        kw.setdefault("n_s", 4000)
        kw.setdefault("dt_s", 0.01)
        kw.setdefault("dx", 100.0)
        kw.setdefault("amplitude", 1.0)
        frame = das_frame(**kw)
        frame.meta["time"] = 1000.0            # the window starts 20 s after the origin time of EV 2 below
        return frame

    def run_method(self, method, frame=None, event="EV1", **kw):
        p = self.processor()
        p.dfdas = self.frame() if frame is None else frame
        getattr(p, method)(event=event, **kw)
        return p

    def figure_files(self):
        return [os.path.relpath(c.args[0], self.tmp.name).replace(os.sep, "/") for c in self.rec.named("FIG.savefig")]

    def test_section_is_saved_under_the_event_name_and_suffix(self):
        self.run_method("plot_seismic_section", suffix="_w1")
        self.assertEqual(self.figure_files(), ["figs/Seismic_Plots/EV1_record_section_w1.png"])
        self.assertTrue(os.path.isdir(os.path.join(self.tmp.name, "figs", "Seismic_Plots")))
        self.assertEqual(len(self.rec.named("plt.show")), 1)
        self.assertEqual(len(self.rec.named("plt.close")), 1)

    def test_enhanced_section_is_saved_under_the_event_name_and_suffix(self):
        self.run_method("plot_seismic_enhanced", suffix="_w1")
        self.assertEqual(self.figure_files(), ["figs/Seismic_Plots/EV1_enhanced_section_w1.png"])

    def test_images_have_time_down_and_distance_across(self):
        """The heatmaps of the enhanced, 2-D and zoom plots: samples x channels, distance across."""
        for method, axis, kw, shape in (
                ("plot_seismic_enhanced", "AX2", dict(channel_step=8, max_time_s=30.0), (3001, 75)),
                ("plot_seismic_2d", "AX", dict(max_time_s=30.0), (3001, 600)),
                ("plot_seismic_zoom", "AX1", dict(t_min=5, t_max=30), (2501, 600))):
            with self.subTest(method=method):
                self.rec.calls.clear()
                self.run_method(method, start_offset_km=0.0, end_offset_km=60.0, **kw)
                call, = self.rec.named(f"{axis}.imshow")
                self.assertEqual(np.asarray(call.args[0]).shape, shape)
                extent = call.kwargs["extent"]
                self.assertEqual(extent[:2], [0.0, 59.9 if shape[1] == 600 else 59.2])   # distance across
                self.assertGreater(extent[2], extent[3])                                # time down
        call, = self.rec.named("AX2.set_ylim")
        self.assertGreater(call.args[0], call.args[1], "the zoom's stack has time down too")

    def test_no_suffix_keeps_the_plain_names(self):
        self.run_method("plot_seismic_section")
        self.run_method("plot_seismic_enhanced")
        self.assertEqual(self.figure_files(), ["figs/Seismic_Plots/EV1_record_section.png",
                                               "figs/Seismic_Plots/EV1_enhanced_section.png"])

    def test_without_data_nothing_is_drawn(self):
        for method in ("plot_seismic_section", "plot_seismic_enhanced"):
            with self.subTest(method=method):
                p = self.processor()
                p.dfdas = None
                getattr(p, method)(event="EV1")
                self.assertEqual(self.figure_files(), [])
        self.assertTrue(self.logs.has("No data in memory to plot", "WARNING"))

    def test_an_offset_range_without_channels_is_an_error_not_a_crash(self):
        self.run_method("plot_seismic_section", start_offset_km=900.0)
        self.run_method("plot_seismic_enhanced", start_offset_km=900.0, end_offset_km=950.0)
        self.assertEqual(self.figure_files(), [])
        self.assertEqual(len(self.logs.messages("ERROR")), 2)

    def test_phase_failures_are_logged_but_the_figure_is_still_saved(self):
        self.travel["raises"] = True
        self.run_method("plot_seismic_section")
        self.run_method("plot_seismic_enhanced")
        self.assertEqual(len(self.figure_files()), 2)
        self.assertTrue(self.logs.has("Unable to calculate theoretical phases", "ERROR"))
        self.assertTrue(self.logs.has("Error computing phases", "ERROR"))

    def test_the_section_marks_p_s_and_t_inside_the_window(self):
        self.travel.update(p=[Arrival("p", 5.0)], s=[Arrival("s", 12.0)])      # seconds after the origin time
        self.run_method("plot_seismic_section")
        labels = [c.args[2] for c in self.rec.calls if c.name == "AX.text"]
        self.assertEqual(sorted(set(labels)), ["P", "S", "T"])
        self.assertEqual(len(labels), 6)                       # each at both edges

    def test_phases_outside_the_window_are_warned_about(self):
        self.run_method("plot_seismic_section", max_time_s=10.0)
        self.assertTrue(self.logs.has("is outside the plotted window", "WARNING"))

    def test_the_section_draws_one_segment_per_picked_trace(self):
        self.run_method("plot_seismic_section", start_offset_km=40.0, end_offset_km=45.0, dx_meters=250.0)
        segments = self.segment_calls()[0].args[0]
        self.assertEqual(segments.shape[0], 20)                # 5 km at 250 m spacing
        self.assertEqual(segments.shape[1], 4000)

    def test_a_flat_channel_is_dropped_without_agc(self):
        frame = self.frame()
        frame[frame.columns[400]] = 0.0                         # channel 400 -> offset 40.0 km
        self.run_method("plot_seismic_section", frame, start_offset_km=39.0, end_offset_km=41.0,
                        dx_meters=100.0, use_agc=False)
        with_flat = self.segment_calls()[-1].args[0].shape[0]
        self.run_method("plot_seismic_section", self.frame(), start_offset_km=39.0, end_offset_km=41.0,
                        dx_meters=100.0, use_agc=False)
        self.assertEqual(with_flat, self.segment_calls()[-1].args[0].shape[0] - 1)

    def test_the_enhanced_plot_decimates_channels_by_step(self):
        self.run_method("plot_seismic_enhanced", channel_step=1, start_offset_km=40.0, end_offset_km=45.0)
        self.run_method("plot_seismic_enhanced", channel_step=5, start_offset_km=40.0, end_offset_km=45.0)
        first, second = [c.args[0].shape[0] for c in self.segment_calls()]
        self.assertEqual(first, 51)
        self.assertEqual(second, 11)

    def test_the_enhanced_plot_is_titled_with_the_event_name(self):
        self.run_method("plot_seismic_enhanced", event="EV 2")
        self.assertEqual([c.args[0] for c in self.rec.named("plt.suptitle")], ["EV 2"])

    def test_an_event_name_with_spaces(self):
        self.run_method("plot_seismic_section", event="EV 2")
        self.run_method("plot_seismic_enhanced", event="EV 2")
        self.assertEqual(self.figure_files(), ["figs/Seismic_Plots/EV_2_record_section.png",
                                               "figs/Seismic_Plots/EV 2_enhanced_section.png"])


if __name__ == "__main__":
    unittest.main()
