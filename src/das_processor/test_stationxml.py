"""StationXML construction, checked against recording stand-ins for the ObsPy inventory classes."""
import os
import tempfile
import unittest

import numpy as np

from _support import LogCapture, package, patched
from fakes import FakeUTC, Stats

pkg = package()
sx, scaling = pkg.stationxml, pkg.scaling

CONSTRUCTED = []


class Fake:
    """Keeps its constructor arguments as attributes and notes that it was built."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        CONSTRUCTED.append(type(self).__name__)


class Equipment(Fake): pass
class Person(Fake): pass
class Operator(Fake): pass
class Site(Fake): pass
class Channel(Fake): pass
class PolesZerosResponseStage(Fake): pass
class CoefficientsTypeResponseStage(Fake): pass
class InstrumentSensitivity(Fake): pass


class Response(Fake):
    plotted = []

    def plot(self, **kwargs):
        Response.plotted.append(kwargs)


class Station(Fake):
    def __init__(self, **kwargs):
        kwargs.setdefault("channels", [])
        super().__init__(**kwargs)

    def __getitem__(self, i):
        return self.channels[i]


class Network(Fake):
    def __getitem__(self, i):
        return self.stations[i]


class Inventory(Fake):
    written = []

    def __getitem__(self, i):
        return self.networks[i]

    def write(self, path, format=None, validate=None):
        Inventory.written.append((path, format, validate))


FAKES = dict(Equipment=Equipment, Person=Person, Operator=Operator, Site=Site, Channel=Channel,
             PolesZerosResponseStage=PolesZerosResponseStage,
             CoefficientsTypeResponseStage=CoefficientsTypeResponseStage,
             InstrumentSensitivity=InstrumentSensitivity, Response=Response, Station=Station,
             Network=Network, Inventory=Inventory)

FIR = dict(factor=5, input_sampling_rate=1000.0, fir=np.hanning(21))
CHEB = dict(factor=4, input_sampling_rate=200.0, b=np.array([0.1, 0.2, 0.1]), a=np.array([1.0, -0.5, 0.2]))


def trace(i, rate, coordinates=None):
    tr = type("Tr", (), {})()
    tr.stats = Stats(network="XX", station=f"{i:05d}", channel="HSF", sampling_rate=rate,
                     distance=10.0 * i, decoded_station=f"D{i}",
                     coordinates=coordinates or dict(latitude=32 + i / 100, longitude=-17 - i / 100, elevation=10.0 + i))
    return tr


class StationXml(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        CONSTRUCTED.clear(), Inventory.written.clear(), Response.plotted.clear()
        self.azimuth_calls = []
        patcher = patched(sx, UTCDateTime=lambda *a: ("UTC",) + a, **FAKES,
                          get_azimuth_dip=self.azimuth)
        patcher.start()
        self.addCleanup(patcher.stop)

    def azimuth(self, channel, params, roi_channel=False):
        self.azimuth_calls.append((channel, roi_channel))
        return channel * 1.5, channel % 7

    def params(self, steps=None, resolution=None, verbose=False, encode=False, original_rate=1000.0):
        stationxml = {} if steps is None else {"decimation_steps": steps}
        if resolution is not None:
            stationxml["int32_resolution"] = resolution
        return dict(
            acquisition_params=dict(original_sample_rate=original_rate, sensitivityUnits="rad/m", sensitivity=1.5e3,
                                    dx=10.0, start_date="2026-01-01", end_date="2026-12-31"),
            path_params=dict(MSEED_path=os.path.join(self.tmp.name, "ms")),
            exec_params=dict(verbose=verbose, encode_station_name=encode),
            trace_header=dict(net_starttime=(2025, 1, 1), inventory_source="src", net_description="desc",
                              net_no_stations=5, network="XX", sta_name_prefix="DAS", location="00"),
            stationxml_params=stationxml)

    def make_inventory(self, traces, **kw):
        built = []
        original = sx.Inventory

        class Capturing(original):
            def __init__(self, **k):
                super().__init__(**k)
                built.append(self)
        with patched(sx, Inventory=Capturing):
            sx.station_xml_creation(traces, self.params(**kw))
        return built[0]

    # ---- structure
    def test_one_network_with_a_station_and_hsf_channel_per_trace(self):
        inv = self.make_inventory([trace(i, 1000.0) for i in range(3)])
        net = inv.networks[0]
        self.assertEqual((net.code, net.selected_number_of_stations, net.total_number_of_stations), ("XX", 3, 5))
        self.assertEqual([s.code for s in net.stations], ["00000", "00001", "00002"])
        for station in net.stations:
            self.assertEqual(len(station.channels), 1)
            channel = station.channels[0]
            self.assertEqual((channel.code, channel.location_code, channel.sample_rate), ("HSF", "00", 1000.0))
        self.assertEqual(inv.source, "src")

    def test_azimuth_and_dip_use_the_channel_number_along_the_cable(self):
        self.make_inventory([trace(i, 1000.0) for i in (0, 4)])
        self.assertEqual(self.azimuth_calls, [(1, False), (5, False)])     # distance / dx + 1

    def test_site_name_uses_the_channel_number_or_the_decoded_station(self):
        plain = self.make_inventory([trace(7, 1000.0)]).networks[0].stations[0]
        self.assertEqual(plain.site.name, "DAS HSF channel no.00007")
        encoded = self.make_inventory([trace(7, 1000.0)], encode=True).networks[0].stations[0]
        self.assertEqual(encoded.site.name, "DAS HSF channel no.000D7")

    def test_response_equipment_and_operators_are_shared_between_channels(self):
        net = self.make_inventory([trace(i, 1000.0) for i in range(3)]).networks[0]
        channels = [s.channels[0] for s in net.stations]
        self.assertEqual(len({id(c.response) for c in channels}), 1)
        self.assertEqual(len({id(s.operators) for s in net.stations}), 1)
        for attr in ("sensor", "data_logger", "pre_amplifier"):
            self.assertEqual(len({id(getattr(c, attr)) for c in channels}), 1, attr)
        sensor, logger_, amplifier = (channels[0].sensor, channels[0].data_logger, channels[0].pre_amplifier)
        self.assertEqual(len({id(sensor), id(logger_), id(amplifier)}), 3, "three separate equipment objects")
        self.assertEqual(channels[0].equipments, [sensor, logger_, amplifier])
        self.assertEqual(CONSTRUCTED.count("Equipment"), 3)

    # ---- response
    def stages(self, **kw):
        steps = kw.pop("steps", None)
        rate = 1000.0
        for step in steps or []:
            rate /= step["factor"]
        inv = self.make_inventory([trace(i, rate) for i in range(2)], steps=steps, **kw)
        return inv.networks[0].stations[0].channels[0].response

    def test_no_decimation_has_a_gain_and_a_sensitivity_stage(self):
        stages = self.stages().response_stages
        self.assertEqual([s.stage_sequence_number for s in stages], [1, 2])
        self.assertEqual(stages[0].name, "Gain")
        self.assertEqual(stages[1].name, "Sensitivity")
        self.assertEqual(stages[1].stage_gain, 1.5e3)

    def test_each_decimation_step_adds_a_stage_in_order(self):
        stages = self.stages(steps=[FIR, CHEB]).response_stages
        self.assertEqual([s.stage_sequence_number for s in stages], [1, 2, 3, 4])
        fir_stage, cheb_stage, sensitivity = stages[1], stages[2], stages[3]
        self.assertEqual((fir_stage.decimation_factor, cheb_stage.decimation_factor), (5, 4))
        self.assertEqual(sensitivity.decimation_input_sample_rate, 1000.0 / 20)

    def test_fir_stage_carries_the_filter_and_its_delay(self):
        stage = self.stages(steps=[FIR]).response_stages[1]
        self.assertEqual(stage.numerator, FIR["fir"].tolist())
        self.assertEqual(stage.denominator, [])
        self.assertAlmostEqual(stage.decimation_delay, (21 - 1) / 2 / 1000.0)
        self.assertEqual(stage.decimation_correction, stage.decimation_delay)
        self.assertEqual(stage.decimation_input_sample_rate, 1000.0)
        self.assertIn("Linear-phase FIR", stage.name)

    def test_chebyshev_stage_is_zero_phase(self):
        inv = self.make_inventory([trace(i, 50.0) for i in range(2)], steps=[CHEB], original_rate=200.0)
        stage = inv.networks[0].stations[0].channels[0].response.response_stages[1]
        self.assertEqual(stage.numerator, CHEB["b"].tolist())
        self.assertEqual(stage.denominator, CHEB["a"].tolist())
        self.assertEqual((stage.decimation_delay, stage.decimation_correction), (0, 0))
        self.assertIn("Chebyshev", stage.name)

    def test_int32_output_adds_the_counts_to_units_stage(self):
        for resolution, gain in scaling.INT32_SCALES.items():
            with self.subTest(resolution=resolution):
                stages = self.stages(resolution=resolution).response_stages
                self.assertEqual(len(stages), 3)
                self.assertEqual(stages[2].stage_sequence_number, 3)
                self.assertEqual(stages[2].stage_gain, gain)
                self.assertEqual(stages[2].name, scaling._INT32_STAGE_TEXT[resolution][0])

    def test_instrument_sensitivity(self):
        response = self.stages()
        self.assertEqual(response.instrument_sensitivity.value, 1.5e3)
        self.assertEqual(response.instrument_sensitivity.frequency, 1.0)

    # ---- output and errors
    def test_file_is_written_as_validated_stationxml(self):
        self.make_inventory([trace(0, 1000.0)])
        path, fmt, validate = Inventory.written[0]
        self.assertEqual(os.path.basename(path), "RESP.XX.HSF.xml")
        self.assertEqual((fmt, validate), ("stationxml", True))
        self.assertTrue(os.path.isdir(os.path.dirname(path)))

    def test_verbose_two_plots_the_response(self):
        self.make_inventory([trace(0, 1000.0)], verbose=2)
        self.assertEqual(len(Response.plotted), 1)
        self.make_inventory([trace(0, 1000.0)], verbose=True)
        self.assertEqual(len(Response.plotted), 1, "only verbose == 2 plots")

    def test_missing_coordinates_stop_everything_before_writing(self):
        bad = trace(1, 1000.0, coordinates=dict(latitude=1.0, longitude=2.0))        # no elevation
        with LogCapture() as logs, self.assertRaises(KeyError):
            self.make_inventory([trace(0, 1000.0), bad])
        self.assertTrue(logs.has("has no elevation field", "WARNING"))
        self.assertEqual(Inventory.written, [])

    def test_decimation_history_must_explain_the_sampling_rate(self):
        with self.assertRaises(ValueError) as caught:
            self.make_inventory([trace(0, 1000.0)], steps=[FIR])                  # stream is not at 200 Hz
        self.assertIn("inconsistent", str(caught.exception))
        with self.assertRaises(ValueError):
            self.make_inventory([trace(0, 500.0)])                                # no steps but not the original rate
        self.assertEqual(Inventory.written, [])

    def test_unknown_int32_resolution_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_inventory([trace(0, 1000.0)], resolution="furlongs")


if __name__ == "__main__":
    unittest.main()
