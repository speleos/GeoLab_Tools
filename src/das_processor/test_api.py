"""The package keeps working for existing imports and call signatures."""
import inspect
import unittest

from _support import package

pkg = package()
dp = pkg.das_processor

MOVED_PUBLIC_NAMES = {
    "das_io": ["DictFile", "DASDataFrame", "load_DAS_files", "find_DAS_files", "get_data_indexes",
               "get_filemeta", "save_to_DAS_file", "str2datetime", "create_time_axis", "unwrap", "wrap",
               "convert_index_to_rel_time", "save", "load", "load_keys"],
    "coords": ["get_coordinates", "get_azimuth_dip", "degrade_coordinates", "encode_station_name",
               "clear_coords_cache", "get_travel_times"],
    "filters": ["design_decimation_fir", "get_cheby2_coeffs", "zerophase_effective_fir",
                "zerophase_chebyshev_lowpass_filter"],
    "scaling": ["check_int32_scaling", "INT32_SCALES", "INT32_MAX"],
    "stationxml": ["station_xml_creation"],
    "s3": ["get_data_from_S3"],
}
PLOT_METHODS = ["plot_channel_map", "plot_cross_correlation_heatmap", "plot_cross_correlation_lines",
                "plot_spectrogram", "plot_hilbert_envelope", "plot_seismic_2d", "plot_seismic_zoom",
                "plot_seismic_section", "plot_seismic_enhanced", "plot_record_sections"]


class ReExports(unittest.TestCase):
    def test_moved_names_are_importable_from_das_processor(self):
        for module, names in MOVED_PUBLIC_NAMES.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertTrue(hasattr(dp, name), f"das_processor.{name} is missing")
                    self.assertIs(getattr(dp, name), getattr(getattr(pkg, module), name))

    def test_main_entry_points_exist(self):
        for name in ("DASProcessor", "process_events", "create_global_params"):
            self.assertTrue(callable(getattr(dp, name)), name)


class ProcessorMethods(unittest.TestCase):
    def test_plot_methods_come_from_the_mixin(self):
        self.assertIn(pkg.plotting.PlottingMixin, dp.DASProcessor.__mro__)
        for name in PLOT_METHODS:
            with self.subTest(name=name):
                self.assertIs(getattr(dp.DASProcessor, name), getattr(pkg.plotting.PlottingMixin, name))

    def test_whale_entry_points(self):
        sig = inspect.signature(dp.DASProcessor.baleen_whale_detector)
        for name in ("event", "species", "template", "template_fs", "detection_mode", "channel_idx",
                     "band_detect", "env_win", "thresh", "min_dist", "search_win_sec", "corr_thresh",
                     "spec_source", "spec_fmin", "spec_fmax", "cmap", "stream", "report", "plot",
                     "save_path", "show"):
            self.assertIn(name, sig.parameters)
        self.assertEqual(sig.parameters["event"].default, None)

    def test_chain_steps_receive_event_and_suffix(self):
        """run_process_chain injects ``event`` and ``suffix`` into steps that accept them."""
        for name in ("detect_whales", "plot_record_sections", "plot_seismic_section", "plot_seismic_enhanced"):
            params = inspect.signature(getattr(dp.DASProcessor, name)).parameters
            with self.subTest(step=name):
                self.assertIn("event", params)
                self.assertIn("suffix", params)
                self.assertFalse(any(p.kind is inspect.Parameter.VAR_KEYWORD and name == "detect_whales"
                                     for p in params.values()),
                                 "detect_whales must not take **kwargs, so stray chain keys are filtered")


if __name__ == "__main__":
    unittest.main()
