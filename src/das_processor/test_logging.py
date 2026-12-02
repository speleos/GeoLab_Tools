"""Console and file logging: levels follow exec_params['verbose'], every module reaches both."""
import contextlib
import io
import logging
import os
import tempfile
import unittest

from _support import package, patched

pkg = package()
_log = pkg._log
TRACE = _log.TRACE


class LoggingSetup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.package_logger = logging.getLogger(pkg.name)
        self.root = logging.getLogger()
        self.saved_root = (list(self.root.handlers), self.root.level)
        self.saved_pkg = list(self.package_logger.handlers)
        patcher = patched(_log, _CONSOLE_HANDLER=None, _LOG_FILE=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._restore)

    def _restore(self):
        for h in list(self.root.handlers):
            if h not in self.saved_root[0]:
                h.close()
        self.root.handlers[:] = self.saved_root[0]
        self.root.setLevel(self.saved_root[1])
        self.package_logger.handlers[:] = self.saved_pkg

    def run_logging(self, verbose):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            _log._setup_logging(self.tmp.name, verbose=verbose)
            for module in ("coords", "whale", "das_io", "plotting"):
                child = logging.getLogger(f"{pkg.name}.{module}")
                child.log(TRACE, f"{module}-trace")
                child.debug(f"{module}-debug")
                child.info(f"{module}-info")
            logging.getLogger(f"{pkg.name}.coords").warning("careful")
            logging.getLogger(f"{pkg.name}.coords").error("ERROR: already prefixed")
        return buffer.getvalue()

    def test_default_shows_info_and_above_only(self):
        out = self.run_logging(0)
        for module in ("coords", "whale", "das_io", "plotting"):
            self.assertIn(f"{module}-info", out)
            self.assertNotIn(f"{module}-debug", out)
        self.assertNotIn("-trace", out)

    def test_warnings_get_a_prefix_but_not_twice(self):
        out = self.run_logging(0).splitlines()
        self.assertIn("WARNING: careful", out)
        self.assertIn("ERROR: already prefixed", out)

    def test_verbose_one_adds_debug(self):
        out = self.run_logging(True)
        self.assertIn("coords-debug", out)
        self.assertNotIn("-trace", out)

    def test_verbose_two_adds_trace(self):
        out = self.run_logging(2)
        self.assertIn("coords-trace", out)
        self.assertIn("coords-debug", out)

    def test_console_level_mapping(self):
        self.assertEqual(_log._console_level(None), logging.INFO)
        self.assertEqual(_log._console_level(False), logging.INFO)
        self.assertEqual(_log._console_level(True), logging.DEBUG)
        self.assertEqual(_log._console_level(1), logging.DEBUG)
        self.assertEqual(_log._console_level(2), TRACE)
        self.assertEqual(_log._console_level("garbage"), logging.DEBUG)

    def test_log_file_gets_debug_from_every_module_but_not_trace(self):
        self.run_logging(0)
        with open(_log._LOG_FILE) as fh:
            text = fh.read()
        self.assertIn("whale-debug", text)
        self.assertIn("das_io-info", text)
        self.assertNotIn("-trace", text)
        self.assertTrue(os.path.basename(_log._LOG_FILE).startswith("DAS_processor_"))

    def test_other_libraries_debug_output_stays_out_of_the_log_file(self):
        self.run_logging(0)
        logging.getLogger("boto3").debug("library-noise")
        with open(_log._LOG_FILE) as fh:
            self.assertNotIn("library-noise", fh.read())

    def test_setup_is_idempotent(self):
        self.run_logging(0)
        first_file = _log._LOG_FILE
        handlers = len(self.package_logger.handlers)
        self.run_logging(0)
        self.assertEqual(_log._LOG_FILE, first_file)
        self.assertEqual(len(self.package_logger.handlers), handlers)

    def test_an_existing_console_handler_is_respected(self):
        own = logging.StreamHandler(io.StringIO())
        self.root.addHandler(own)
        before = len(self.package_logger.handlers)
        _log._ensure_console_handler(1)
        self.assertEqual(len(self.package_logger.handlers), before)
        self.assertIsNone(_log._CONSOLE_HANDLER)


if __name__ == "__main__":
    unittest.main()
