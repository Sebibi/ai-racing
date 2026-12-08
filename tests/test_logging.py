import subprocess
import sys
import unittest


class LoggingTests(unittest.TestCase):
    def test_configuration_formats_and_filters_console_output(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import logging
from ai_racing.logging import configure_logging

configure_logging()
logger = logging.getLogger("ai_racing.test")
logger.debug("debug message")
logger.info("info message")
""",
            ],
            capture_output=True,
            check=True,
            text=True,
        )

        self.assertRegex(
            result.stderr,
            r"\d{4}-\d{2}-\d{2} .* INFO ai_racing\.test: info message\n",
        )
        self.assertNotIn("debug message", result.stderr)
