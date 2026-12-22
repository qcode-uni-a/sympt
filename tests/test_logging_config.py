"""The colored messages."""

import logging

from colorama import Fore, Style

from sympt.logging_config import ColoredFormatter, setup_logger


def test_messages_are_colored_by_level() -> None:
    formatter = ColoredFormatter("%(message)s")
    for level, color in ((logging.INFO, Fore.GREEN), (logging.ERROR, Fore.RED), (5, "")):
        record = logging.LogRecord("sympt", level, __file__, 1, "message", None, None)
        assert formatter.format(record) == f"{color}message{Style.RESET_ALL}"


def test_a_logger_is_set_up_once() -> None:
    logger = setup_logger("sympt.test", logging.WARNING)
    assert logger.level == logging.WARNING and len(logger.handlers) == 1
    # a second call changes the level, and adds no second handler (every message would appear twice)
    assert setup_logger("sympt.test", logging.ERROR) is logger
    assert logger.level == logging.ERROR and len(logger.handlers) == 1
