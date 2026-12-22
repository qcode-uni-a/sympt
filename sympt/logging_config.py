import logging

from colorama import Fore, Style


# Define a custom logging formatter for colored output
class ColoredFormatter(logging.Formatter):
    """A logging formatter that colors each message by its level (colorama)."""

    LEVEL_COLORS = {
        logging.DEBUG: Fore.CYAN,
        logging.INFO: Fore.GREEN,
        logging.WARNING: Fore.YELLOW,
        logging.ERROR: Fore.RED,
        logging.CRITICAL: Fore.MAGENTA,
    }

    def format(self, record: logging.LogRecord) -> str:
        color = self.LEVEL_COLORS.get(record.levelno, "")
        message = super().format(record)
        return f"{color}{message}{Style.RESET_ALL}"


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Sets up and returns a logger with a colored formatter.

    Parameters
    ----------
    name : str
        The name of the logger, usually the module's `__name__`.
    level : int, optional
        The logging level of the logger and of its console handler (default is logging.INFO). A logger that
        already has handlers only gets its own level set.

    Returns
    -------
    logging.Logger
        The logger, with a console handler that prints colored messages (added on the first call).
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding multiple handlers if the logger is reused
    if not logger.handlers:
        # Create a console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)

        # Apply the custom formatter
        formatter = ColoredFormatter("%(message)s")
        console_handler.setFormatter(formatter)

        # Add the handler to the logger
        logger.addHandler(console_handler)

    return logger
