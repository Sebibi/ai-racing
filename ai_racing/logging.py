import logging


def configure_logging(level: int | str = logging.INFO) -> None:
    """Set the default console logging format at an application entry point."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
