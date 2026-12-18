import logging
from logging.handlers import RotatingFileHandler


def configure_logging(directory):
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("overlay")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    for name, level in (("processing.log", logging.INFO), ("errors.log", logging.WARNING)):
        handler = RotatingFileHandler(directory / name, maxBytes=5_000_000, backupCount=3,
                                      encoding="utf-8")
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger
