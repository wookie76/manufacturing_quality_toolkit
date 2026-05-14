"""Runtime helpers."""
from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

from loguru import logger


@contextmanager
def timed_step(name: str) -> Iterator[None]:
    """Log a timed phase without cluttering business logic."""
    start = perf_counter()
    logger.info("Starting: {}", name)
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        logger.info("Finished: {} in {:.2f}s", name, elapsed)
