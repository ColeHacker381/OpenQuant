from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Callable, Iterable, Iterator
from multiprocessing import get_context
from typing import TypeVar
import os


T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class ParallelConfig:

    workers: int = 1

    chunk_size: int = 64

    def __post_init__(self):

        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("Worker count must be a positive integer")

        if type(self.chunk_size) is not int or self.chunk_size < 1:
            raise ValueError("Chunk size must be a positive integer")

    @property
    def enabled(self) -> bool:

        return self.workers > 1

    @classmethod
    def automatic(
        cls,
        *,
        reserve_cores: int = 1,
        chunk_size: int = 64
    ):

        if type(reserve_cores) is not int or reserve_cores < 0:
            raise ValueError("Invalid reserved core count")

        available = getattr(
            os,
            "process_cpu_count",
            os.cpu_count
        )() or 1

        return cls(
            workers=max(1, available - reserve_cores),
            chunk_size=chunk_size
        )

def ordered_map(
    function: Callable[[T], R],
    items: Iterable[T],
    config: ParallelConfig = ParallelConfig(),
    *,
    initializer: Callable[..., None] | None = None,
    initargs: tuple = ()
) -> Iterator[R]:

    if not callable(function):
        raise TypeError("Expected a callable worker function")

    if not isinstance(config, ParallelConfig):
        raise TypeError("Invalid parallel configuration")

    if not config.enabled:

        if initializer is not None:
            initializer(*initargs)

        for item in items:

            yield function(item)

        return

    context = get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=config.workers,

        mp_context=context,

        initializer=initializer,

        initargs=initargs
    ) as executor:

        yield from executor.map(
            function,

            items,

            chunksize=config.chunk_size
        )

