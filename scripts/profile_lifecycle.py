import cProfile
import pstats
import argparse
import tracemalloc

from pathlib import Path
from time import perf_counter
from dataclasses import replace

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)


def build_workload(strict=False):

    simulator = build_simulator(
        build_revision(),

        evaluation_risk=100,

        funded_risk=150
    )

    return replace(
        simulator,

        config=replace(
            simulator.config,

            strict=strict
        )
    )


def workload(simulator, trials):

    net_cash = 0

    for index in range(trials):

        result = simulator.run(
            seed=42 + index,

            account_id=f"profile_{index:06d}"
        )

        net_cash += result.net_cash_cents

    return net_cash


def profile_cpu(simulator, trials):

    directory = Path("data/results")

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output = directory / "lifecycle.prof"

    profiler = cProfile.Profile()

    profiler.enable()

    total_cash = workload(
        simulator,
        trials
    )

    profiler.disable()

    profiler.dump_stats(output)

    stats = pstats.Stats(profiler)

    stats.strip_dirs()

    print("\nCUMULATIVE TIME")
    print("=" * 70)

    stats.sort_stats(
        "cumulative"
    ).print_stats(35)

    print("\nINTERNAL TIME")
    print("=" * 70)

    stats.sort_stats(
        "tottime"
    ).print_stats(35)

    print(
        f"\nTotal net cash: "
        f"${total_cash / 100:,.2f}"
    )

    print(f"Profile saved to: {output}")


def profile_memory(simulator, trials):

    tracemalloc.start()

    start = perf_counter()

    total_cash = workload(
        simulator,
        trials
    )

    elapsed = perf_counter() - start

    current, peak = (
        tracemalloc.get_traced_memory()
    )

    snapshot = tracemalloc.take_snapshot()

    tracemalloc.stop()

    print("\nMEMORY PROFILE")
    print("=" * 70)

    print(
        f"Current traced memory: "
        f"{current / 1024**2:.3f} MiB"
    )

    print(
        f"Peak traced memory: "
        f"{peak / 1024**2:.3f} MiB"
    )

    print(f"Runtime: {elapsed:.3f} s")

    print(
        f"Total net cash: "
        f"${total_cash / 100:,.2f}"
    )

    print("\nLargest retained allocations:")

    for stat in snapshot.statistics(
        "lineno"
    )[:15]:

        print(stat)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--strict",
        action="store_true"
    )

    parser.add_argument(
        "--memory",
        action="store_true"
    )

    args = parser.parse_args()

    if args.trials <= 0:

        parser.error(
            "--trials must be positive"
        )

    simulator = build_workload(
        strict=args.strict
    )

    if args.memory:

        profile_memory(
            simulator,
            args.trials
        )

    else:

        profile_cpu(
            simulator,
            args.trials
        )


if __name__ == "__main__":

    main()