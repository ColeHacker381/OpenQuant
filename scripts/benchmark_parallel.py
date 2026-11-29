import argparse
import os

from statistics import median
from dataclasses import replace
from time import perf_counter

from scripts.experiment_sensitivity import (
    build_reference_simulator
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    ParallelConfig
)


def fingerprint(experiment):

    return (
        experiment.trial_count,

        sum(
            trial.net_cash_cents
            for trial in experiment.trials
        ),

        sum(
            trial.simulation.lifecycle.reached_funded
            for trial in experiment.trials
        ),

        sum(
            trial.simulation.lifecycle.received_payout
            for trial in experiment.trials
        ),

        sum(
            trial.simulation.lifecycle.total_trades
            for trial in experiment.trials
        ),

        sum(
            trial.simulation.sessions_consumed
            for trial in experiment.trials
        )
    )


def benchmark(runner, execution, repeats):

    runtimes = []

    reference = None

    for _ in range(repeats):

        candidate = replace(
            runner,
            execution=execution
        )

        started = perf_counter()

        experiment = candidate.run()

        runtimes.append(
            perf_counter() - started
        )

        if reference is None:

            reference = experiment

        elif experiment.trials != reference.trials:

            raise AssertionError(
                "Repeated execution changed trial results"
            )

    return median(runtimes), reference


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=5000
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8]
    )

    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=[64, 256]
    )

    parser.add_argument(
        "--strict",
        action="store_true"
    )

    args = parser.parse_args()

    if args.trials < 2:
        parser.error("At least two trials are required")

    if args.repeats < 1:
        parser.error("At least one repeat is required")

    if any(worker < 1 for worker in args.workers):
        parser.error("Worker counts must be positive")

    if any(size < 1 for size in args.chunk_sizes):
        parser.error("Chunk sizes must be positive")

    simulator = build_reference_simulator()

    simulator = replace(
        simulator,

        config=replace(
            simulator.config,

            strict=args.strict
        )
    )

    runner = MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=args.trials,

            base_seed=1_007_250,

            allow_approximations=True
        )
    )

    print("OPENQUANT PARALLEL BENCHMARK")

    print("=" * 72)

    print(f"Logical CPUs: {os.cpu_count()}")

    print(f"Trials: {args.trials:,}")

    print(f"Repeats: {args.repeats}")

    print(f"Strict mode: {args.strict}")

    print()

    serial_time, serial = benchmark(
        runner,

        ParallelConfig(workers=1),

        args.repeats
    )

    baseline = fingerprint(serial)

    print(
        f"Serial runtime: "
        f"{serial_time:.4f} s"
    )

    print(
        f"Serial throughput: "
        f"{args.trials / serial_time:,.2f} accounts/s"
    )

    print(f"Reference fingerprint: {baseline}")

    print()

    print(
        f"{'Workers':>8} "
        f"{'Chunk':>8} "
        f"{'Time (s)':>12} "
        f"{'Accounts/s':>14} "
        f"{'Speedup':>10} "
        f"{'Efficiency':>12}"
    )

    print("-" * 72)

    fastest = (
        serial_time,
        ParallelConfig(workers=1)
    )

    for workers in sorted(set(args.workers)):

        if workers == 1:
            continue

        for chunk_size in sorted(
            set(args.chunk_sizes)
        ):

            execution = ParallelConfig(
                workers=workers,
                chunk_size=chunk_size
            )

            elapsed, experiment = benchmark(
                runner,

                execution,

                args.repeats
            )

            if fingerprint(experiment) != baseline:

                raise AssertionError(
                    "Financial fingerprint mismatch"
                )

            if experiment.trials != serial.trials:

                raise AssertionError(
                    "Serial and parallel trials differ"
                )

            speedup = serial_time / elapsed

            efficiency = speedup / workers

            print(
                f"{workers:>8} "
                f"{chunk_size:>8} "
                f"{elapsed:>12.4f} "
                f"{args.trials / elapsed:>14,.2f} "
                f"{speedup:>9.2f}x "
                f"{efficiency:>11.2%}",
                flush=True
            )

            if elapsed < fastest[0]:

                fastest = (
                    elapsed,
                    execution
                )

    print()

    print("=" * 72)

    print("BEST OBSERVED CONFIGURATION")

    print(f"Workers: {fastest[1].workers}")

    print(f"Chunk size: {fastest[1].chunk_size}")

    print(f"Runtime: {fastest[0]:.4f} s")

    print(
        f"Speedup: "
        f"{serial_time / fastest[0]:.2f}x"
    )

    print()

    print(
        "All parallel trial results "
        "are identical to serial execution."
    )


if __name__ == "__main__":

    main()