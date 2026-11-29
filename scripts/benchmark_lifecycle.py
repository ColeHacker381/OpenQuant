from dataclasses import replace
from statistics import median
from time import perf_counter

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)


TRIALS = 1000

REPEATS = 3

BASE_SEED = 42


def run_batch(simulator, trials=TRIALS):

    return [
        simulator.run(
            seed=BASE_SEED + index,
            account_id=f"benchmark_{index:06d}"
        )

        for index in range(trials)
    ]


def benchmark(
    simulator,
    *,
    trials=TRIALS,
    repeats=REPEATS
):

    runtimes = []

    reference = None

    # Warm-up run.
    simulator.run(BASE_SEED)

    for _ in range(repeats):

        start = perf_counter()

        results = run_batch(
            simulator,
            trials
        )

        elapsed = perf_counter() - start

        runtimes.append(elapsed)

        if reference is None:

            reference = results

        else:

            assert results == reference, (
                "Simulation results changed "
                "between identical benchmark runs"
            )

    runtime = median(runtimes)

    total_trades = sum(
        result.lifecycle.total_trades
        for result in reference
    )

    total_sessions = sum(
        result.sessions_consumed
        for result in reference
    )

    total_cash = sum(
        result.net_cash_cents
        for result in reference
    )

    print(
        f"Strict mode: "
        f"{simulator.config.strict}"
    )

    print(f"Accounts: {trials:,}")

    print(f"Trades: {total_trades:,}")

    print(f"Sessions: {total_sessions:,}")

    print(f"Median runtime: {runtime:.6f} s")

    print(
        f"Account throughput: "
        f"{trials / runtime:,.2f} accounts/s"
    )

    print(
        f"Trade throughput: "
        f"{total_trades / runtime:,.2f} trades/s"
    )

    print(
        f"Session throughput: "
        f"{total_sessions / runtime:,.2f} sessions/s"
    )

    print(
        f"Total net cash: "
        f"${total_cash / 100:,.2f}"
    )

    return reference


def main():

    revision = build_revision()

    simulator = build_simulator(
        revision,
        evaluation_risk=100,
        funded_risk=150
    )

    fast = replace(
        simulator,

        config=replace(
            simulator.config,
            strict=False
        )
    )

    strict = replace(
        simulator,

        config=replace(
            simulator.config,
            strict=True
        )
    )

    print("OPENQUANT LIFECYCLE BENCHMARK")

    print("=" * 60)

    fast_results = benchmark(fast)

    print("\n" + "=" * 60)

    strict_results = benchmark(strict)

    assert fast_results == strict_results

    print(
        "\nStrict and fast results "
        "are identical."
    )


if __name__ == "__main__":

    main()