from statistics import stdev
from time import perf_counter

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from scripts.experiment_statistics import (
    build_configurations
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    BootstrapConfig,
    analyze_uncertainty,
    analyze_upper_tail,
    compare_paired,
    required_sample_size
)

from openquant.research.reporting import (
    money,
    percentage
)

from openquant.research.uncertainty import (
    align_trials
)


TRIALS = 10_000

BASE_SEED = 10_042

BOOTSTRAP = BootstrapConfig(
    resamples=2000,
    seed=2026,
    confidence=0.95
)


def print_interval(
    name,
    interval,
    formatter=money
):

    if interval is None:
        print(f"{name}: N/A")
        return

    print(
        f"{name}: "
        f"{formatter(interval.estimate)}"
        f" [{formatter(interval.lower)}, "
        f"{formatter(interval.upper)}]"
    )


def print_experiment(name, experiment):

    started = perf_counter()

    uncertainty = analyze_uncertainty(
        experiment,
        BOOTSTRAP
    )

    print("\n" + "=" * 72)
    print(name)
    print("=" * 72)

    print(f"Trials: {experiment.trial_count:,}")

    print("\n95% CONFIDENCE INTERVALS")

    print_interval(
        "Cash EV (normal)",
        uncertainty.cash_ev_normal
    )

    print_interval(
        "Cash EV (bootstrap)",
        uncertainty.cash_ev_bootstrap
    )

    print_interval(
        "Evaluation pass",
        uncertainty.evaluation_pass,
        percentage
    )

    print_interval(
        "Funding",
        uncertainty.funding,
        percentage
    )

    print_interval(
        "Payout",
        uncertainty.payout,
        percentage
    )

    print_interval(
        "Payout given funding",
        uncertainty.payout_given_funding,
        percentage
    )

    print_interval(
        "Profitable accounts",
        uncertainty.profitable,
        percentage
    )

    print("\nUPPER TAIL CONTRIBUTION")

    for fraction in (0.01, 0.05, 0.10):

        tail = analyze_upper_tail(
            experiment,
            fraction
        )

        print(f"\nTop {fraction:.0%} of accounts")

        print(f"Accounts: {tail.account_count:,}")

        print(
            "Share of payout revenue: "
            f"{percentage(tail.payout_revenue_share)}"
        )

        print(
            "Mean cash in upper tail: "
            f"{money(tail.tail_mean_cash_cents)}"
        )

        print(
            "Mean cash excluding upper tail: "
            f"{money(tail.remaining_mean_cash_cents)}"
        )

    cash = [
        trial.net_cash_cents
        for trial in experiment.trials
    ]

    deviation = stdev(cash)

    print("\nAPPROXIMATE SAMPLE REQUIREMENTS")

    for margin in (20, 10, 5, 2, 1):

        required = required_sample_size(
            deviation,
            margin * 100
        )

        print(
            f"Margin +/- ${margin}: "
            f"{required:,} trials"
        )

    print(
        f"\nSimulation runtime: "
        f"{experiment.elapsed_seconds:.3f} s"
    )

    print(
        f"Analysis runtime: "
        f"{perf_counter() - started:.3f} s"
    )


def print_comparison(control, candidate):

    comparison = compare_paired(
        control,
        candidate,
        common_paths_confirmed=True,
        bootstrap=BOOTSTRAP
    )

    print("\n" + "=" * 72)
    print("PAIRED POLICY COMPARISON")
    print("=" * 72)

    print(
        "Control EV: "
        f"{money(comparison.control_ev_cents)}"
    )

    print(
        "Candidate EV: "
        f"{money(comparison.candidate_ev_cents)}"
    )

    print(
        "EV difference: "
        f"{money(comparison.difference_cents)}"
    )

    print_interval(
        "Paired normal interval",
        comparison.normal_interval
    )

    print_interval(
        "Paired bootstrap interval",
        comparison.bootstrap_interval
    )

    print(
        "Candidate better: "
        f"{percentage(comparison.candidate_better_probability)}"
    )

    print(
        "Control better: "
        f"{percentage(comparison.control_better_probability)}"
    )

    print(
        "Identical cash outcome: "
        f"{percentage(comparison.identical_probability)}"
    )

    if comparison.statistically_superior:

        print("\nResult: candidate superior")

    elif comparison.statistically_inferior:

        print("\nResult: candidate inferior")

    else:

        print("\nResult: inconclusive difference")

    differences = [
        second.net_cash_cents
        - first.net_cash_cents

        for first, second in align_trials(
            control,
            candidate
        )
    ]

    print("\nPAIRED SAMPLE REQUIREMENTS")

    for margin in (10, 5, 2, 1):

        required = required_sample_size(
            stdev(differences),
            margin * 100
        )

        print(
            f"Difference margin +/- ${margin}: "
            f"{required:,} paired trials"
        )


def main():

    base = build_simulator(
        build_revision(),
        evaluation_risk=100,
        funded_risk=150
    )

    experiments = {}

    for name, simulator in (
        build_configurations(base).items()
    ):

        runner = MonteCarloRunner(
            simulator=simulator,

            config=MonteCarloConfig(
                trials=TRIALS,
                base_seed=BASE_SEED,
                allow_approximations=True
            )
        )

        experiment = runner.run()

        experiments[name] = experiment

        print_experiment(name, experiment)

    print_comparison(
        experiments["CONTROL"],
        experiments["DAILY PROFIT OBJECTIVES"]
    )


if __name__ == "__main__":
    main()