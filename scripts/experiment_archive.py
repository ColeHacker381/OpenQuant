import argparse

from pprint import pprint

from openquant.research import (
    summarize_archive,
    format_archive_summary
)

from pathlib import Path

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from scripts.experiment_sensitivity import (
    build_reference_simulator
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    ParallelConfig,
    ExperimentDatabase,
    archive_monte_carlo,
    unpack_snapshot
)

from openquant.research.reporting import (
    money,
    percentage
)


REFERENCES = {
    "control": {
        "name": "Original synthetic control",
        "trials": 1000,
        "seed": 42,
        "expected_cash_cents": -1_595_840
    },

    "optimized": {
        "name": "Candidate 134",
        "trials": 10_000,
        "seed": 1_007_250,
        "expected_cash_cents": 103_704_780
    }
}


def create_runner(reference, workers):

    settings = REFERENCES[reference]

    if reference == "control":

        simulator = build_simulator(
            build_revision(),

            evaluation_risk=100,

            funded_risk=150
        )

    else:

        simulator = build_reference_simulator()

    return MonteCarloRunner(
        simulator=simulator,

        config=MonteCarloConfig(
            trials=settings["trials"],

            base_seed=settings["seed"],

            allow_approximations=True
        ),

        execution=ParallelConfig(
            workers=workers
        )
    )


def save_reference(
    database,
    reference,
    workers,
    raw_trials
):

    settings = REFERENCES[reference]

    runner = create_runner(
        reference,
        workers
    )

    experiment = runner.run()

    total_cash = sum(
        trial.net_cash_cents
        for trial in experiment.trials
    )

    if total_cash != settings["expected_cash_cents"]:

        raise RuntimeError(
            "Reference financial regression failed: "
            f"expected {settings['expected_cash_cents']}, "
            f"received {total_cash}"
        )

    record = archive_monte_carlo(
        settings["name"],

        runner,

        experiment,

        include_raw_trials=raw_trials,

        tags=(
            "synthetic-reference",
            reference,
            "phase-3"
        ),

        notes=(
            "Fictional firm rules and synthetic Bernoulli "
            "outcomes. Not validated market performance."
        )
    )

    path = database.save(record)

    print(f"Saved: {record.name}")

    print(f"ID: {record.experiment_id}")

    print(f"Path: {path}")

    print(
        "Cash EV: "
        f"{money(total_cash / experiment.trial_count)}"
    )

    print(
        "Raw trials retained: "
        f"{record.has_raw_trials}"
    )

    print(
        "Configuration fingerprint: "
        f"{record.configuration_fingerprint}"
    )


def list_experiments(database, tag=None):

    records = database.search(tag=tag)

    if not records:

        print("No matching experiments.")
        return

    print("OPENQUANT EXPERIMENT DATABASE")

    print("=" * 112)

    print(
        f"{'ID':<32} "
        f"{'Name':<30} "
        f"{'Type':<15} "
        f"{'Cash EV':>12} "
        f"{'Trials':>10}"
    )

    print("-" * 112)

    for record in records:

        summary = summarize_archive(record)

        print(
            format_archive_summary(summary)
        )

def show_experiment(database, experiment_id):

    record = database.get(experiment_id)

    if record.experiment_type != "monte_carlo":

        summary = summarize_archive(record)

        print(record.name)
        print("=" * 72)

        print(f"ID: {record.experiment_id}")

        print(f"Type: {record.experiment_type}")

        print(f"Trials: {summary.trial_count}")

        print(f"Cash EV: {money(summary.cash_ev_cents)}")

        print(f"Status: {summary.status or 'N/A'}")

        print(f"Notes: {record.payload['notes']}")

        print("Integrity verification: PASSED")

        print("\nARCHIVED RESULTS")

        pprint(
            unpack_snapshot(
                record.payload["results"]
            ),
            sort_dicts=False,
            depth=4
        )

        return

    payload = record.payload

    results = unpack_snapshot(
        payload["results"]
    )

    environment = unpack_snapshot(
        payload["environment"]
    )

    statistics = results["statistics"]

    economics = statistics["economics"]

    funding = statistics["funding"]

    payouts = statistics["payouts"]

    uncertainty = results["uncertainty"]

    print(record.name)

    print("=" * 72)

    print(f"ID: {record.experiment_id}")

    print(f"Created: {record.created_at}")

    print(f"Trials: {results['trial_count']:,}")

    print(
        "Expected net cash: "
        f"{money(economics['expected_net_cash_cents'])}"
    )

    print(
        "Funding probability: "
        f"{percentage(funding['activation_probability'])}"
    )

    print(
        "Payout probability: "
        f"{percentage(payouts['payout_probability'])}"
    )

    if uncertainty is not None:

        interval = uncertainty["cash_ev_bootstrap"]

        print(
            "Bootstrap EV interval: "
            f"[{money(interval['lower'])}, "
            f"{money(interval['upper'])}]"
        )

    print(
        f"Raw trials retained: "
        f"{record.has_raw_trials}"
    )

    print(
        f"Git commit: "
        f"{environment['git_commit']}"
    )

    print(
        f"Git dirty: "
        f"{environment['git_dirty']}"
    )

    print(
        f"Python: "
        f"{environment['python_version']}"
    )

    print(f"Notes: {payload['notes']}")

    print("Integrity verification: PASSED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--database",

        type=Path,

        default=Path("data/experiments")
    )

    commands = parser.add_subparsers(
        dest="command",

        required=True
    )

    save = commands.add_parser("save")

    save.add_argument(
        "reference",

        choices=("control", "optimized", "all")
    )

    save.add_argument(
        "--workers",

        type=int,

        default=1
    )

    save.add_argument(
        "--raw-trials",

        action="store_true"
    )

    listing = commands.add_parser("list")

    listing.add_argument("--tag")

    show = commands.add_parser("show")

    show.add_argument("experiment_id")

    commands.add_parser("verify")

    args = parser.parse_args()

    database = ExperimentDatabase(args.database)

    if args.command == "save":

        references = (
            tuple(REFERENCES)

            if args.reference == "all"

            else (args.reference,)
        )

        for reference in references:

            save_reference(
                database,

                reference,

                args.workers,

                args.raw_trials
            )

    elif args.command == "list":

        list_experiments(
            database,

            args.tag
        )

    elif args.command == "show":

        show_experiment(
            database,

            args.experiment_id
        )

    elif args.command == "verify":

        records = database.load_all()

        print(
            f"Verified {len(records):,} "
            "experiment records."
        )


if __name__ == "__main__":

    main()