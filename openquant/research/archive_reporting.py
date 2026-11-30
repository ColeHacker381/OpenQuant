from dataclasses import dataclass

from .persistence import (
    ExperimentRecord,
    unpack_snapshot
)

from .reporting import money


@dataclass(frozen=True)
class ArchiveSummary:

    experiment_id: str

    name: str

    experiment_type: str

    trial_count: int | None

    cash_ev_cents: float | None

    status: str | None


def summarize_archive(
    record: ExperimentRecord
) -> ArchiveSummary:

    record.verify()

    results = unpack_snapshot(
        record.payload["results"]
    )

    experiment_type = record.experiment_type

    trials = None
    cash_ev = None
    status = None

    if experiment_type == "monte_carlo":

        trials = results["trial_count"]

        cash_ev = results["statistics"][
            "economics"
        ]["expected_net_cash_cents"]

    elif experiment_type == "optimization":

        optimization = results["optimization"]

        status = optimization["status"]

        trials = sum(
            evaluation["seed_plan"]["trial_count"]

            for stage in optimization["stages"]

            for evaluation in stage["evaluations"]
        )

        confirmation = optimization["confirmation"]

        if confirmation is not None:

            trials += (
                confirmation["seed_plan"]["trial_count"]
            )

            cash_ev = confirmation["statistics"][
                "economics"
            ]["expected_net_cash_cents"]

    elif experiment_type == "sensitivity":

        sensitivity = results["sensitivity"]

        reference = sensitivity["reference"]

        trials = (
            reference["seed_plan"]["trial_count"]

            + sum(
                scenario["seed_plan"]["trial_count"]

                for scenario in sensitivity["scenarios"]
            )
        )

        cash_ev = reference["statistics"][
            "economics"
        ]["expected_net_cash_cents"]

    return ArchiveSummary(
        experiment_id=record.experiment_id,

        name=record.name,

        experiment_type=experiment_type,

        trial_count=trials,

        cash_ev_cents=cash_ev,

        status=status
    )


def format_archive_summary(
    summary: ArchiveSummary
) -> str:

    trials = (
        "N/A"

        if summary.trial_count is None

        else f"{summary.trial_count:,}"
    )

    return (
        f"{summary.experiment_id} "
        f"{summary.name:<30} "
        f"{summary.experiment_type:<15} "
        f"{money(summary.cash_ev_cents):>12} "
        f"{trials:>10}"
    )

