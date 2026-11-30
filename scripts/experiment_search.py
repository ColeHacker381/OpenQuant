from dataclasses import replace
import argparse
from openquant.research import ParallelConfig

from openquant.research import (
    ExperimentDatabase,
    archive_optimization
)

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.research import (
    ParameterAxis,
    ParameterSpace,
    ParameterSearch,
    SearchConfig,
    SearchStage,
    SearchObjective,
    BootstrapConfig,
    format_research_report
)

from openquant.research.optimization import (
    rank_evaluations
)

from openquant.research.reporting import (
    money,
    percentage
)


def build_space(smoke=False):

    return ParameterSpace(
        axes=(
            ParameterAxis(
                "evaluation_risk",
                (100, 300)
                if smoke
                else (100, 200, 300, 500, 750)
            ),

            ParameterAxis(
                "funded_risk",
                (150, 250)
                if smoke
                else (100, 150, 250, 400)
            ),

            ParameterAxis(
                "evaluation_trade_limit",
                (1, None)
                if smoke
                else (1, 2, None)
            ),

            ParameterAxis(
                "funded_trade_limit",
                (1, None)
            ),

            ParameterAxis(
                "daily_profit_target",
                (None, 300)
            )
        )
    )


def build_factory(base):

    def factory(candidate):

        values = candidate.as_dict()

        daily_target = values["daily_profit_target"]

        target_cents = (
            None
            if daily_target is None
            else daily_target * 100
        )

        return replace(
            base,

            risk_policies=StageRiskPolicies(
                evaluation=FixedRiskPolicy(
                    values["evaluation_risk"] * 100
                ),

                funded=FixedRiskPolicy(
                    values["funded_risk"] * 100
                ),

                live=base.risk_policies.live
            ),

            session_policies=StageSessionPolicies(
                evaluation=SessionTradingPolicy(
                    maximum_trades=(
                        values["evaluation_trade_limit"]
                    ),
                    profit_target_cents=target_cents
                ),

                funded=SessionTradingPolicy(
                    maximum_trades=(
                        values["funded_trade_limit"]
                    ),
                    profit_target_cents=target_cents
                ),

                live=base.session_policies.live
            )
        )

    return factory


def progress(stage, completed, total):

    if completed == total or completed % 10 == 0:

        print(
            f"{stage}: "
            f"{completed:,}/{total:,} candidates",
            flush=True
        )


def print_stage(result):

    print("\n" + "=" * 72)
    print(result.stage.name.upper())
    print("=" * 72)

    print(f"Candidates: {result.candidate_count:,}")

    print(f"Survivors: {len(result.survivors):,}")

    ranked = rank_evaluations(
        result.evaluations
    )

    for evaluation in ranked[:10]:

        stats = evaluation.statistics

        print(
            f"\nCandidate {evaluation.candidate.candidate_id}"
        )

        print(evaluation.candidate)

        print(
            "Cash EV: "
            f"{money(stats.economics.expected_net_cash_cents)}"
        )

        print(
            "Funding: "
            f"{percentage(stats.funding.activation_probability)}"
        )

        print(
            "Payout: "
            f"{percentage(stats.payouts.payout_probability)}"
        )

        print(
            "EV interval: "
            f"[{money(evaluation.cash_interval.lower)}, "
            f"{money(evaluation.cash_interval.upper)}]"
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    parser.add_argument(
        "--save",
        action="store_true"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=64
    )

    args = parser.parse_args()

    execution = ParallelConfig(
        workers=args.workers,
        chunk_size=args.chunk_size
    )

    revision = build_revision()

    base = build_simulator(
        revision,
        evaluation_risk=100,
        funded_risk=150
    )

    if args.smoke:

        stages = (
            SearchStage("screening", 20, 4),
            SearchStage("refinement", 50, 1)
        )

        confirmation_trials = 100

    else:

        stages = (
            SearchStage("screening", 250, 12),
            SearchStage("refinement", 2000, 3),
            SearchStage("selection", 5000, 1)
        )

        confirmation_trials = 10_000

    search = ParameterSearch(
        space=build_space(args.smoke),

        factory=build_factory(base),

        config=SearchConfig(
            stages=stages,

            confirmation_trials=confirmation_trials,

            # Fresh seeds relative to our previous experiments.
            base_seed=1_000_000,

            objective=SearchObjective.CASH_EV,

            allow_approximations=True,

            bootstrap=BootstrapConfig(
                resamples=2000,
                seed=2026
            )
        ),

        funded_drawdown_cents=100_000,
        execution=execution
    )

    print("OPENQUANT PARAMETER SEARCH")
    print("=" * 72)

    print(f"Candidates: {search.space.size:,}")
    print(f"Objective: {search.config.objective.value}")
    print("Synthetic win probability: 41%")
    print("Reward/risk: 1.52")

    result = search.run(
        on_progress=progress
    )

    if args.save:

        record = archive_optimization(
            name="Synthetic account policy search",

            search=search,

            result=result,

            base_simulator=base,

            factory_description=(
                "scripts.experiment_search.build_factory"
            ),

            tags=("optimization", "synthetic"),

            notes=(
                "Hypothetical market performance. "
                "Not empirical strategy validation."
            )
        )

        path = ExperimentDatabase().save(record)

        print(f"\nExperiment archived: {path}")

    for stage in result.stages:

        print_stage(stage)

    print("\n" + "=" * 72)
    print("INDEPENDENT CONFIRMATION")
    print("=" * 72)

    print(f"Status: {result.status.value}")

    print(f"Total trials: {result.total_trials:,}")

    print(f"Runtime: {result.elapsed_seconds:.3f} s")

    if result.confirmation is None:

        print("No eligible candidate was selected.")
        return

    print("\nSelected configuration:")

    print(result.selected_candidate)

    confirmation = result.confirmation

    interval = confirmation.cash_interval

    print(
        f"\nCash EV: {money(interval.estimate)}"
    )

    print(
        "Bootstrap confidence interval: "
        f"[{money(interval.lower)}, "
        f"{money(interval.upper)}]"
    )

    print(
        f"\nConfirmation base seed: "
        f"{confirmation.seed_plan.base_seed}"
    )

    print()

    print(
        format_research_report(
            confirmation.statistics
        )
    )


if __name__ == "__main__":
    main()