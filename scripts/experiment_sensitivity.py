import argparse
from openquant.research import ParallelConfig

from openquant.research import (
    ExperimentDatabase,
    archive_sensitivity
)

from dataclasses import replace
from fractions import Fraction

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.simulation.outcomes import (
    BernoulliOutcomeSource
)

from openquant.simulation.policies import (
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.simulation.money import dollars_to_cents

from openquant.research import (
    MarketAssumptions,
    SensitivityScenario,
    SensitivityRunner,
    MonteCarloConfig,
    net_trade_expectancy_cents
)

from openquant.research.reporting import (
    money,
    percentage
)


EVALUATION_RISK_CENTS = 30_000

FUNDED_RISK_CENTS = 40_000

BASE_SEED = 2_000_000


def build_reference_simulator():

    simulator = build_simulator(
        build_revision(),
        evaluation_risk=300,
        funded_risk=400
    )

    return replace(
        simulator,

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=1
            ),

            funded=SessionTradingPolicy(),

            live=simulator.session_policies.live
        )
    )


def build_factory(base):

    def factory(assumptions):

        revision = base.revision

        ruleset = revision.firm.ruleset

        original_fee_cents = dollars_to_cents(
            ruleset.evaluation.fees.purchase
        )

        if (
            assumptions.evaluation_fee_cents
            != original_fee_cents
        ):

            evaluation = replace(
                ruleset.evaluation,

                fees=replace(
                    ruleset.evaluation.fees,

                    purchase=(
                        assumptions.evaluation_fee_cents / 100
                    )
                )
            )

            revision = replace(
                revision,

                firm=replace(
                    revision.firm,

                    ruleset=replace(
                        ruleset,

                        evaluation=evaluation,

                        rules_verified=False
                    )
                )
            )

            # This experiment uses a fictional,
            # unverified research revision only.

        return replace(
            base,

            revision=revision,

            source=BernoulliOutcomeSource(
                win_probability=assumptions.win_probability,

                reward_risk=assumptions.reward_risk,

                trades_per_session=(
                    assumptions.opportunities_per_session
                )
            ),

            config=replace(
                base.config,

                commission_cents=(
                    assumptions.commission_cents
                )
            )
        )

    return factory

def build_scenarios(reference, smoke=False, joint=False):

    scenarios = []

    def add(name, **changes):

        assumptions = replace(
            reference,
            **changes
        )

        if assumptions == reference:
            return

        scenarios.append(
            SensitivityScenario(
                name=name,
                assumptions=assumptions
            )
        )

    win_rates = (
        (0.38, 0.44)
        if smoke
        else (
            0.35, 0.37, 0.39, 0.40, 0.41,
            0.42, 0.43, 0.45, 0.48, 0.50
        )
    )

    for probability in win_rates:

        add(
            f"Win rate {probability:.0%}",
            win_probability=probability
        )

    costs = (
        (1000,)
        if smoke
        else (0, 250, 500, 1000, 1500, 2000)
    )

    for cost in costs:

        add(
            f"Execution cost {money(cost)}",
            commission_cents=cost
        )

    frequencies = (
        (2,)
        if smoke
        else (1, 2, 3, 5, 10, 15, 20)
    )

    for frequency in frequencies:

        add(
            f"Opportunities {frequency}/day",
            opportunities_per_session=frequency
        )

    fees = (
        (15_000,)
        if smoke
        else (
            5000, 7500, 10_000,
            12_500, 15_000, 20_000
        )
    )

    for fee in fees:

        add(
            f"Evaluation fee {money(fee)}",
            evaluation_fee_cents=fee
        )

    ratios = (
        (Fraction(2),)
        if smoke
        else (
            Fraction(1),
            Fraction(5, 4),
            Fraction(38, 25),
            Fraction(7, 4),
            Fraction(2),
            Fraction(5, 2),
            Fraction(3)
        )
    )

    for ratio in ratios:

        add(
            f"Reward/risk {float(ratio):.2f}",
            reward_risk=ratio
        )

    add(
        "Moderately adverse",

        win_probability=0.39,

        commission_cents=1000,

        opportunities_per_session=3,

        evaluation_fee_cents=12_500
    )

    add(
        "Severely adverse",

        win_probability=0.35,

        commission_cents=1500,

        opportunities_per_session=2,

        evaluation_fee_cents=15_000
    )

    if joint:

        for probability in (
            0.25, 0.30, 0.35, 0.40,
            0.41, 0.45, 0.50
        ):

            for ratio in (
                Fraction(1),
                Fraction(38, 25),
                Fraction(2),
                Fraction(3),
                Fraction(5)
            ):

                add(
                    (
                        f"Joint p={probability:.0%} "
                        f"RR={float(ratio):.2f}"
                    ),

                    win_probability=probability,

                    reward_risk=ratio
                )

    # Avoid simulating duplicate assumption sets.

    unique = {}

    for scenario in scenarios:

        unique.setdefault(
            scenario.assumptions,
            scenario
        )

    return tuple(unique.values())

def progress(name, completed, total):

    print(
        f"[{completed:>3}/{total}] {name}",
        flush=True
    )


def print_result(result, reference):

    stats = result.statistics

    interval = result.cash_interval

    assumptions = result.scenario.assumptions

    delta = (
        result.cash_ev_cents
        - reference.cash_ev_cents
    )

    print(
        f"{result.scenario.name:<30} "
        f"{money(result.cash_ev_cents):>11} "
        f"{money(delta):>11} "
        f"{percentage(stats.funding.activation_probability):>9} "
        f"{percentage(stats.payouts.payout_probability):>9} "
        f"{result.classification:>14}"
    )

    print(
        f"  EV interval: "
        f"[{money(interval.lower)}, "
        f"{money(interval.upper)}]"
    )

    print(
        f"  Net trade expectancy: "
        f"eval={money(net_trade_expectancy_cents(assumptions, EVALUATION_RISK_CENTS))}, "
        f"funded={money(net_trade_expectancy_cents(assumptions, FUNDED_RISK_CENTS))}"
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
        "--joint",
        action="store_true"
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=None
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

    trials = (
        args.trials
        if args.trials is not None
        else 100 if args.smoke else 5000
    )

    reference = MarketAssumptions()

    scenarios = build_scenarios(
        reference,
        smoke=args.smoke,
        joint=args.joint
    )

    base = build_reference_simulator()

    drawdown = dollars_to_cents(
        base.revision.firm.ruleset.funded.drawdown.amount
    )

    runner = SensitivityRunner(
        reference=SensitivityScenario(
            "Reference policy",
            reference
        ),

        scenarios=scenarios,

        factory=build_factory(base),

        config=MonteCarloConfig(
            trials=trials,

            base_seed=BASE_SEED,

            allow_approximations=True
        ),

        funded_drawdown_cents=drawdown,
        execution=execution
    )

    print("OPENQUANT ECONOMIC SENSITIVITY")
    print("=" * 90)

    print(f"Trials per scenario: {trials:,}")
    print(f"Scenarios: {len(scenarios) + 1:,}")

    print("Evaluation risk: $300")
    print("Funded risk: $400")
    print("Evaluation trades/session: 1")
    print("Funded trades/session: unrestricted")

    result = runner.run(
        on_progress=progress
    )

    if args.save:

        record = archive_sensitivity(
            name="Reference policy sensitivity",

            runner=runner,

            result=result,

            base_simulator=base,

            factory_description=(
                "scripts.experiment_sensitivity.build_factory"
            ),

            tags=("sensitivity", "synthetic")
        )

        path = ExperimentDatabase().save(record)

        print(f"\nExperiment archived: {path}")

    print("\n" + "=" * 90)

    print(
        f"{'Scenario':<30} "
        f"{'Cash EV':>11} "
        f"{'EV delta':>11} "
        f"{'Funding':>9} "
        f"{'Payout':>9} "
        f"{'Status':>14}"
    )

    print("-" * 90)

    print_result(
        result.reference,
        result.reference
    )

    for scenario in result.scenarios:

        print_result(
            scenario,
            result.reference
        )

    print("\n" + "=" * 90)
    print("ROBUSTNESS SUMMARY")
    print("=" * 90)

    print(
        f"Reference cash EV: "
        f"{money(result.reference.cash_ev_cents)}"
    )

    print(
        f"Positive-EV scenarios: "
        f"{len(result.positive_scenarios)}"
        f"/{len(result.scenarios)}"
    )

    if result.worst_scenario is not None:

        print(
            f"Worst scenario: "
            f"{result.worst_scenario.scenario.name}"
        )

        print(
            f"Worst scenario EV: "
            f"{money(result.worst_scenario.cash_ev_cents)}"
        )

    print(
        f"Total lifecycles: "
        f"{result.total_trials:,}"
    )

    print(
        f"Runtime: "
        f"{result.elapsed_seconds:.3f} s"
    )


if __name__ == "__main__":

    main()