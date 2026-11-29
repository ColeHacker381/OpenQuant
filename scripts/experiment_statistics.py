from dataclasses import replace

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from openquant.simulation.money import dollars_to_cents

from openquant.simulation.policies import (
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner,
    summarize_experiment,
    format_research_report
)


TRIALS = 10_000

# Disjoint from the previous 1,000-trial sample.
BASE_SEED = 10_042


def build_configurations(base):

    profit_policy = SessionTradingPolicy(
        profit_target_cents=30_000
    )

    return {
        "CONTROL": base,

        "DAILY PROFIT OBJECTIVES": replace(
            base,

            session_policies=StageSessionPolicies(
                evaluation=profit_policy,
                funded=profit_policy
            )
        )
    }


def main():

    revision = build_revision()

    base = build_simulator(
        revision,
        evaluation_risk=100,
        funded_risk=150
    )

    drawdown_cents = dollars_to_cents(
        revision.firm.ruleset.funded.drawdown.amount
    )

    configurations = build_configurations(base)

    summaries = {}

    for name, simulator in configurations.items():

        runner = MonteCarloRunner(
            simulator=simulator,

            config=MonteCarloConfig(
                trials=TRIALS,

                base_seed=BASE_SEED,

                allow_approximations=True
            )
        )

        experiment = runner.run()

        stats = summarize_experiment(
            experiment,
            funded_drawdown_cents=drawdown_cents
        )

        summaries[name] = stats

        print(
            format_research_report(
                stats,
                title=name
            )
        )

        print(
            f"\nRuntime: "
            f"{experiment.elapsed_seconds:.3f} s"
        )

        print(
            f"Throughput: "
            f"{experiment.throughput:.2f} accounts/s"
        )

        print()

    control = summaries["CONTROL"]

    candidate = summaries["DAILY PROFIT OBJECTIVES"]

    delta = (
        candidate.economics.expected_net_cash_cents
        - control.economics.expected_net_cash_cents
    )

    print("=" * 72)
    print("CONFIRMATION SAMPLE COMPARISON")
    print("=" * 72)

    print(
        "Control EV: "
        f"${control.economics.expected_net_cash_cents / 100:,.2f}"
    )

    print(
        "Daily objectives EV: "
        f"${candidate.economics.expected_net_cash_cents / 100:,.2f}"
    )

    print(
        "Observed EV difference: "
        f"${delta / 100:+,.2f}"
    )


if __name__ == "__main__":
    main()