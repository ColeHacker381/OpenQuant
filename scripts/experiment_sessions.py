from dataclasses import replace

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator,
    summarize
)

from openquant.simulation.policies import (
    SessionTradingPolicy,
    StageSessionPolicies
)

from openquant.research import (
    MonteCarloConfig,
    MonteCarloRunner
)


TRIALS = 1000

BASE_SEED = 42


def build_policy_configurations():

    unrestricted = SessionTradingPolicy()

    one_trade = SessionTradingPolicy(
        maximum_trades=1
    )

    return {

        "Control": StageSessionPolicies(),

        "One trade per day": StageSessionPolicies(
            evaluation=one_trade,

            funded=one_trade
        ),

        "One trade per evaluation": StageSessionPolicies(
            evaluation=one_trade,

            funded=unrestricted
        ),

        "One trade per funded": StageSessionPolicies(
            evaluation=unrestricted,

            funded=one_trade
        ),

        "Daily profit objectives": StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                profit_target_cents=30_000
            ),

            funded=SessionTradingPolicy(
                profit_target_cents=30_000
            )
        ),

        "Daily loss control": StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                loss_limit_cents=20_000
            ),

            funded=SessionTradingPolicy(
                loss_limit_cents=30_000
            )
        ),

        "Combined policy": StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=3,

                profit_target_cents=30_000,

                loss_limit_cents=20_000
            ),

            funded=SessionTradingPolicy(
                maximum_trades=2,

                profit_target_cents=30_000,

                loss_limit_cents=30_000
            )
        )
    }


def run_experiment(
    simulator,
    session_policies
):

    candidate = replace(
        simulator,

        session_policies=session_policies
    )

    runner = MonteCarloRunner(
        simulator=candidate,

        config=MonteCarloConfig(
            trials=TRIALS,

            base_seed=BASE_SEED,

            allow_approximations=True
        )
    )

    experiment = runner.run()

    results = experiment.simulations

    summary = summarize(results)

    summary["runtime"] = (
        experiment.elapsed_seconds
    )

    summary["throughput"] = (
        experiment.throughput
    )

    summary["session_policy_skips"] = sum(
        result.session_policy_skips
        for result in results
    )

    summary["trade_limit_stops"] = sum(
        result.sessions_stopped_by_trade_limit
        for result in results
    )

    summary["profit_target_stops"] = sum(
        result.sessions_stopped_by_profit_target
        for result in results
    )

    summary["loss_limit_stops"] = sum(
        result.sessions_stopped_by_loss_limit
        for result in results
    )

    summary["total_net_cash_cents"] = sum(
        trial.net_cash_cents
        for trial in experiment.trials
    )

    return summary


def print_result(name, summary):

    print("\n" + "-" * 72)

    print(name.upper())

    print(
        "Evaluation pass rate: "
        f"{summary['pass_rate']:.2%}"
    )

    print(
        "Funded activation rate: "
        f"{summary['funded_rate']:.2%}"
    )

    print(
        "Payout probability: "
        f"{summary['payout_rate']:.2%}"
    )

    print(
        "Profit probability: "
        f"{summary['profit_probability']:.2%}"
    )

    print(
        "Expected net cash: "
        f"${summary['expected_net_cash']:,.2f}"
    )

    print(
        "Approximate 95% EV interval: "
        f"${summary['confidence_low']:,.2f} to "
        f"${summary['confidence_high']:,.2f}"
    )

    print(
        "Total net cash: "
        f"${summary['total_net_cash_cents'] / 100:,.2f}"
    )

    print(
        "Mean trades: "
        f"{summary['mean_trades']:.2f}"
    )

    days = summary[
        "median_days_to_first_payout"
    ]

    print(
        "Median days to first payout: "
        + (
            "N/A"
            if days is None
            else f"{days:.2f}"
        )
    )

    print(
        "Unused opportunities: "
        f"{summary['session_policy_skips']:,}"
    )

    print(
        "Sessions stopped by trade limit: "
        f"{summary['trade_limit_stops']:,}"
    )

    print(
        "Sessions stopped by profit target: "
        f"{summary['profit_target_stops']:,}"
    )

    print(
        "Sessions stopped by loss limit: "
        f"{summary['loss_limit_stops']:,}"
    )

    print(
        "Runtime: "
        f"{summary['runtime']:.3f} s"
    )

    print(
        "Throughput: "
        f"{summary['throughput']:.2f} accounts/s"
    )


def main():

    simulator = build_simulator(
        build_revision(),

        evaluation_risk=100,

        funded_risk=150
    )

    configurations = (
        build_policy_configurations()
    )

    summaries = []

    print("OPENQUANT SESSION POLICY EXPERIMENT")

    print("=" * 72)

    print(f"Trials per configuration: {TRIALS:,}")

    print(f"Configurations: {len(configurations)}")

    print(f"Base seed: {BASE_SEED}")

    print("Evaluation risk: $100")

    print("Funded risk: $150")

    print("Synthetic win probability: 41%")

    print("Reward/risk: 1.52")

    for name, policies in configurations.items():

        summary = run_experiment(
            simulator,
            policies
        )

        summaries.append((
            name,
            summary
        ))

        print_result(
            name,
            summary
        )

    control = summaries[0][1]

    ranked = sorted(
        summaries,

        key=lambda item: (
            item[1]["expected_net_cash"]
        ),

        reverse=True
    )

    print("\n" + "=" * 72)

    print("CONFIGURATIONS RANKED BY OBSERVED CASH EV")

    print("-" * 72)

    for name, summary in ranked:

        ev = summary["expected_net_cash"]

        improvement = (
            ev - control["expected_net_cash"]
        )

        print(
            f"{name:<27} "

            f"EV ${ev:>8.2f} "

            f"Delta ${improvement:>+8.2f} "

            f"Payout {summary['payout_rate']:>7.2%}"
        )


if __name__ == "__main__":

    main()