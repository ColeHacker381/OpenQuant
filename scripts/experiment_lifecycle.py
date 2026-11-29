from dataclasses import replace

from datetime import datetime, timezone

from fractions import Fraction

from statistics import mean, median, stdev

from math import sqrt

from time import perf_counter

from openquant.propfirm.prop_firm import PropFirm

from openquant.propfirm.ruleset import (
    Ruleset,
    EvaluationRules,
    FundedRules,
    DrawdownRules,
    DrawdownType,
    DailyLossRules,
    BreachAction,
    ConsistencyRules,
    FeeRules,
    PayoutRules
)

from openquant.propfirm.revision import (
    FirmRevision,
    RevisionMetadata
)

from openquant.simulation.outcomes import (
    BernoulliOutcomeSource
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    BufferPayoutPolicy,
    ResetPolicy
)

from openquant.simulation.simulator import (
    AccountSimulator,
    SimulationConfig
)


TRIALS = 1000

BASE_SEED = 42

EVALUATION_RISKS = [75, 100, 150]

FUNDED_RISKS = [50, 100, 150]


def build_revision():

    daily_loss = DailyLossRules(
        amount=500,

        action=BreachAction.LOCK_SESSION
    )

    firm = PropFirm(
        "OpenQuant Research",

        Ruleset(
            account_name="Synthetic Lifecycle 25K",

            account_size=25_000,

            evaluation=EvaluationRules(
                profit_target=1250,

                drawdown=DrawdownRules(
                    DrawdownType.TRAILING_EOD,
                    1000
                ),

                fees=FeeRules(
                    purchase=100
                ),

                minimum_trading_days=3,

                maximum_trading_days=30,

                consistency=ConsistencyRules(
                    maximum_ratio=0.40
                ),

                daily_loss=daily_loss
            ),

            funded=FundedRules(
                drawdown=DrawdownRules(
                    DrawdownType.TRAILING_EOD,

                    1000,

                    trailing_stop_balance=25_100
                ),

                fees=FeeRules(
                    activation=50
                ),

                daily_loss=daily_loss,

                payout=PayoutRules(
                    profit_split=0.90,

                    minimum_amount=250,

                    maximum_amount=1000,

                    minimum_profitable_days=3,

                    profitable_day_threshold=100,

                    minimum_trading_days=5,

                    minimum_balance_after_payout=26_000
                )
            )
        )
    )

    return FirmRevision(
        firm=firm,

        metadata=RevisionMetadata(
            notes=(
                "Synthetic lifecycle experiment. "
                "Not verified real prop firm rules."
            )
        )
    )


def build_simulator(
    revision,
    evaluation_risk,
    funded_risk
):

    return AccountSimulator(
        revision=revision,

        source=BernoulliOutcomeSource(
            win_probability=0.41,

            reward_risk=Fraction(38, 25),

            trades_per_session=5
        ),

        risk_policies=StageRiskPolicies(
            evaluation=FixedRiskPolicy(
                evaluation_risk * 100
            ),

            funded=FixedRiskPolicy(
                funded_risk * 100
            ),

            live=FixedRiskPolicy(
                funded_risk * 100
            )
        ),

        config=SimulationConfig(
            start=datetime(
                2026, 1, 5, 14, 30,
                tzinfo=timezone.utc
            ),

            maximum_sessions=90,

            commission_cents=500,

            require_verified=False,

            strict=False
        ),

        payout_policy=BufferPayoutPolicy(
            reserve_cents=100_000
        ),

        reset_policy=ResetPolicy(
            maximum_resets=0
        )
    )


def summarize(results):

    lifecycles = [
        result.lifecycle
        for result in results
    ]

    count = len(results)

    net_cash = [
        result.net_cash_cents / 100
        for result in results
    ]

    passed = [
        result

        for result in lifecycles

        if result.evaluation_passed
    ]

    funded = [
        result

        for result in lifecycles

        if result.reached_funded
    ]

    paid = [
        result

        for result in lifecycles

        if result.received_payout
    ]

    profitable = [
        result

        for result in lifecycles

        if result.profitable
    ]

    first_payout_times = [
        result.first_payout_elapsed_days

        for result in results

        if result.first_payout_elapsed_days
        is not None
    ]

    expected_value = mean(net_cash)

    std = (
        stdev(net_cash)
        if count > 1
        else 0.0
    )

    standard_error = std / sqrt(count)

    return {
        "pass_rate": len(passed) / count,

        "funded_rate": len(funded) / count,

        "payout_rate": len(paid) / count,

        "conditional_payout_rate": (
            sum(
                result.received_payout
                for result in funded
            ) / len(funded)

            if funded else 0.0
        ),

        "profit_probability": (
            len(profitable) / count
        ),

        "expected_net_cash": expected_value,

        "standard_error": standard_error,

        "confidence_low": (
            expected_value
            - 1.96 * standard_error
        ),

        "confidence_high": (
            expected_value
            + 1.96 * standard_error
        ),

        "median_net_cash": median(net_cash),

        "minimum_net_cash": min(net_cash),

        "maximum_net_cash": max(net_cash),

        "mean_payout_revenue": mean(
            result.payout_revenue_cents / 100
            for result in lifecycles
        ),

        "mean_expenses": mean(
            result.expenses_cents / 100
            for result in lifecycles
        ),

        "mean_payouts": mean(
            result.payout_count
            for result in lifecycles
        ),

        "mean_revenue_if_funded": (
            mean(
                result.payout_revenue_cents / 100
                for result in funded
            )

            if funded else 0.0
        ),

        "median_days_to_first_payout": (
            median(first_payout_times)

            if first_payout_times

            else None
        ),

        "mean_trades": mean(
            result.total_trades
            for result in lifecycles
        )
    }


def run_experiment(
    revision,
    evaluation_risk,
    funded_risk
):

    simulator = build_simulator(
        revision,

        evaluation_risk,

        funded_risk
    )

    start = perf_counter()

    results = [
        simulator.run(
            seed=BASE_SEED + index,

            account_id=f"trial_{index:06d}"
        )

        for index in range(TRIALS)
    ]

    elapsed = perf_counter() - start

    summary = summarize(results)

    summary["evaluation_risk"] = evaluation_risk

    summary["funded_risk"] = funded_risk

    summary["runtime"] = elapsed

    return summary


def print_result(result):

    print("\n" + "-" * 72)

    print(
        "Evaluation risk: "
        f"${result['evaluation_risk']}"
    )

    print(
        "Funded risk: "
        f"${result['funded_risk']}"
    )

    print(
        "Evaluation pass rate: "
        f"{result['pass_rate']:.2%}"
    )

    print(
        "Funded activation rate: "
        f"{result['funded_rate']:.2%}"
    )

    print(
        "First payout probability: "
        f"{result['payout_rate']:.2%}"
    )

    print(
        "Payout probability given funding: "
        f"{result['conditional_payout_rate']:.2%}"
    )

    print(
        "Probability of positive cash return: "
        f"{result['profit_probability']:.2%}"
    )

    print(
        "Expected net cash: "
        f"${result['expected_net_cash']:,.2f}"
    )

    print(
        "Approximate 95% EV confidence interval: "
        f"${result['confidence_low']:,.2f} to "
        f"${result['confidence_high']:,.2f}"
    )

    print(
        "Median net cash: "
        f"${result['median_net_cash']:,.2f}"
    )

    print(
        "Mean payout revenue: "
        f"${result['mean_payout_revenue']:,.2f}"
    )

    print(
        "Mean account expenses: "
        f"${result['mean_expenses']:,.2f}"
    )

    print(
        "Mean revenue conditional on funding: "
        f"${result['mean_revenue_if_funded']:,.2f}"
    )

    print(
        "Mean lifetime payouts: "
        f"{result['mean_payouts']:.3f}"
    )

    print(
        "Mean trades: "
        f"{result['mean_trades']:.2f}"
    )

    days = result[
        "median_days_to_first_payout"
    ]

    print(
        "Median calendar days to first payout: "
        + (
            "N/A"
            if days is None
            else f"{days:.2f}"
        )
    )

    print(
        "Best observed cash outcome: "
        f"${result['maximum_net_cash']:,.2f}"
    )

    print(
        "Worst observed cash outcome: "
        f"${result['minimum_net_cash']:,.2f}"
    )

    print(
        "Runtime: "
        f"{result['runtime']:.3f} s"
    )


def main():

    revision = build_revision()

    summaries = []

    print("OPENQUANT LIFECYCLE EXPERIMENT")
    print("=" * 72)

    print(f"Trials per configuration: {TRIALS:,}")

    print("Win probability: 41%")

    print("Reward/risk: 1.52")

    print("Lifecycle horizon: 90 sessions")

    print(f"Base seed: {BASE_SEED}")

    for evaluation_risk in EVALUATION_RISKS:

        for funded_risk in FUNDED_RISKS:

            result = run_experiment(
                revision,

                evaluation_risk,

                funded_risk
            )

            summaries.append(result)

            print_result(result)

    ranked = sorted(
        summaries,

        key=lambda result: (
            result["expected_net_cash"]
        ),

        reverse=True
    )

    print("\n" + "=" * 72)

    print("CONFIGURATIONS RANKED BY OBSERVED CASH EV")

    print("-" * 72)

    for result in ranked:

        print(
            f"Eval ${result['evaluation_risk']:<4} "

            f"Funded ${result['funded_risk']:<4} "

            f"EV ${result['expected_net_cash']:>8.2f} "

            f"Payout {result['payout_rate']:>7.2%} "

            f"Profit {result['profit_probability']:>7.2%}"
        )


if __name__ == "__main__":

    main()