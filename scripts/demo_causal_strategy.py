import argparse

from collections import Counter

from time import perf_counter

from openquant.market import HistoricalDataset

from openquant.market.windows import (
    FOUR_WINDOW_SCHEDULE,
    CONTROL_SCHEDULE
)

from openquant.execution import (
    TradeDirection,
    RiskMode,
    OpportunityStatus
)

from openquant.simulation.lifecycle import (
    AccountLifecycle
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    SessionTradingPolicy,
    StageSessionPolicies,
    BufferPayoutPolicy
)

from openquant.strategy import (
    SignalIntent,
    CausalLifecycleRunner,
    build_causal_day
)

from scripts.demo_sizing import build_config

from scripts.demo_historical_lifecycle import (
    build_revision
)


class FeedbackSmokeStrategy:

    def __init__(self):

        self.feedback = []

    def on_window_start(self, window):

        self.direction = TradeDirection.LONG

        self.signals = 0

    def on_bar(self, snapshot, account):

        if snapshot.fair_price_ticks is None:

            return None

        if not account.available:

            return None

        if self.signals >= 3:

            return None

        self.signals += 1

        return SignalIntent(
            direction=self.direction,

            stop_distance_ticks=100,

            target_distance_ticks=152
        )

    def on_execution(self, feedback):

        self.feedback.append(feedback)

        if feedback.losing:

            self.direction = (
                TradeDirection.SHORT

                if self.direction is TradeDirection.LONG

                else TradeDirection.LONG
            )

    def on_window_end(self, window):

        pass


def money(cents):

    return f"${cents / 100:,.2f}"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--days",
        type=int,
        default=10
    )

    parser.add_argument(
        "--schedule",
        choices=("four", "control"),
        default="four"
    )

    parser.add_argument(
        "--risk",
        type=int,
        default=100
    )

    parser.add_argument(
        "--trades-per-day",
        type=int,
        default=3
    )

    parser.add_argument(
        "--flatten-lead",
        type=int,
        default=60
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    parser.add_argument(
        "--fast",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        args.days < 1

        or args.risk < 1

        or args.trades_per_day < 1

        or args.flatten_lead < 0
    ):

        parser.error("Invalid experiment parameters")

    started = perf_counter()

    specs = (
        FOUR_WINDOW_SCHEDULE

        if args.schedule == "four"

        else CONTROL_SCHEDULE
    )

    instances = []

    def strategy_factory():

        strategy = FeedbackSmokeStrategy()

        instances.append(strategy)

        return strategy

    risk_policy = FixedRiskPolicy(
        args.risk * 100
    )

    session_policy = SessionTradingPolicy(
        maximum_trades=args.trades_per_day
    )

    runner = CausalLifecycleRunner(
        execution_config=build_config(),

        risk_policies=StageRiskPolicies(
            evaluation=risk_policy,

            funded=risk_policy,

            live=risk_policy
        ),

        session_policies=StageSessionPolicies(
            evaluation=session_policy,

            funded=session_policy,

            live=session_policy
        ),

        payout_policy=BufferPayoutPolicy(
            reserve_cents=100_000
        ),

        risk_mode=RiskMode.ALL_IN,

        strategy_factory=strategy_factory,

        flatten_lead_seconds=args.flatten_lead
    )

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        dates = (
            dataset.partitions().development[:args.days]
        )

        first = dataset.get_session(dates[0])

        lifecycle = AccountLifecycle.purchase(
            account_id="causal_strategy_demo",

            revision=build_revision(),

            timestamp=first.market_open,

            require_verified=False,

            strict=not args.fast
        )

        print("OPENQUANT CAUSAL STRATEGY DEMO")

        print("=" * 80)

        print("Diagnostic feedback strategy — NOT FPT")

        print("Fictional prop firm rules")

        print(f"Schedule: {args.schedule}")

        print(f"Risk budget: ${args.risk}")

        print(f"Daily trade limit: {args.trades_per_day}")

        print(f"Flatten lead: {args.flatten_lead}s")

        print(f"Strict: {not args.fast}")

        print(f"Maximum days: {len(dates)}")

        print(f"Dataset: {dataset.dataset_fingerprint}")

        print(f"Index: {dataset.index_fingerprint}")

        def trading_days():

            for trading_date in dates:

                session = dataset.get_session(
                    trading_date
                )

                yield build_causal_day(
                    session,
                    specs
                )

        result = runner.run(
            lifecycle,
            trading_days()
        )

        print("\nDAILY HISTORY")

        print("=" * 80)

        counts = Counter()

        window_trades = Counter()

        window_pnl = Counter()

        for day in result.days:

            print(
                f"{day.trading_date} | "
                f"{day.stage_after:<12} | "
                f"{day.status_after:<20} | "
                f"Trades: {day.executed_count} | "
                f"PnL: {money(day.trading_pnl_cents)}"
            )

            for item in day.opportunities:

                counts[item.status.value] += 1

                if item.status is OpportunityStatus.EXECUTED:

                    name = item.opportunity.window

                    window_trades[name] += 1

                    window_pnl[name] += (
                        item.net_pnl_cents
                    )

        print("\nWINDOW RESULTS")

        print("=" * 80)

        for spec in specs:

            name = spec.name

            print(
                f"{name:<18} "
                f"Trades: {window_trades[name]:>4} | "
                f"PnL: {money(window_pnl[name])}"
            )

        print("\nOPPORTUNITY ACCOUNTING")

        print("=" * 80)

        for status, count in sorted(counts.items()):

            print(f"{status:<30} {count:>8}")

        feedback = [
            event

            for strategy in instances

            for event in strategy.feedback
        ]

        completed = [
            event

            for event in feedback

            if event.trade is not None
        ]

        losses = sum(
            event.losing
            for event in feedback
        )

        account = lifecycle.account

        print("\nFINAL ACCOUNT STATE")

        print("=" * 80)

        print(f"Sessions: {len(result.days)}")

        print(f"Strategy instances: {len(instances)}")

        print(f"Execution feedback events: {len(feedback)}")

        print(f"Completed trade feedback: {len(completed)}")

        print(f"Losing trade feedback: {losses}")

        print(f"Total signals: {result.opportunity_count}")

        print(f"Trades: {result.executed_count}")

        print(f"Stage: {account.stage.value}")

        print(f"Status: {account.status.value}")

        print(f"Balance: {money(account.balance_cents)}")

        print(
            "Lifetime trading PnL: "
            + money(account.lifetime_realized_pnl_cents)
        )

        print(
            "Lifetime commissions: "
            + money(account.lifetime_commissions_cents)
        )

        print(
            "Payout revenue: "
            + money(account.lifetime_trader_payouts_cents)
        )

        print(
            "Net external cash: "
            + money(account.net_cash_flow_cents)
        )

        assert result.executed_count == len(completed)

        assert (
            result.executed_count
            == account.lifetime_trade_count
        )

        assert (
            result.trading_pnl_cents
            == account.lifetime_realized_pnl_cents
        )

        assert len(feedback) == (
            counts["executed"]

            + counts["no_entry"]

            + counts["entry_timeout"]

            + counts["cancelled"]
        )

        assert all(
            event.finished_at >= event.submitted_at

            for event in feedback
        )

        assert not account.terminal_liquidation_pending

        assert account.unrealized_pnl_cents == 0

    print(
        f"\nRuntime: "
        f"{perf_counter() - started:.3f}s"
    )

    print("CAUSAL STRATEGY ACCOUNTING: PASSED")


if __name__ == "__main__":

    main()