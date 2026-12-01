import argparse
import random

from collections import Counter
from datetime import date, timedelta
from time import perf_counter

from openquant.market import (
    HistoricalDataset,
    BarInterval,
    NQ
)

from openquant.propfirm.prop_firm import PropFirm

from openquant.propfirm.revision import (
    FirmRevision,
    RevisionMetadata
)

from openquant.propfirm.ruleset import (
    Ruleset,
    EvaluationRules,
    FundedRules,
    DrawdownRules,
    DrawdownType,
    BalanceReference,
    DailyLossRules,
    BreachAction,
    ConsistencyRules,
    TradingRules,
    FeeRules,
    PayoutRules
)

from openquant.simulation.lifecycle import AccountLifecycle

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    SessionTradingPolicy,
    StageSessionPolicies,
    BufferPayoutPolicy
)

from openquant.execution import (
    TradeDirection,
    RiskMode,
    HistoricalOpportunity,
    HistoricalTradingDay,
    HistoricalLifecycleRunner
)

from scripts.demo_sizing import build_config


def build_revision():

    trading = TradingRules(
        max_mini_contracts=2,
        max_micro_contracts=20
    )

    daily_loss = DailyLossRules(
        amount=500,

        action=BreachAction.LOCK_SESSION,

        reference=BalanceReference.EQUITY
    )

    ruleset = Ruleset(
        account_name="Historical Flex 25K",

        account_size=25_000,

        evaluation=EvaluationRules(
            profit_target=1250,

            drawdown=DrawdownRules(
                type=DrawdownType.TRAILING_EOD,
                amount=1000
            ),

            fees=FeeRules(purchase=100),

            minimum_trading_days=3,

            consistency=ConsistencyRules(
                maximum_ratio=0.4
            ),

            daily_loss=daily_loss,

            trading=trading
        ),

        funded=FundedRules(
            drawdown=DrawdownRules(
                type=DrawdownType.TRAILING_EOD,

                amount=1000,

                trailing_stop_balance=25_100
            ),

            fees=FeeRules(activation=50),

            payout=PayoutRules(
                profit_split=0.9,

                minimum_amount=250,

                maximum_amount=1000,

                minimum_profitable_days=3,

                profitable_day_threshold=100,

                minimum_trading_days=5,

                minimum_balance_after_payout=26_000
            ),

            daily_loss=daily_loss,

            trading=trading
        ),

        rules_verified=False
    )

    return FirmRevision(
        firm=PropFirm(
            name="OpenQuant Fictional Trading",
            ruleset=ruleset
        ),

        metadata=RevisionMetadata()
    )

def build_historical_day(
    session,
    generator
):

    series = session.history(
        BarInterval.SECOND_1
    )

    opportunities = []

    for offset in (1, 30, 60):

        direction = generator.choice(
            tuple(TradeDirection)
        )

        opportunities.append(
            HistoricalOpportunity(
                submitted_at=(
                    session.research_start
                    + timedelta(minutes=offset)
                ),

                exit_deadline=session.research_end,

                direction=direction,

                stop_distance_ticks=NQ.price_to_ticks(25),

                target_distance_ticks=NQ.price_to_ticks(38),

                window="ny_am"
            )
        )

    return HistoricalTradingDay(
        trading_date=session.trading_date,

        market_symbol=session.symbol,

        start=session.market_open,

        end=session.market_close,

        candles=series.bars,

        opportunities=tuple(opportunities)
    )


def historical_days(
    dataset,
    dates,
    *,
    seed
):

    generator = random.Random(seed)

    for trading_date in dates:

        session = dataset.get_session(
            trading_date
        )

        yield build_historical_day(
            session,
            generator
        )

def build_runner(
    *,
    risk_mode=RiskMode.GROSS
):

    return HistoricalLifecycleRunner(
        execution_config=build_config(),

        risk_policies=StageRiskPolicies(
            evaluation=FixedRiskPolicy(30_000),

            funded=FixedRiskPolicy(40_000),

            live=FixedRiskPolicy(10_000)
        ),

        session_policies=StageSessionPolicies(
            evaluation=SessionTradingPolicy(
                maximum_trades=1
            ),

            funded=SessionTradingPolicy(),

            live=SessionTradingPolicy()
        ),

        payout_policy=BufferPayoutPolicy(
            reserve_cents=100_000
        ),

        risk_mode=risk_mode
    )

def money(cents):

    return f"${cents / 100:,.2f}"


def main():

    parser = argparse.ArgumentParser(
        description="Historical account lifecycle demonstration"
    )

    parser.add_argument(
        "--days",
        type=int,
        default=60
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--start",
        type=date.fromisoformat
    )

    parser.add_argument(
        "--risk-mode",
        choices=[mode.value for mode in RiskMode],
        default=RiskMode.GROSS.value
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

    if args.days < 1:

        parser.error("Days must be positive")

    started = perf_counter()

    with HistoricalDataset.open(
        threads=args.threads
    ) as dataset:

        available = dataset.partitions().development

        if (
            args.start is not None

            and args.start not in available
        ):

            parser.error(
                "Start date must belong to the "
                "development partition"
            )

        dates = tuple(
            day

            for day in available

            if args.start is None or day >= args.start
        )[:args.days]

        first = dataset.get_session(
            dates[0]
        )

        lifecycle = AccountLifecycle.purchase(
            account_id="historical_lifecycle_demo",

            revision=build_revision(),

            timestamp=first.market_open,

            require_verified=False,

            strict=not args.fast
        )

        runner = build_runner(
            risk_mode=RiskMode(args.risk_mode)
        )

        print("OPENQUANT HISTORICAL LIFECYCLE")
        print("=" * 80)

        print("Fictional prop firm rules")
        print("Seeded random directions — not FPT")
        print(f"Seed: {args.seed}")
        print(f"Risk mode: {args.risk_mode}")
        print(f"Strict mode: {not args.fast}")
        print(f"Maximum supplied sessions: {len(dates)}")
        print(f"Start: {dates[0]}")
        print(f"End: {dates[-1]}")
        print(f"Dataset: {dataset.dataset_fingerprint}")
        print(f"Index: {dataset.index_fingerprint}")

        result = runner.run(
            lifecycle,

            historical_days(
                dataset,
                dates,
                seed=args.seed
            )
        )

        print("\nDAILY ACCOUNT HISTORY")
        print("=" * 100)

        print(
            f"{'Date':<12}"
            f"{'Stage':<13}"
            f"{'Status':<23}"
            f"{'Trades':>7}"
            f"{'Day PnL':>13}"
            f"{'Balance':>14}"
            f"{'Net cash':>14}"
        )

        for day in result.days:

            print(
                f"{str(day.trading_date):<12}"
                f"{day.stage_after:<13}"
                f"{day.status_after:<23}"
                f"{day.executed_count:>7}"
                f"{money(day.trading_pnl_cents):>13}"
                f"{money(day.balance_cents):>14}"
                f"{money(day.net_cash_cents):>14}"
            )

        counters = Counter(
            item.status.value

            for day in result.days

            for item in day.opportunities
        )

        account = lifecycle.account

        print("\nOPPORTUNITY ACCOUNTING")
        print("=" * 80)

        for status, count in sorted(
            counters.items()
        ):

            print(
                f"{status:<30} {count:>8,}"
            )

        print("\nFINAL LIFECYCLE STATE")
        print("=" * 80)

        print(f"Sessions processed: {len(result.days)}")

        print(
            f"Opportunities: "
            f"{result.opportunity_count}"
        )

        print(
            f"Trades executed: "
            f"{result.executed_count}"
        )

        print(f"Final stage: {account.stage.value}")
        print(f"Final status: {account.status.value}")

        print(
            f"Evaluation outcome: "
            f"{account.evaluation_outcome}"
        )

        print(
            f"Lifetime trading PnL: "
            f"{money(account.lifetime_realized_pnl_cents)}"
        )

        print(
            f"Lifetime commissions: "
            f"{money(account.lifetime_commissions_cents)}"
        )

        print(
            f"Payouts: "
            f"{account.lifetime_payout_count}"
        )

        print(
            f"Payout revenue: "
            f"{money(account.lifetime_trader_payouts_cents)}"
        )

        print(
            f"Account expenses: "
            f"{money(account.total_cash_expenses_cents)}"
        )

        print(
            f"Net cash return: "
            f"{money(account.net_cash_flow_cents)}"
        )

        print(
            f"Pending liquidation: "
            f"{account.terminal_liquidation_pending}"
        )

        if account.termination_reason is not None:

            print(
                f"Termination reason: "
                f"{account.termination_reason.value}"
            )

        assert not account.terminal_liquidation_pending

        assert account.unrealized_pnl_cents == 0

        assert (
            result.executed_count
            == account.lifetime_trade_count
        )

        assert (
            result.trading_pnl_cents
            == account.lifetime_realized_pnl_cents
        )

    print(
        f"\nTotal runtime: "
        f"{perf_counter() - started:.3f}s"
    )

    print("HISTORICAL LIFECYCLE ACCOUNTING: PASSED")


if __name__ == "__main__":

    main()

