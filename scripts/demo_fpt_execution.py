import json

from pathlib import Path

from scripts.fpt_parameters import (
    add_stage_risk_arguments,
    build_stage_risk_policies
)

from scripts.fpt_parameters import (
    add_market_arguments,
    apply_market_overrides
)

from openquant.research.persistence import (
    encode_snapshot
)

from openquant.research.account_viability import (
    classify_account_viability
)

from openquant.execution import (
    calculate_contract_risk
)

import argparse
from dataclasses import replace
from statistics import median

from datetime import date

from openquant.strategy.fpt import (
    SetupFilter,
    MarketRegime
)

from openquant.strategy.fpt import (
    build_inspection_records
)

from openquant.strategy.fpt import (
    FPTStrategy,
    FPT_LEGACY,
    FPT_UPDATED,
    BRACKET_FIXED,
    BRACKET_FIXED_RATIO,
    BRACKET_ADAPTIVE
)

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
        "--regime",
        choices=(
            "both",
            "continuation",
            "reversion"
        ),
        default="both"
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=None,

        help="Save machine-readable experiment results"
    )

    parser.add_argument(
        "--min-fair-ticks",
        type=int,
        default=0
    )

    parser.add_argument(
        "--max-fair-ticks",
        type=int,
        default=None
    )

    parser.add_argument(
        "--reversion-stop-ticks",
        type=int,
        default=None
    )

    parser.add_argument(
        "--start-offset",
        type=int,
        default=0,

        help=(
            "Starting date index within the "
            "development partition"
        )
    )

    parser.add_argument(
        "--inspect-date",

        type=date.fromisoformat,

        help="Development trading date to inspect"
    )

    parser.add_argument(
        "--inspect-window",

        choices=(
            "asia",
            "london",
            "ny_am",
            "ny_pm",
            "ny_am_control"
        )
    )

    parser.add_argument(
        "--save-chart",

        help="Optional path for a chart image"
    )

    parser.add_argument(
        "--preset",
        choices=("legacy", "updated"),
        default="updated"
    )

    parser.add_argument(
        "--policy",
        choices=("fixed", "ratio", "adaptive"),
        default="fixed"
    )

    parser.add_argument(
        "--stop-ticks",
        type=int,
        default=100
    )

    parser.add_argument(
        "--capture-bps",
        type=int,
        default=7500
    )

    parser.add_argument(
        "--ratio-bps",
        type=int,
        default=15200
    )

    parser.add_argument(
        "--min-rrr-bps",
        type=int,
        default=0
    )

    parser.add_argument(
        "--min-target-ticks",
        type=int,
        default=1
    )

    parser.add_argument(
        "--days",
        type=int,
        default=10
    )

    parser.add_argument(
        "--schedule",
        choices=(
            "four",
            "control",
            "asia",
            "london",
            "ny_am",
            "ny_pm"
        ),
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

    add_stage_risk_arguments(parser)
    add_market_arguments(parser)
    
    args = parser.parse_args()

    if (
        args.report is not None
        and args.report.exists()
    ):

        parser.error(
            f"Report already exists: {args.report}"
        )

    if args.start_offset < 0:

        parser.error(
            "Start offset cannot be negative"
        )

    if (
        args.reversion_stop_ticks is not None

        and args.reversion_stop_ticks < 1
    ):

        parser.error(
            "Reversion stop must be positive"
        )

    try:

        setup_filter = SetupFilter(
            regime={
                "both": None,

                "continuation": (
                    MarketRegime.CONTINUATION
                ),

                "reversion": (
                    MarketRegime.REVERSION
                )
            }[args.regime],

            minimum_fair_ticks=args.min_fair_ticks,

            maximum_fair_ticks=args.max_fair_ticks
        )

    except (ValueError, TypeError) as exc:

        parser.error(str(exc))

    if (
        args.days < 1

        or args.risk < 1

        or args.trades_per_day < 1

        or args.flatten_lead < 0
    ):

        parser.error("Invalid experiment parameters")

    if (
        (args.inspect_date is None)
        != (args.inspect_window is None)
    ):

        parser.error(
            "Specify both inspection date and window"
        )

    if args.save_chart and args.inspect_date is None:

        parser.error(
            "Chart export requires inspection arguments"
        )

    try:

        fpt_config = replace(
            (
                FPT_UPDATED
                if args.preset == "updated"
                else FPT_LEGACY
            ),

            stop_distance_ticks=args.stop_ticks
        )

        fpt_config = apply_market_overrides(
            fpt_config,
            args
        )

        base_policy = {
            "fixed": BRACKET_FIXED,

            "ratio": BRACKET_FIXED_RATIO,

            "adaptive": BRACKET_ADAPTIVE
        }[args.policy]

        bracket_policy = replace(
            base_policy,

            fair_capture_bps=args.capture_bps,

            reward_risk_bps=args.ratio_bps,

            minimum_reward_risk_bps=args.min_rrr_bps,

            minimum_target_ticks=args.min_target_ticks
        )

    except (TypeError, ValueError) as exc:

        parser.error(str(exc))

    started = perf_counter()

    if args.schedule == "four":

        specs = FOUR_WINDOW_SCHEDULE

    elif args.schedule == "control":

        specs = CONTROL_SCHEDULE

    else:

        specs = tuple(
            spec

            for spec in FOUR_WINDOW_SCHEDULE

            if spec.name == args.schedule
        )

    instances = []

    def strategy_factory():

        strategy = FPTStrategy(
            config=fpt_config,

            bracket_policy=bracket_policy,

            setup_filter=setup_filter,

            reversion_stop_ticks=(
                args.reversion_stop_ticks
            ),

            record_decisions=(
                args.inspect_date is not None
            )
        )

        instances.append(strategy)

        return strategy

    try:

        risk_policies = build_stage_risk_policies(
            default_risk=args.risk,

            evaluation=args.evaluation_risk,

            funded=args.funded_risk,

            live=args.live_risk
        )

    except ValueError as exc:

        parser.error(str(exc))

    session_policy = SessionTradingPolicy(
        maximum_trades=args.trades_per_day
    )

    risk_policy = FixedRiskPolicy(
        args.risk * 100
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

        development = dataset.partitions().development

        dates = development[
            args.start_offset:
            args.start_offset + args.days
        ]

        if not dates:

            parser.error(
                "No development dates selected"
            )

        if len(dates) != args.days:

            parser.error(
                "Requested horizon exceeds "
                "development partition"
            )

        if (
            args.inspect_date is not None

            and args.inspect_date not in dates
        ):

            parser.error(
                "Inspection date must be in the "
                "selected development dates"
            )

        first = dataset.get_session(dates[0])

        lifecycle = AccountLifecycle.purchase(
            account_id="causal_strategy_demo",

            revision=build_revision(),

            timestamp=first.market_open,

            require_verified=False,

            strict=not args.fast
        )

        print("OPENQUANT FPT EXECUTION DEMO")

        print("=" * 80)

        print("Development partition only")

        print("Fictional prop firm rules")

        print(f"Setup filter: {setup_filter}")

        print(
            "Reversion stop override: "
            f"{args.reversion_stop_ticks}"
        )

        print(
            f"Development offset: "
            f"{args.start_offset}"
        )

        print(
            f"Selected dates: {dates[0]} "
            f"through {dates[-1]}"
        )

        print(f"FPT configuration: {fpt_config}")

        print(f"Bracket policy: {bracket_policy}")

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

        returns = [
            event.trade.net_pnl_cents

            for event in completed
        ]

        winners = [
            value for value in returns

            if value > 0
        ]

        losers = [
            value for value in returns

            if value < 0
        ]

        breakeven = (
            len(returns)
            - len(winners)
            - len(losers)
        )

        print("\nEXECUTED TRADE STATISTICS")

        print("=" * 80)

        print(
            f"W/L/BE: "
            f"{len(winners)}/{len(losers)}/{breakeven}"
        )

        if returns:

            win_rate = (
                len(winners) / len(returns)
            )

            expectancy = (
                sum(returns) / len(returns)
            )

            mean_r = sum(
                float(
                    event.trade.net_return_r
                )

                for event in completed

            ) / len(completed)

            print(f"Win rate: {win_rate:.2%}")

            print(
                f"Net expectancy: "
                f"{money(expectancy)}"
            )

            print(f"Mean net R: {mean_r:.4f}")

            if losers:

                profit_factor = (
                    sum(winners)
                    / abs(sum(losers))
                )

                print(
                    f"Profit factor: "
                    f"{profit_factor:.4f}"
                )

            elif winners:

                print("Profit factor: inf")

            else:

                print("Profit factor: N/A")

        else:

            print("Win rate: N/A")
            print("Net expectancy: N/A")
            print("Mean net R: N/A")
            print("Profit factor: N/A")

        losses = sum(
            event.losing
            for event in feedback
        )

        account = lifecycle.account

        print("\nADAPTIVE EXECUTION GEOMETRY")
        print("=" * 80)

        setup_counts = Counter()

        selection_rejections = Counter()

        plan_rejections = Counter()

        entry_rejections = Counter()

        planned_ratios = []

        executed_ratios = []

        absolute_changes = []

        for strategy in instances:

            setup_counts.update(
                strategy.setup_counts
            )

            selection_rejections.update(
                strategy.selection_rejections
            )

            plan_rejections.update(
                strategy.plan_rejections
            )

        for day in result.days:

            for item in day.opportunities:

                if item.entry_rejection is not None:

                    entry_rejections[
                        item.entry_rejection.value
                    ] += 1

                if item.executed_reward_risk is None:

                    continue

                planned = item.planned_reward_risk

                executed = item.executed_reward_risk

                planned_ratios.append(planned)

                executed_ratios.append(executed)

                absolute_changes.append(
                    abs(executed - planned)
                )

                if (
                    item.opportunity.anchored_target
                    is not None
                ):

                    trade = item.execution.settled_trade

                    assert (
                        trade.position.target_price_ticks

                        == item.opportunity
                            .anchored_target.price_ticks
                    )

        selected_count = sum(
            setup_counts.values()
        )

        filtered_count = sum(
            selection_rejections.values()
        )

        print(
            f"Detected setups: "
            f"{selected_count + filtered_count}"
        )

        print(
            f"Selected setups: "
            f"{selected_count}"
        )

        print(
            f"Selection rejections: "
            f"{filtered_count}"
        )

        print("\nSETUP SELECTION REJECTIONS")

        for reason, count in sorted(
            selection_rejections.items()
        ):

            print(f"{reason:<40} {count:>8}")

        print("\nEXECUTION-TIME REJECTIONS")

        for reason, count in sorted(
            entry_rejections.items()
        ):

            print(f"{reason:<35} {count:>8}")

        if planned_ratios:

            print(
                "Median planned RRR: "
                f"{float(median(planned_ratios)):.4f}"
            )

            print(
                "Median executed RRR: "
                f"{float(median(executed_ratios)):.4f}"
            )

            print(
                "Median absolute RRR change: "
                f"{float(median(absolute_changes)):.4f}"
            )

        assert sum(setup_counts.values()) == (
            result.opportunity_count

            + sum(plan_rejections.values())
        )

        assert sum(entry_rejections.values()) == (
            counts["entry_rejected"]
        )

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

            + counts["entry_rejected"]
        )

        assert all(
            event.finished_at >= event.submitted_at

            for event in feedback
        )

        assert not account.terminal_liquidation_pending

        assert account.unrealized_pnl_cents == 0

        # Determine the smallest configured stop
        # available under the selected strategy.

        stops = []

        if args.regime in ("both", "continuation"):

            stops.append(
                fpt_config.stop_distance_ticks
            )

        if args.regime in ("both", "reversion"):

            stops.append(
                args.reversion_stop_ticks
                if args.reversion_stop_ticks is not None
                else fpt_config.stop_distance_ticks
            )

        minimum_stop = min(stops)

        minimum_risk = calculate_contract_risk(
            runner.execution_config,
            minimum_stop
        ).all_in_cents

        viability = classify_account_viability(
            account,
            runner.execution_config,

            minimum_stop_ticks=minimum_stop,

            reserve_cents=runner.reserve_cents
        )

        remaining = account.remaining_drawdown_cents

        traded_days = [
            day.trading_date

            for day in result.days

            if day.executed_count > 0
        ]

        print("\nACCOUNT VIABILITY")

        print("=" * 80)

        print(f"Viability: {viability.value}")

        print(
            "Remaining drawdown: "
            + (
                "N/A"
                if remaining is None
                else money(remaining)
            )
        )

        print(
            "Minimum modeled trade risk: "
            + money(minimum_risk)
        )

        print(
            f"Days with trades: {len(traded_days)}"
        )

        print(
            "Last traded date: "
            f"{traded_days[-1] if traded_days else 'N/A'}"
        )

        if args.report is not None:

            funded = (
                account.stage.value in ("funded", "live")

                or any(
                    day.stage_after in ("funded", "live")

                    for day in result.days
                )
            )

            report = {
                "schema_version": 1,

                "partition": "development",

                "configuration": {
                    "preset": args.preset,

                    "schedule": args.schedule,

                    "regime": args.regime,

                    "policy": args.policy,

                    "risk_cents": args.risk * 100,

                    "trades_per_day": args.trades_per_day,

                    "stop_ticks": args.stop_ticks,

                    "reversion_stop_ticks": (
                        args.reversion_stop_ticks
                    ),

                    "capture_bps": args.capture_bps,

                    "ratio_bps": args.ratio_bps,

                    "min_rrr_bps": args.min_rrr_bps,

                    "min_target_ticks": (
                        args.min_target_ticks
                    ),

                    "min_fair_ticks": args.min_fair_ticks,

                    "max_fair_ticks": args.max_fair_ticks,

                    "flatten_lead": args.flatten_lead,

                    "start_offset": args.start_offset,

                    "days": args.days,

                    "strict": not args.fast,

                    "strategy_config": (
                        encode_snapshot(fpt_config)
                    ),

                    "bracket_config": (
                        encode_snapshot(bracket_policy)
                    ),

                    "execution_config": (
                        encode_snapshot(
                            runner.execution_config
                        )
                    ),

                    "firm_revision": (
                        encode_snapshot(
                            build_revision()
                        )
                    )
                },

                "dataset_fingerprint": (
                    dataset.dataset_fingerprint
                ),

                "index_fingerprint": (
                    dataset.index_fingerprint
                ),

                "first_date": dates[0].isoformat(),

                "last_date": dates[-1].isoformat(),

                "processed_days": len(result.days),

                "traded_days": len(traded_days),

                "last_traded_date": (
                    traded_days[-1].isoformat()

                    if traded_days else None
                ),

                "stage": account.stage.value,

                "status": account.status.value,

                "viability": viability.value,

                "reached_funded": funded,

                "received_payout": (
                    account.lifetime_trader_payouts_cents > 0
                ),

                "balance_cents": account.balance_cents,

                "remaining_drawdown_cents": remaining,

                "minimum_trade_risk_cents": minimum_risk,

                "trade_count": len(returns),

                "wins": len(winners),

                "losses": len(losers),

                "breakeven": breakeven,

                "winning_pnl_cents": sum(winners),

                "losing_pnl_cents": sum(losers),

                "trading_pnl_cents": (
                    account.lifetime_realized_pnl_cents
                ),

                "commission_cents": (
                    account.lifetime_commissions_cents
                ),

                "payout_revenue_cents": (
                    account.lifetime_trader_payouts_cents
                ),

                "net_external_cash_cents": (
                    account.net_cash_flow_cents
                ),

                "opportunity_counts": dict(counts),

                "selection_rejections": dict(
                    selection_rejections
                ),

                "plan_rejections": dict(
                    plan_rejections
                ),

                "runtime_seconds": (
                    perf_counter() - started
                )
            }

            args.report.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with args.report.open("x") as output:

                json.dump(
                    report,
                    output,
                    indent=4,
                    allow_nan=False
                )

            print(
                f"\nExperiment report: {args.report}"
            )

        if args.inspect_date is not None:

            from openquant.strategy.fpt.visualization import (
                FPTInspector
            )

            import matplotlib.pyplot as plt

            day_result = next(
                (
                    day

                    for day in result.days

                    if day.trading_date == args.inspect_date
                ),

                None
            )

            if day_result is None:

                raise RuntimeError(
                    "Account lifecycle did not reach "
                    "the selected date"
                )

            strategy = next(
                (
                    instance

                    for instance in instances

                    if instance.window is not None

                    and instance.window.trading_date
                    == args.inspect_date

                    and instance.window.name
                    == args.inspect_window
                ),

                None
            )

            if strategy is None:

                raise RuntimeError(
                    "Selected window was not processed"
                )

            session = dataset.get_session(
                args.inspect_date
            )

            causal_day = build_causal_day(
                session,
                specs
            )

            history = next(
                history

                for history in causal_day.windows

                if history.window.name
                == args.inspect_window
            )

            opportunities = tuple(
                item

                for item in day_result.opportunities

                if item.opportunity.window
                == args.inspect_window
            )

            records = build_inspection_records(
                strategy.decisions,

                opportunities
            )

            inspector = FPTInspector(
                history,

                records,

                fpt_config,

                flatten_lead_seconds=args.flatten_lead
            )

            if args.save_chart:

                inspector.figure.savefig(
                    args.save_chart,

                    dpi=160,

                    bbox_inches="tight"
                )

            plt.show()

    print(
        f"\nRuntime: "
        f"{perf_counter() - started:.3f}s"
    )

    print("CAUSAL STRATEGY ACCOUNTING: PASSED")


if __name__ == "__main__":

    main()