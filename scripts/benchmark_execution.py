import argparse

from collections import Counter
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from statistics import median
from time import perf_counter

from openquant.market import (
    HistoricalDataset,
    BarInterval,
    SessionWindow,
    NQ
)

from openquant.market.windows import (
    FOUR_WINDOW_SCHEDULE,
    CONTROL_SCHEDULE,
    resolve_schedule,
    window_within_schedule,
    extract_window_history
)

from openquant.execution import (
    TradeRequest,
    TradeDirection,
    IntrabarPolicy,
    IncrementalExecution,
    IncrementalStatus,
    IncrementalExecutionError,
    ReplaySettings,
    ReplayStatus,
    replay_trade
)

from openquant.propfirm.ruleset import DrawdownType

from scripts.demo_account_replay import build_lifecycle
from scripts.demo_sizing import build_config


@dataclass(frozen=True)
class ExecutionMeasurement:

    status: str

    trade: object

    financial_state: tuple

    observed_bars: int

    equity_marks: int

    missing_seconds: int

    error: str | None = None


@dataclass(frozen=True)
class BenchmarkComparison:

    reference_status: str

    reference_trade: object

    strict: ExecutionMeasurement

    fast: ExecutionMeasurement

    reference_seconds: float

    strict_seconds: float

    fast_seconds: float

    @property
    def reference_matches(self):

        return (
            self.reference_status == self.strict.status

            and self.reference_trade == self.strict.trade
        )

    @property
    def strict_fast_matches(self):

        return self.strict == self.fast

def reference_status(result):

    if result.status is ReplayStatus.CLOSED:

        return "closed"

    if result.status in (
        ReplayStatus.NO_ENTRY,
        ReplayStatus.ENTRY_TIMEOUT
    ):

        return "unfilled"

    if result.status is ReplayStatus.AMBIGUOUS:

        return "ambiguous"

    if result.status is ReplayStatus.OPEN_AT_DEADLINE:

        return "missing_cutoff"

    raise RuntimeError(
        f"Unsupported replay status: {result.status}"
    )


def incremental_status(execution):

    if execution.status is IncrementalStatus.SETTLED:

        return "closed"

    if execution.status is IncrementalStatus.LIQUIDATED:

        return "liquidated"

    if execution.status in (
        IncrementalStatus.NO_ENTRY,
        IncrementalStatus.ENTRY_TIMEOUT
    ):

        return "unfilled"

    if execution.status is IncrementalStatus.CANCELLED:

        return "cancelled"

    if execution.status is IncrementalStatus.UNRESOLVED:

        return (
            "ambiguous"

            if execution.ambiguous

            else "missing_cutoff"
        )

    raise RuntimeError(
        f"Unexpected execution status: {execution.status}"
    )

def financial_state(account):

    return (
        account.stage,
        account.status,
        account.balance_cents,
        account.equity_cents,
        account.unrealized_pnl_cents,
        account.realized_pnl_cents,
        account.commissions_cents,
        account.trade_count,
        account.high_water_mark_cents,
        account.drawdown_floor_cents,
        account.session_realized_pnl_cents,
        account.session_trade_count,
        account.session_locked,
        account.termination_reason,
        account.terminal_liquidation_pending,
        account.last_event_timestamp,
        tuple(account.cash_flows)
    )

def execute_incrementally(
    request,
    config,
    candles,
    deadline,
    settings,
    *,
    strict
):

    lifecycle = build_lifecycle(
        request.submitted_at,

        drawdown_type=DrawdownType.STATIC,

        drawdown_amount=10_000
    )

    lifecycle.engine.strict = strict

    execution = IncrementalExecution(
        lifecycle,

        request,

        config,

        exit_deadline=deadline,

        settings=settings
    )

    error = None

    try:

        for bar in candles:

            if bar.end_timestamp <= request.submitted_at:

                continue

            execution.on_bar(bar)

            if execution.done:

                break

        if not execution.done:

            execution.advance_to(deadline)

    except IncrementalExecutionError as exc:

        if execution.status is not IncrementalStatus.UNRESOLVED:

            raise

        message = str(exc)

        # Only known market-data resolution failures
        # are permitted benchmark outcomes.

        if not (
            "terminal candle" in message

            or "Unresolved intrabar" in message
        ):

            raise

        error = message

    account = lifecycle.account

    trade = execution.trade

    if trade is not None:

        assert account.trade_count == 1

        assert account.unrealized_pnl_cents == 0

        assert not account.terminal_liquidation_pending

        assert (
            account.realized_pnl_cents
            == trade.net_pnl_cents
        )

        assert (
            account.commissions_cents
            == trade.commission_cents
        )

        assert (
            account.balance_cents
            == account.starting_balance_cents
            + trade.net_pnl_cents
        )

    return ExecutionMeasurement(
        status=incremental_status(execution),

        trade=trade,

        financial_state=financial_state(account),

        observed_bars=execution.observed_bars,

        equity_marks=execution.marks_processed,

        missing_seconds=(
            execution.missing_seconds_while_open
        ),

        error=error
    )

def generate_requests(history):

    window = history.window

    for offset in (1, 30, 60):

        submitted_at = (
            window.start
            + timedelta(minutes=offset)
        )

        if submitted_at >= window.end:

            continue

        for direction in TradeDirection:

            for target in (25, 38, 75):

                yield TradeRequest(
                    submitted_at=submitted_at,

                    market_symbol=history.market_symbol,

                    direction=direction,

                    quantity=1,

                    stop_distance_ticks=(
                        NQ.price_to_ticks(25)
                    ),

                    target_distance_ticks=(
                        NQ.price_to_ticks(target)
                    )
                )

def print_performance(name, timings):

    if not timings:

        return

    ordered = sorted(timings)

    index = max(
        0,

        (95 * len(ordered) + 99) // 100 - 1
    )

    total = sum(ordered)

    print(
        f"{name:<20}"
        f"{median(ordered) * 1000:>12.3f}"
        f"{ordered[index] * 1000:>12.3f}"
        f"{total:>12.3f}"
        f"{len(ordered) / total:>12.2f}"
    )

def compare_case(
    request,
    config,
    candles,
    deadline,
    settings=ReplaySettings()
):

    source = tuple(candles)

    started = perf_counter()

    reference = replay_trade(
        request,

        config,

        source,

        exit_deadline=deadline,

        settings=settings
    )

    reference_seconds = (
        perf_counter() - started
    )

    started = perf_counter()

    strict = execute_incrementally(
        request,

        config,

        source,

        deadline,

        settings,

        strict=True
    )

    strict_seconds = (
        perf_counter() - started
    )

    started = perf_counter()

    fast = execute_incrementally(
        request,

        config,

        source,

        deadline,

        settings,

        strict=False
    )

    fast_seconds = (
        perf_counter() - started
    )

    return BenchmarkComparison(
        reference_status=reference_status(reference),

        reference_trade=reference.trade,

        strict=strict,

        fast=fast,

        reference_seconds=reference_seconds,

        strict_seconds=strict_seconds,

        fast_seconds=fast_seconds
    )

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=10
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8
    )

    parser.add_argument(
        "--schedule",
        choices=("four", "control"),
        default="four"
    )

    parser.add_argument(
        "--plot",
        type=Path
    )

    args = parser.parse_args()

    if args.limit < 1 or args.threads < 1:

        parser.error("Invalid benchmark parameters")

    specs = (
        FOUR_WINDOW_SCHEDULE

        if args.schedule == "four"

        else CONTROL_SCHEDULE
    )

    config = replace(
        build_config(),

        intrabar_policy=IntrabarPolicy.STOP_FIRST
    )

    settings = ReplaySettings()

    started = perf_counter()

    counts = Counter()

    window_counts = Counter()

    outcome_counts = Counter()

    timings = {
        "reference": [],
        "strict": [],
        "fast": []
    }

    diagnostics = Counter()

    plotted = False

    print("OPENQUANT EXECUTION BENCHMARK")
    print("=" * 80)

    print("Independent execution scenarios — NOT FPT")
    print("One MNQ contract, NQ price proxy")
    print("25-point SL; 25, 38, 75-point TP")
    print("Strict cutoff; stop-first ambiguity policy")
    print(f"Schedule: {args.schedule}")

    with HistoricalDataset.open(
        threads=args.threads,
        cache_size=4
    ) as dataset:

        dates = (
            dataset.partitions()
            .development[:args.limit]
        )

        print(f"Trading dates: {len(dates)}")

        print(f"Dataset: {dataset.dataset_fingerprint}")

        print(f"Index: {dataset.index_fingerprint}")

        for index, trading_date in enumerate(
            dates,

            start=1
        ):

            session = dataset.get_session(
                trading_date
            )

            full = session.history(
                BarInterval.SECOND_1,

                window=SessionWindow.FULL_SESSION
            )

            segments = session.window_segments(
                SessionWindow.FULL_SESSION
            )

            for window in resolve_schedule(
                trading_date,
                specs
            ):

                if not window_within_schedule(
                    window,
                    segments
                ):

                    counts["ineligible_windows"] += 1

                    continue

                history = extract_window_history(
                    window,

                    session.symbol,

                    full.bars
                )

                counts["eligible_windows"] += 1

                for request in generate_requests(history):

                    comparison = compare_case(
                        request,

                        config,

                        history.bars,

                        window.end,

                        settings
                    )

                    counts["scenarios"] += 1

                    window_counts[window.name] += 1

                    outcome_counts[
                        (
                            window.name,
                            comparison.strict.status
                        )
                    ] += 1

                    timings["reference"].append(
                        comparison.reference_seconds
                    )

                    timings["strict"].append(
                        comparison.strict_seconds
                    )

                    timings["fast"].append(
                        comparison.fast_seconds
                    )

                    diagnostics["observed_bars"] += (
                        comparison.fast.observed_bars
                    )

                    diagnostics["equity_marks"] += (
                        comparison.fast.equity_marks
                    )

                    diagnostics["missing_seconds"] += (
                        comparison.fast.missing_seconds
                    )

                    if not comparison.reference_matches:

                        counts["reference_mismatches"] += 1

                        if counts["reference_mismatches"] <= 10:

                            print(
                                "\nREFERENCE MISMATCH: "
                                f"{trading_date} "
                                f"{window.name} "
                                f"{request}"
                            )

                            print(
                                "Reference:",
                                comparison.reference_status,
                                comparison.reference_trade
                            )

                            print(
                                "Incremental:",
                                comparison.strict
                            )

                    if not comparison.strict_fast_matches:

                        counts["strict_fast_mismatches"] += 1

                        raise RuntimeError(
                            "Strict/fast execution mismatch: "
                            f"{trading_date} | "
                            f"{window.name} | "
                            f"{request}"
                        )

                    if (
                        args.plot is not None

                        and not plotted

                        and comparison.strict.trade is not None
                    ):

                        from scripts.plot_execution import (
                            plot_trade
                        )

                        plot_trade(
                            history,

                            comparison.strict.trade,

                            args.plot
                        )

                        plotted = True

            if index % 5 == 0 or index == len(dates):

                print(
                    f"Processed {index}/{len(dates)} dates"
                    f" | Scenarios: {counts['scenarios']:,}",

                    flush=True
                )

    print("\nEXECUTION OUTCOMES")
    print("=" * 80)

    for spec in specs:

        name = spec.name

        print(
            f"\n{name.upper()} "
            f"({window_counts[name]:,} scenarios)"
        )

        for status in (
            "closed",
            "unfilled",
            "ambiguous",
            "missing_cutoff",
            "liquidated",
            "cancelled"
        ):

            print(
                f"{status:<25}"
                f"{outcome_counts[name, status]:>8,}"
            )

    print("\nREFERENCE VALIDATION")
    print("=" * 80)

    print(
        f"Eligible windows: "
        f"{counts['eligible_windows']:,}"
    )

    print(
        f"Ineligible windows: "
        f"{counts['ineligible_windows']:,}"
    )

    print(
        f"Total scenarios: "
        f"{counts['scenarios']:,}"
    )

    print(
        f"Reference mismatches: "
        f"{counts['reference_mismatches']:,}"
    )

    print(
        f"Strict/fast mismatches: "
        f"{counts['strict_fast_mismatches']:,}"
    )

    print("\nPERFORMANCE")
    print("=" * 80)

    print(
        f"{'Engine':<20}"
        f"{'Median ms':>12}"
        f"{'P95 ms':>12}"
        f"{'Total s':>12}"
        f"{'Cases/s':>12}"
    )

    for name, values in timings.items():

        print_performance(
            name,
            values
        )

    fast_runtime = sum(
        timings["fast"]
    )

    if fast_runtime > 0:

        print(
            "\nStrict/fast speedup: "
            f"{sum(timings['strict']) / fast_runtime:.3f}x"
        )

        print(
            f"Observed bars/s: "
            f"{diagnostics['observed_bars'] / fast_runtime:,.0f}"
        )

        print(
            f"Equity marks/s: "
            f"{diagnostics['equity_marks'] / fast_runtime:,.0f}"
        )

    print(
        f"Missing seconds while positioned "
        f"(across independent scenarios): "
        f"{diagnostics['missing_seconds']:,}"
    )

    if args.plot is not None:

        print(
            f"Trade plot: "
            f"{args.plot if plotted else 'No closed trade'}"
        )

    print(
        f"\nTotal runtime: "
        f"{perf_counter() - started:.3f}s"
    )

    if not counts["scenarios"]:

        raise RuntimeError("No scenarios evaluated")

    if counts["reference_mismatches"]:

        print("EXECUTION BENCHMARK: REVIEW REQUIRED")

        raise SystemExit(1)

    print("EXECUTION REFERENCE AGREEMENT: PASSED")


if __name__ == "__main__":

    main()