from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, replace
from datetime import timedelta
from fractions import Fraction
from statistics import median
from typing import Iterator

from ..execution import (
    ExecutionConfig,
    ReplaySettings,
    ReplayResult,
    TradeRequest,
    FillReason,
    PreparedReplay,
    replay_trade
)

from ..market.windows import WindowHistory

from ..strategy.fpt import (
    FPTConfig,
    FPTSetup,
    MarketRegime,
    BracketConfig,
    PlanResult,
    BRACKET_FIXED,
    iter_setups,
    plan_bracket,
    intent_from_plan
)


@dataclass(frozen=True)
class OutcomePolicy:

    name: str

    brackets: BracketConfig = BRACKET_FIXED

    # None preserves the strategy's existing stop.
    reversion_stop_ticks: int | None = None

    def __post_init__(self):

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Policy requires a name")

        if not isinstance(self.brackets, BracketConfig):
            raise TypeError("Invalid bracket configuration")

        if self.reversion_stop_ticks is not None:

            if (
                type(self.reversion_stop_ticks) is not int
                or self.reversion_stop_ticks < 1
            ):
                raise ValueError("Invalid reversion stop")


@dataclass(frozen=True)
class SetupOutcome:

    policy: OutcomePolicy

    setup: FPTSetup

    planning: PlanResult

    replay: ReplayResult | None = None

    after_cutoff: bool = False

    @property
    def status(self) -> str:

        if self.after_cutoff:
            return "after_cutoff"

        if not self.planning.accepted:
            return "plan_rejected"

        if self.replay is None:
            raise ValueError("Missing replay result")

        return self.replay.status.value

    @property
    def trade(self):

        return (
            None
            if self.replay is None
            else self.replay.trade
        )

    @property
    def net_pnl_cents(self) -> int | None:

        return (
            None
            if self.trade is None
            else self.trade.net_pnl_cents
        )

    @property
    def net_return_r(self) -> Fraction | None:

        if self.trade is None:
            return None

        return Fraction(
            self.trade.net_pnl_cents,
            self.trade.position.initial_risk_cents
        )

def evaluate_setup(
    setup: FPTSetup,
    config: FPTConfig,
    policy: OutcomePolicy,
    history: WindowHistory,
    execution: ExecutionConfig,
    *,
    settings: ReplaySettings = ReplaySettings(),
    flatten_lead_seconds: int = 60,
    prepared: PreparedReplay | None = None
) -> SetupOutcome:

    if (
        setup.window != history.window.name
        or setup.trading_date != history.window.trading_date
        or setup.market_symbol != history.market_symbol
        or setup.window_end != history.window.end
    ):
        raise ValueError("Setup/history mismatch")

    if (
        type(flatten_lead_seconds) is not int
        or not 0 <= flatten_lead_seconds
        < history.window.expected_seconds
    ):
        raise ValueError("Invalid flatten lead")

    effective_config = config

    if (
        setup.regime is MarketRegime.REVERSION
        and policy.reversion_stop_ticks is not None
    ):

        effective_config = replace(
            config,
            stop_distance_ticks=policy.reversion_stop_ticks
        )

    planning = plan_bracket(
        setup,
        effective_config,
        policy.brackets
    )

    cutoff = (
        history.window.end
        - timedelta(seconds=flatten_lead_seconds)
    )

    if setup.timestamp >= cutoff:

        return SetupOutcome(
            policy,
            setup,
            planning,
            after_cutoff=True
        )

    if not planning.accepted:

        return SetupOutcome(
            policy,
            setup,
            planning
        )

    intent = intent_from_plan(planning.plan)

    request = TradeRequest(
        submitted_at=setup.timestamp,
        market_symbol=setup.market_symbol,
        direction=intent.direction,
        quantity=1,
        stop_distance_ticks=intent.stop_distance_ticks,
        target_distance_ticks=intent.target_distance_ticks,
        anchored_target=intent.anchored_target
    )

    # Restrict the replay input to observations
    # at or after the signal. The signal candle
    # itself cannot supply a retrospective fill.

    if prepared is None:

        # Original reference path.

        first = bisect_left(
            history.bars,
            setup.timestamp,
            key=lambda bar: bar.timestamp
        )

        source = history.bars[first:]

    else:

        if (
            prepared.market_symbol != history.market_symbol
            or prepared.bars is not history.bars
        ):
            raise ValueError(
                "Prepared source does not match history"
            )

        source = prepared

    result = replay_trade(
        request,
        execution,
        source,
        exit_deadline=history.window.end,
        settings=settings,
        flatten_at=(
            cutoff if flatten_lead_seconds else None
        )
    )

    return SetupOutcome(
        policy,
        setup,
        planning,
        replay=result
    )


def iter_window_outcomes(
    history: WindowHistory,
    config: FPTConfig,
    policies: tuple[OutcomePolicy, ...],
    execution: ExecutionConfig,
    *,
    settings: ReplaySettings = ReplaySettings(),
    flatten_lead_seconds: int = 60,
    use_prepared: bool = True
) -> Iterator[SetupOutcome]:

    if not policies:
        raise ValueError("No research policies supplied")

    if len({policy.name for policy in policies}) != len(policies):
        raise ValueError("Duplicate research policy names")

    if type(use_prepared) is not bool:
        raise TypeError("use_prepared must be boolean")

    prepared = (
        PreparedReplay(
            history.bars,
            history.market_symbol
        )
        if use_prepared
        else None
    )

    # Detect a setup once, then evaluate every
    # candidate bracket against the same market path.

    for setup in iter_setups(history, config):

        for policy in policies:

            yield evaluate_setup(
                setup,
                config,
                policy,
                history,
                execution,
                settings=settings,
                flatten_lead_seconds=flatten_lead_seconds,
                prepared=prepared
            )

@dataclass(frozen=True)
class OutcomeStatistics:

    attempts: int
    statuses: tuple[tuple[str, int], ...]

    closed: int
    wins: int
    losses: int
    breakeven: int

    net_pnl_cents: int
    commission_cents: int

    winning_pnl_cents: int
    losing_pnl_cents: int

    mean_net_r: Fraction | None
    median_executed_rrr: Fraction | None

    median_holding_seconds: float | None

    mean_mae_ticks: float | None
    mean_mfe_ticks: float | None

    ambiguous_paths: int
    gap_stops: int
    paths_with_missing_seconds: int

    exit_reasons: tuple[tuple[str, int], ...]

    @property
    def win_rate(self):

        return (
            Fraction(self.wins, self.closed)
            if self.closed
            else None
        )

    @property
    def expectancy_cents(self):

        return (
            Fraction(self.net_pnl_cents, self.closed)
            if self.closed
            else None
        )

    @property
    def average_win_cents(self):

        return (
            Fraction(self.winning_pnl_cents, self.wins)
            if self.wins
            else None
        )

    @property
    def average_loss_cents(self):

        return (
            Fraction(self.losing_pnl_cents, self.losses)
            if self.losses
            else None
        )

    @property
    def profit_factor(self):

        if self.losing_pnl_cents == 0:

            return (
                float("inf")
                if self.winning_pnl_cents > 0
                else None
            )

        return Fraction(
            self.winning_pnl_cents,
            abs(self.losing_pnl_cents)
        )

    @property
    def unresolved(self):

        statuses = dict(self.statuses)

        return (
            statuses.get("ambiguous", 0)
            + statuses.get("open_at_deadline", 0)
        )


def summarize_outcomes(
    outcomes
) -> OutcomeStatistics:

    outcomes = tuple(outcomes)

    statuses = Counter(
        outcome.status
        for outcome in outcomes
    )

    closed = tuple(
        outcome
        for outcome in outcomes
        if outcome.trade is not None
    )

    trades = tuple(
        outcome.trade
        for outcome in closed
    )

    pnl = tuple(
        trade.net_pnl_cents
        for trade in trades
    )

    winners = tuple(p for p in pnl if p > 0)
    losers = tuple(p for p in pnl if p < 0)

    count = len(trades)

    replays = tuple(
        outcome.replay
        for outcome in outcomes
        if outcome.replay is not None
    )

    exits = Counter(
        trade.exit_reason.value
        for trade in trades
    )

    if statuses["closed"] != count:
        raise ValueError("Closed outcome accounting mismatch")

    return OutcomeStatistics(
        attempts=len(outcomes),

        statuses=tuple(sorted(statuses.items())),

        closed=count,

        wins=len(winners),

        losses=len(losers),

        breakeven=count - len(winners) - len(losers),

        net_pnl_cents=sum(pnl),

        commission_cents=sum(
            trade.commission_cents
            for trade in trades
        ),

        winning_pnl_cents=sum(winners),

        losing_pnl_cents=sum(losers),

        mean_net_r=(
            sum(
                (outcome.net_return_r for outcome in closed),
                Fraction(0)
            ) / count
            if count else None
        ),

        median_executed_rrr=(
            median(
                trade.position.reward_risk
                for trade in trades
            )
            if count else None
        ),

        median_holding_seconds=(
            median(
                trade.elapsed_bar_seconds
                for trade in trades
            )
            if count else None
        ),

        mean_mae_ticks=(
            sum(
                outcome.replay.maximum_adverse_excursion_ticks
                for outcome in closed
            ) / count
            if count else None
        ),

        mean_mfe_ticks=(
            sum(
                outcome.replay.maximum_favorable_excursion_ticks
                for outcome in closed
            ) / count
            if count else None
        ),

        ambiguous_paths=sum(
            replay.ambiguous
            for replay in replays
        ),

        gap_stops=sum(
            replay.gap_stop
            for replay in replays
        ),

        paths_with_missing_seconds=sum(
            replay.missing_seconds_while_open > 0
            for replay in replays
        ),

        exit_reasons=tuple(sorted(exits.items()))
    )