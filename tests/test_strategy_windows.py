import pytest

from dataclasses import replace

from datetime import (
    date,
    datetime,
    time,
    timedelta,
    timezone
)

from types import SimpleNamespace

from openquant.market import (
    OHLCVBar,
    BarInterval,
    SessionWindow
)

from openquant.market.windows import (
    StrategyWindowSpec,
    WindowHistory,
    ASIA,
    LONDON,
    NY_AM,
    NY_PM,
    NY_AM_CONTROL,
    FOUR_WINDOW_SCHEDULE,
    resolve_local_time,
    resolve_schedule,
    window_within_schedule,
    extract_window_history
)

from openquant.strategy import (
    SignalIntent,
    iter_market_snapshots,
    generate_opportunities,
    build_strategy_day
)

from openquant.execution import TradeDirection


UTC = timezone.utc

DATE = date(2025, 1, 7)

START = datetime(
    2025, 1, 7, 14, 30,
    tzinfo=UTC
)

SYMBOL = "NQH5"


# ==================================================
# Helpers
# ==================================================

def bar(
    offset,
    *,
    opening=80_000,
    close=None,
    symbol=SYMBOL,
    interval=BarInterval.SECOND_1
):

    close = opening if close is None else close

    return OHLCVBar(
        timestamp=START + timedelta(seconds=offset),
        symbol=symbol,
        interval=interval,
        open_ticks=opening,
        high_ticks=max(opening, close),
        low_ticks=min(opening, close),
        close_ticks=close,
        volume=10
    )


@pytest.fixture
def window():

    spec = StrategyWindowSpec(
        name="test",
        opening_time=time(9, 30),
        duration_minutes=3
    )

    return spec.resolve(DATE)


@pytest.fixture
def candles():

    return (
        bar(0, opening=80_000),
        bar(59, close=80_020),
        bar(60, opening=80_020),
        bar(119, opening=80_020, close=80_040),
        bar(120, opening=80_040),
        bar(179, opening=80_040, close=80_060)
    )


@pytest.fixture
def history(window, candles):

    return WindowHistory(
        window=window,
        market_symbol=SYMBOL,
        bars=candles
    )


class RecordingStrategy:

    def __init__(self):

        self.snapshots = []
        self.started = []
        self.ended = []

    def on_window_start(self, window):

        self.started.append(window.name)

    def on_bar(self, snapshot):

        self.snapshots.append(snapshot)

        return SignalIntent(
            direction=TradeDirection.LONG,
            stop_distance_ticks=100,
            target_distance_ticks=152
        )

    def on_window_end(self, window):

        self.ended.append(window.name)


# ==================================================
# Window configuration
# ==================================================

def test_ny_am_window():

    window = NY_AM.resolve(DATE)

    assert window.start == START

    assert window.end == (
        START + timedelta(minutes=90)
    )

    assert window.expected_seconds == 5400


def test_original_control_window():

    window = NY_AM_CONTROL.resolve(DATE)

    assert window.start == START

    assert window.end == (
        START + timedelta(minutes=150)
    )

    assert window.expected_seconds == 9000


def test_asia_previous_calendar_evening():

    window = ASIA.resolve(DATE)

    assert window.trading_date == DATE

    assert window.start == datetime(
        2025, 1, 7, 1, 0,
        tzinfo=UTC
    )


def test_london_window():

    assert LONDON.resolve(DATE).start == datetime(
        2025, 1, 7, 8, 0,
        tzinfo=UTC
    )


def test_ny_pm_window():

    assert NY_PM.resolve(DATE).start == datetime(
        2025, 1, 7, 18, 30,
        tzinfo=UTC
    )


def test_four_window_order():

    windows = resolve_schedule(
        DATE,
        FOUR_WINDOW_SCHEDULE
    )

    assert tuple(w.name for w in windows) == (
        "asia",
        "london",
        "ny_am",
        "ny_pm"
    )


def test_schedule_sorted_automatically():

    windows = resolve_schedule(
        DATE,
        tuple(reversed(FOUR_WINDOW_SCHEDULE))
    )

    assert windows[0].name == "asia"

    assert windows[-1].name == "ny_pm"


def test_control_overlap_rejected():

    with pytest.raises(
        ValueError,
        match="Overlapping"
    ):

        resolve_schedule(
            DATE,
            (NY_AM, NY_AM_CONTROL)
        )


def test_duplicate_window_name_rejected():

    with pytest.raises(
        ValueError,
        match="Duplicate"
    ):

        resolve_schedule(
            DATE,
            (
                NY_AM,

                replace(
                    NY_PM,
                    name=NY_AM.name
                )
            )
        )


@pytest.mark.parametrize(
    "duration",
    [0, -1, True, 1.5]
)
def test_invalid_duration(duration):

    with pytest.raises(ValueError):

        replace(
            NY_AM,
            duration_minutes=duration
        )


def test_invalid_opening_alignment():

    with pytest.raises(ValueError):

        replace(
            NY_AM,
            opening_time=time(9, 30, 1)
        )


# ==================================================
# Daylight saving and local time zones
# ==================================================

def test_new_york_summer_open():

    window = NY_AM.resolve(
        date(2025, 7, 7)
    )

    assert window.start.hour == 13

    assert window.start.minute == 30

    assert window.expected_seconds == 5400


def test_london_local_timezone():

    spec = StrategyWindowSpec(
        name="london_local",

        opening_time=time(8, 0),

        timezone_name="Europe/London"
    )

    winter = spec.resolve(
        date(2025, 1, 7)
    )

    summer = spec.resolve(
        date(2025, 7, 7)
    )

    assert winter.start.hour == 8

    assert summer.start.hour == 7


def test_different_dst_transition_dates():

    local_london = StrategyWindowSpec(
        name="london_local",

        opening_time=time(8, 0),

        timezone_name="Europe/London"
    )

    trading_date = date(2025, 3, 19)

    assert LONDON.resolve(
        trading_date
    ).start.hour == 7

    assert local_london.resolve(
        trading_date
    ).start.hour == 8


def test_nonexistent_local_time_rejected():

    with pytest.raises(
        ValueError,
        match="nonexistent"
    ):

        resolve_local_time(
            date(2025, 3, 9),

            time(2, 30),

            "America/New_York"
        )


def test_ambiguous_local_time_rejected():

    with pytest.raises(
        ValueError,
        match="Ambiguous"
    ):

        resolve_local_time(
            date(2025, 11, 2),

            time(1, 30),

            "America/New_York"
        )


# ==================================================
# Exchange schedule containment
# ==================================================

def test_window_inside_schedule(window):

    segments = (
        (
            window.start - timedelta(hours=1),
            window.end + timedelta(hours=1)
        ),
    )

    assert window_within_schedule(
        window,
        segments
    )


def test_exact_schedule_boundaries(window):

    assert window_within_schedule(
        window,

        ((window.start, window.end),)
    )


def test_late_exchange_open(window):

    assert not window_within_schedule(
        window,

        (
            (
                window.start + timedelta(seconds=1),
                window.end
            ),
        )
    )


def test_early_exchange_close(window):

    assert not window_within_schedule(
        window,

        (
            (
                window.start,
                window.end - timedelta(seconds=1)
            ),
        )
    )


def test_scheduled_break_rejected(window):

    segments = (
        (
            window.start,
            window.start + timedelta(minutes=1)
        ),

        (
            window.start + timedelta(minutes=2),
            window.end
        )
    )

    assert not window_within_schedule(
        window,
        segments
    )


def test_adjacent_segments_allowed(window):

    midpoint = window.start + timedelta(minutes=1)

    segments = (
        (window.start, midpoint),
        (midpoint, window.end)
    )

    assert window_within_schedule(
        window,
        segments
    )


# ==================================================
# Historical window extraction
# ==================================================

def test_window_extraction(window, candles):

    history = extract_window_history(
        window,

        SYMBOL,

        (
            bar(-1),
            *candles,
            bar(180)
        )
    )

    assert history.bars == candles


def test_coverage(history):

    assert history.observed_seconds == 6

    assert history.coverage_ratio == pytest.approx(
        6 / 180
    )


def test_volume(history):

    assert history.total_volume == 60


def test_wrong_contract_rejected(window):

    with pytest.raises(
        ValueError,
        match="contract mismatch"
    ):

        WindowHistory(
            window,
            SYMBOL,
            (bar(0, symbol="NQM5"),)
        )


def test_wrong_interval_rejected(window):

    with pytest.raises(
        ValueError,
        match="one-second"
    ):

        WindowHistory(
            window,
            SYMBOL,
            (
                bar(
                    0,
                    interval=BarInterval.MINUTE_1
                ),
            )
        )


def test_duplicate_candles_rejected(window):

    with pytest.raises(
        ValueError,
        match="chronological"
    ):

        WindowHistory(
            window,
            SYMBOL,
            (bar(0), bar(0))
        )


def test_bar_outside_window_rejected(window):

    with pytest.raises(
        ValueError,
        match="outside strategy window"
    ):

        WindowHistory(
            window,
            SYMBOL,
            (bar(180),)
        )


# ==================================================
# Fair price availability
# ==================================================

def test_opening_fair_price_not_immediately_available(
    history
):

    assert history.fair_price_at(START) is None


def test_opening_fair_price_after_first_second(
    history
):

    assert history.fair_price_at(
        START + timedelta(seconds=1)
    ) == 80_000


def test_fair_price_does_not_change(history):

    assert history.fair_price_at(
        history.window.end
    ) == 80_000


def test_missing_open_does_not_use_later_price(
    history
):

    changed = replace(
        history,
        bars=history.bars[1:]
    )

    assert changed.opening_bar is None

    assert changed.fair_price_at(
        changed.window.end
    ) is None


def test_empty_history_has_no_fair_price(window):

    history = WindowHistory(
        window,
        SYMBOL,
        ()
    )

    assert history.coverage_ratio == 0

    assert history.fair_price_at(window.end) is None


# ==================================================
# Causal snapshots
# ==================================================

def test_snapshot_count(history):

    snapshots = tuple(
        iter_market_snapshots(history)
    )

    assert len(snapshots) == 3


def test_first_snapshot_available_at_close(history):

    snapshot = next(
        iter_market_snapshots(history)
    )

    assert snapshot.as_of == (
        START + timedelta(minutes=1)
    )

    assert len(snapshot.completed_bars) == 1

    assert snapshot.latest_bar.close_ticks == 80_020


def test_every_visible_bar_is_completed(history):

    for snapshot in iter_market_snapshots(history):

        assert all(
            bar.end_timestamp <= snapshot.as_of

            for bar in snapshot.completed_bars
        )


def test_history_grows_chronologically(history):

    snapshots = tuple(
        iter_market_snapshots(history)
    )

    assert [
        len(snapshot.completed_bars)

        for snapshot in snapshots

    ] == [1, 2, 3]


def test_displacement_from_fair_price(history):

    snapshots = tuple(
        iter_market_snapshots(history)
    )

    assert snapshots[0].displacement_from_fair_price_ticks == 20

    assert snapshots[-1].displacement_from_fair_price_ticks == 60


def test_future_price_changes_do_not_change_past(
    history
):

    original = tuple(
        iter_market_snapshots(history)
    )

    changed = replace(
        history,

        bars=(
            *history.bars[:2],

            bar(60, opening=85_000),

            bar(119, opening=85_000, close=86_000),

            bar(120, opening=86_000),

            bar(179, opening=86_000, close=87_000)
        )
    )

    modified = tuple(
        iter_market_snapshots(changed)
    )

    assert original[0] == modified[0]

    assert original[1] != modified[1]


def test_truncated_future_does_not_change_past(
    history
):

    original = next(
        iter_market_snapshots(history)
    )

    truncated = replace(
        history,

        bars=history.bars[:2]
    )

    assert original == next(
        iter_market_snapshots(truncated)
    )


def test_missing_minute_not_fabricated(history):

    changed = replace(
        history,

        bars=(
            *history.bars[:2],

            *history.bars[4:]
        )
    )

    snapshots = tuple(
        iter_market_snapshots(changed)
    )

    assert len(snapshots) == 2

    assert snapshots[0].as_of == (
        START + timedelta(minutes=1)
    )

    assert snapshots[1].as_of == (
        START + timedelta(minutes=3)
    )


def test_retrospective_coverage_not_exposed(history):

    snapshot = next(
        iter_market_snapshots(history)
    )

    assert not hasattr(snapshot, "coverage_ratio")

    assert not hasattr(snapshot, "total_volume")

    assert not hasattr(snapshot, "history")


def test_incompatible_interval_rejected(history):

    with pytest.raises(
        ValueError,
        match="does not divide"
    ):

        tuple(
            iter_market_snapshots(
                history,
                BarInterval.MINUTE_5
            )
        )


# ==================================================
# Strategy opportunity generation
# ==================================================

def test_strategy_receives_callbacks(history):

    strategy = RecordingStrategy()

    generate_opportunities(
        history,
        strategy
    )

    assert strategy.started == ["test"]

    assert strategy.ended == ["test"]

    assert len(strategy.snapshots) == 2


def test_signal_submission_matches_availability(
    history
):

    signals = generate_opportunities(
        history,

        RecordingStrategy()
    )

    assert signals[0].submitted_at == (
        START + timedelta(minutes=1)
    )

    assert signals[1].submitted_at == (
        START + timedelta(minutes=2)
    )


def test_no_signal_at_window_deadline(history):

    signals = generate_opportunities(
        history,
        RecordingStrategy()
    )

    assert len(signals) == 2

    assert all(
        signal.submitted_at < history.window.end

        for signal in signals
    )


def test_signal_bracket_preserved(history):

    signal = generate_opportunities(
        history,

        RecordingStrategy()
    )[0]

    assert signal.direction is TradeDirection.LONG

    assert signal.stop_distance_ticks == 100

    assert signal.target_distance_ticks == 152

    assert signal.window == "test"

    assert signal.exit_deadline == history.window.end


def test_empty_window_generates_no_signals(history):

    empty = replace(
        history,
        bars=()
    )

    assert generate_opportunities(
        empty,
        RecordingStrategy()
    ) == ()


def test_invalid_strategy_response(history):

    class InvalidStrategy(RecordingStrategy):

        def on_bar(self, snapshot):

            return "long"

    with pytest.raises(
        TypeError,
        match="SignalIntent"
    ):

        generate_opportunities(
            history,
            InvalidStrategy()
        )


# ==================================================
# Trading-day integration
# ==================================================

def test_build_strategy_day(window, candles):

    session = SimpleNamespace(
        trading_date=DATE,

        symbol=SYMBOL,

        market_open=START,

        market_close=window.end,

        history=lambda *args, **kwargs: (
            SimpleNamespace(bars=candles)
        ),

        window_segments=lambda requested: (
            (START, window.end),
        )
    )

    result = build_strategy_day(
        session,

        (window.spec,),

        RecordingStrategy
    )

    assert result.trading_date == DATE

    assert result.start == START

    assert result.end == window.end

    assert result.candles == candles

    assert len(result.opportunities) == 2


def test_multiple_windows_get_independent_strategies():

    specs = (
        StrategyWindowSpec(
            name="first",

            opening_time=time(9, 30),

            duration_minutes=2
        ),

        StrategyWindowSpec(
            name="second",

            opening_time=time(9, 32),

            duration_minutes=2
        )
    )

    candles = (
        bar(0, opening=80_000),
        bar(59, close=80_020),
        bar(60, opening=80_020),
        bar(119, opening=80_020),
        bar(120, opening=81_000),
        bar(179, opening=81_000),
        bar(180, opening=81_000),
        bar(239, opening=81_000)
    )

    end = START + timedelta(minutes=4)

    session = SimpleNamespace(
        trading_date=DATE,

        symbol=SYMBOL,

        market_open=START,

        market_close=end,

        history=lambda *args, **kwargs: (
            SimpleNamespace(bars=candles)
        ),

        window_segments=lambda requested: (
            (START, end),
        )
    )

    instances = []

    def factory():

        strategy = RecordingStrategy()

        instances.append(strategy)

        return strategy

    result = build_strategy_day(
        session,
        specs,
        factory
    )

    assert len(instances) == 2

    assert len(result.opportunities) == 2

    assert instances[0].snapshots[0].fair_price_ticks == 80_000

    assert instances[1].snapshots[0].fair_price_ticks == 81_000

    assert result.opportunities[0].window == "first"

    assert result.opportunities[1].window == "second"

    assert result.start == START

    assert result.end == end