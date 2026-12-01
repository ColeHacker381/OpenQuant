import matplotlib

matplotlib.use("Agg")

import pytest

from datetime import (
    date,
    datetime,
    timedelta,
    timezone
)
from dataclasses import replace
from types import SimpleNamespace

from matplotlib.figure import Figure

from openquant.market import (
    OHLCVBar,
    BarInterval,
    SessionWindow,
    aggregate_candles
)

from openquant.market.visualization import (
    ExplorerState,
    draw_candles,
    draw_volume,
    find_visible_gaps,
    render_session
)

from scripts.benchmark_market_data import (
    validate_aggregation,
    percentile
)


START = datetime(
    2025, 1, 7, 14, 30,
    tzinfo=timezone.utc
)


# ==================================================
# Fixtures
# ==================================================

def second_bar(offset, **changes):

    fields = {
        "timestamp": START + timedelta(seconds=offset),
        "symbol": "NQH5",
        "interval": BarInterval.SECOND_1,
        "open_ticks": 80_000,
        "high_ticks": 80_008,
        "low_ticks": 79_996,
        "close_ticks": 80_004,
        "volume": 10
    }

    fields.update(changes)

    return OHLCVBar(**fields)


@pytest.fixture
def segments():

    return (
        (
            START,
            START + timedelta(minutes=15)
        ),
    )


@pytest.fixture
def seconds(segments):

    return aggregate_candles(
        (
            second_bar(0),
            second_bar(1),
            second_bar(30),
            second_bar(59),
            second_bar(60)
        ),

        BarInterval.SECOND_1,

        segments=segments
    )


@pytest.fixture
def axes():

    figure = Figure()

    price_ax, volume_ax = figure.subplots(
        2,
        1,
        sharex=True
    )

    return price_ax, volume_ax


@pytest.fixture
def session(seconds, segments):

    def history(
        interval,
        *,
        window=SessionWindow.RESEARCH
    ):

        return aggregate_candles(
            seconds.bars,
            interval,
            segments=segments
        )

    def fair_price_at(as_of):

        if as_of < START + timedelta(seconds=1):
            return None

        return 20_000

    return SimpleNamespace(
        trading_date=date(2025, 1, 7),

        symbol="NQH5",

        rollover=False,

        research_start=START,

        research_end=segments[0][1],

        history=history,

        window_segments=lambda window: segments,

        fair_price_at=fair_price_at
    )


@pytest.fixture
def state():

    return ExplorerState(
        dates=(
            date(2025, 1, 6),
            date(2025, 1, 7),
            date(2025, 1, 8)
        )
    )


# ==================================================
# Navigation
# ==================================================

def test_initial_date(state):

    assert state.trading_date == date(
        2025, 1, 6
    )


def test_next_session(state):

    state.move(1)

    assert state.trading_date == date(
        2025, 1, 7
    )


def test_previous_session(state):

    state.move(1)
    state.move(-1)

    assert state.position == 0


def test_lower_navigation_boundary(state):

    state.move(-100)

    assert state.position == 0


def test_upper_navigation_boundary(state):

    state.move(100)

    assert state.position == 2


def test_default_interval(state):

    assert state.interval is (
        BarInterval.MINUTE_1
    )


def test_default_window(state):

    assert state.window is (
        SessionWindow.RESEARCH
    )


def test_interval_cycle(state):

    state.cycle_interval()

    assert state.interval is (
        BarInterval.MINUTE_5
    )


def test_interval_cycle_wrap(state):

    state.interval = BarInterval.HOUR_1

    state.cycle_interval()

    assert state.interval is (
        BarInterval.SECOND_1
    )


def test_window_cycle(state):

    state.cycle_window()

    assert state.window is (
        SessionWindow.PREMARKET
    )

    state.cycle_window()

    assert state.window is (
        SessionWindow.FULL_SESSION
    )

    state.cycle_window()

    assert state.window is (
        SessionWindow.RESEARCH
    )


def test_empty_dates_rejected():

    with pytest.raises(ValueError):

        ExplorerState(dates=())


def test_duplicate_dates_rejected():

    with pytest.raises(ValueError):

        ExplorerState(
            dates=(date(2025, 1, 6),) * 2
        )


def test_unordered_dates_rejected():

    with pytest.raises(ValueError):

        ExplorerState(
            dates=(
                date(2025, 1, 7),
                date(2025, 1, 6)
            )
        )


def test_invalid_starting_position():

    with pytest.raises(ValueError):

        ExplorerState(
            dates=(date(2025, 1, 6),),
            position=1
        )


# ==================================================
# Gap visualization
# ==================================================

def test_internal_gap_detected(
    seconds,
    segments
):

    gaps = find_visible_gaps(
        seconds,
        segments,
        minimum_seconds=10
    )

    assert (
        START + timedelta(seconds=2),
        START + timedelta(seconds=30)
    ) in gaps


def test_trailing_gap_detected(
    seconds,
    segments
):

    gaps = find_visible_gaps(
        seconds,
        segments
    )

    assert gaps[-1] == (
        START + timedelta(seconds=61),
        segments[-1][1]
    )


def test_leading_gap_detected():

    segments = (
        (
            START,
            START + timedelta(minutes=1)
        ),
    )

    series = aggregate_candles(
        (second_bar(20),),

        BarInterval.SECOND_1,

        segments=segments
    )

    gaps = find_visible_gaps(
        series,
        segments
    )

    assert gaps[0] == (
        START,
        START + timedelta(seconds=20)
    )


def test_gap_threshold(seconds, segments):

    gaps = find_visible_gaps(
        seconds,
        segments,
        minimum_seconds=30
    )

    # Only the trailing gap exceeds the threshold.
    assert len(gaps) == 1


def test_invalid_gap_threshold(
    seconds,
    segments
):

    with pytest.raises(ValueError):

        find_visible_gaps(
            seconds,
            segments,
            minimum_seconds=0
        )


def test_gap_requires_seconds(
    seconds,
    segments
):

    minutes = aggregate_candles(
        seconds.bars,

        BarInterval.MINUTE_1,

        segments=segments
    )

    with pytest.raises(ValueError):

        find_visible_gaps(
            minutes,
            segments
        )


def test_scheduled_break_not_highlighted():

    segments = (
        (
            START,
            START + timedelta(seconds=2)
        ),

        (
            START + timedelta(seconds=60),
            START + timedelta(seconds=62)
        )
    )

    series = aggregate_candles(
        (
            second_bar(0),
            second_bar(1),
            second_bar(60),
            second_bar(61)
        ),

        BarInterval.SECOND_1,

        segments=segments
    )

    assert find_visible_gaps(
        series,
        segments,
        minimum_seconds=1
    ) == ()


# ==================================================
# Headless chart rendering
# ==================================================

def test_draw_candles(axes, seconds):

    price_ax, _ = axes

    draw_candles(price_ax, seconds)

    assert len(price_ax.collections) >= 2


def test_draw_volume(axes, seconds):

    _, volume_ax = axes

    draw_volume(volume_ax, seconds)

    assert len(volume_ax.collections) == 1

    assert volume_ax.get_ylim()[1] >= 10


def test_render_doji(axes, segments):

    price_ax, _ = axes

    series = aggregate_candles(
        (
            second_bar(
                0,
                close_ticks=80_000
            ),
        ),

        BarInterval.SECOND_1,

        segments=segments
    )

    draw_candles(price_ax, series)

    # Wick collection and doji line collection.
    assert len(price_ax.collections) == 2


def test_render_complete_session(
    axes,
    session
):

    price_ax, volume_ax = axes

    coverage = render_session(
        price_ax,
        volume_ax,
        session
    )

    assert coverage.observed_seconds == 5

    assert coverage.expected_seconds == 900

    assert "NQH5" in price_ax.get_title()


def test_fair_price_rendered(
    axes,
    session
):

    price_ax, volume_ax = axes

    render_session(
        price_ax,
        volume_ax,
        session
    )

    _, labels = (
        price_ax.get_legend_handles_labels()
    )

    assert any(
        "Fair price" in label
        for label in labels
    )


def test_fair_price_not_rendered_premarket(
    axes
):

    price_ax, volume_ax = axes

    segments = (
        (
            START - timedelta(minutes=5),
            START
        ),
    )

    def history(interval, *, window):

        return aggregate_candles(
            (second_bar(-60),),

            interval,

            segments=segments
        )

    session = SimpleNamespace(
        trading_date=date(2025, 1, 7),

        symbol="NQH5",

        rollover=False,

        research_start=START,

        window_segments=lambda window: segments,

        history=history,

        fair_price_at=lambda as_of: None
    )

    render_session(
        price_ax,
        volume_ax,
        session,

        window=SessionWindow.PREMARKET
    )

    _, labels = (
        price_ax.get_legend_handles_labels()
    )

    assert not any(
        "Fair price" in label
        for label in labels
    )


def test_rollover_title(
    axes,
    session
):

    price_ax, volume_ax = axes

    session.rollover = True

    render_session(
        price_ax,
        volume_ax,
        session
    )

    assert "ROLLOVER" in price_ax.get_title()


def test_shared_time_axis(
    axes,
    session
):

    price_ax, volume_ax = axes

    render_session(
        price_ax,
        volume_ax,
        session
    )

    assert price_ax.get_xlim() == (
        volume_ax.get_xlim()
    )


# ==================================================
# Benchmark validation
# ==================================================

@pytest.mark.parametrize(
    "interval",
    [
        BarInterval.MINUTE_1,
        BarInterval.MINUTE_5,
        BarInterval.MINUTE_15
    ]
)
def test_aggregate_validation(
    seconds,
    segments,
    interval
):

    aggregate = aggregate_candles(
        seconds.bars,

        interval,

        segments=segments
    )

    validate_aggregation(
        seconds,
        aggregate
    )


def test_volume_corruption_detected(
    seconds,
    segments
):

    aggregate = aggregate_candles(
        seconds.bars,

        BarInterval.MINUTE_1,

        segments=segments
    )

    corrupted = replace(
        aggregate,

        bars=(
            replace(
                aggregate.bars[0],
                volume=999
            ),

            *aggregate.bars[1:]
        )
    )

    with pytest.raises(
        AssertionError,
        match="Volume mismatch"
    ):

        validate_aggregation(
            seconds,
            corrupted
        )


def test_observed_count_corruption_detected(
    seconds,
    segments
):

    aggregate = aggregate_candles(
        seconds.bars,

        BarInterval.MINUTE_1,

        segments=segments
    )

    corrupted = replace(
        aggregate,

        observed_seconds=tuple(
            1
            for _ in aggregate.bars
        )
    )

    with pytest.raises(
        AssertionError,
        match="Observed-second count mismatch"
    ):

        validate_aggregation(
            seconds,
            corrupted
        )


def test_percentile():

    values = list(range(1, 101))

    assert percentile(values, 0.95) == 95


def test_percentile_single_measurement():

    assert percentile([10], 0.95) == 10


def test_percentile_empty():

    with pytest.raises(ValueError):

        percentile([], 0.95)