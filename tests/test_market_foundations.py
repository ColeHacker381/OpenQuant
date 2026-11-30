import pytest

from dataclasses import replace
from datetime import (
    date,
    datetime,
    time,
    timedelta,
    timezone
)
from fractions import Fraction
from decimal import Decimal

from openquant.market import (
    FuturesInstrument,
    NQ,
    MNQ,
    get_instrument,
    TradeTick,
    OHLCVBar,
    BarInterval,
    SessionConfig,
    build_session
)


@pytest.fixture
def timestamp():
    return datetime(
        2026, 1, 5, 14, 30,
        tzinfo=timezone.utc
    )


@pytest.fixture
def bar(timestamp):
    return OHLCVBar(
        timestamp=timestamp,
        symbol="NQH6",
        interval=BarInterval.MINUTE_1,
        open_ticks=80_000,
        high_ticks=80_120,
        low_ticks=79_980,
        close_ticks=80_100,
        volume=500
    )


# ==================================================
# Instrument specifications
# ==================================================

def test_nq_specifications():
    assert NQ.tick_size == Fraction(1, 4)
    assert NQ.tick_value_cents == 500
    assert NQ.point_value_cents == 2000


def test_mnq_specifications():
    assert MNQ.tick_size == Fraction(1, 4)
    assert MNQ.tick_value_cents == 50
    assert MNQ.point_value_cents == 200


def test_instrument_lookup():
    assert get_instrument("nq") == NQ
    assert get_instrument(" MNQ ") == MNQ


def test_unknown_instrument():
    with pytest.raises(ValueError):
        get_instrument("UNKNOWN")


@pytest.mark.parametrize(
    "value",
    [
        21500.25,
        "21500.25",
        Decimal("21500.25"),
        Fraction(86001, 4)
    ]
)
def test_price_to_ticks(value):
    assert NQ.price_to_ticks(value) == 86_001


def test_ticks_to_price():
    assert NQ.ticks_to_price(
        86_001
    ) == Fraction(86001, 4)


def test_exact_price_round_trip():
    for ticks in range(80_000, 80_100):
        price = NQ.ticks_to_price(ticks)

        assert NQ.price_to_ticks(price) == ticks


@pytest.mark.parametrize(
    "price",
    [
        21500.10,
        "21500.001",
        True,
        None,
        float("nan"),
        float("inf")
    ]
)
def test_invalid_prices(price):
    with pytest.raises(ValueError):
        NQ.price_to_ticks(price)


def test_nq_point_pnl():
    assert NQ.pnl_cents(4) == 2000


def test_mnq_point_pnl():
    assert MNQ.pnl_cents(4) == 200


def test_reference_stop_loss():
    ticks = MNQ.price_to_ticks(25)

    assert MNQ.pnl_cents(-ticks, 6) == -30_000
    assert MNQ.pnl_cents(-ticks, 8) == -40_000


def test_reference_take_profit():
    ticks = MNQ.price_to_ticks(38)

    assert MNQ.pnl_cents(ticks, 6) == 45_600
    assert MNQ.pnl_cents(ticks, 8) == 60_800


@pytest.mark.parametrize(
    "contracts",
    [0, -1, True, 1.5]
)
def test_invalid_contract_count(contracts):
    with pytest.raises(ValueError):
        MNQ.pnl_cents(100, contracts)


def test_invalid_tick_value():
    with pytest.raises(ValueError):
        replace(NQ, tick_value_cents=0)


def test_invalid_tick_size():
    with pytest.raises(ValueError):
        replace(NQ, tick_size=Fraction(0))


# ==================================================
# Trade ticks
# ==================================================

def test_trade_tick(timestamp):
    tick = TradeTick(
        timestamp=timestamp,
        symbol="NQH6",
        price_ticks=80_001,
        size=5
    )

    assert tick.size == 5
    assert tick.price_ticks == 80_001


def test_trade_timestamp_normalization():
    timestamp = datetime(
        2026, 1, 5, 9, 30,
        tzinfo=timezone(timedelta(hours=-5))
    )

    tick = TradeTick(
        timestamp=timestamp,
        symbol="NQH6",
        price_ticks=80_000,
        size=1
    )

    assert tick.timestamp.hour == 14
    assert tick.timestamp.utcoffset() == timedelta(0)


def test_naive_trade_timestamp():
    with pytest.raises(ValueError):
        TradeTick(
            timestamp=datetime(2026, 1, 5),
            symbol="NQH6",
            price_ticks=80_000,
            size=1
        )


@pytest.mark.parametrize(
    "size",
    [0, -1, True, 1.5]
)
def test_invalid_trade_size(timestamp, size):
    with pytest.raises(ValueError):
        TradeTick(
            timestamp=timestamp,
            symbol="NQH6",
            price_ticks=80_000,
            size=size
        )


def test_trade_sequence(timestamp):
    tick = TradeTick(
        timestamp=timestamp,
        symbol="NQH6",
        price_ticks=80_000,
        size=1,
        sequence=100
    )

    assert tick.sequence == 100


def test_invalid_trade_sequence(timestamp):
    with pytest.raises(ValueError):
        TradeTick(
            timestamp=timestamp,
            symbol="NQH6",
            price_ticks=80_000,
            size=1,
            sequence=-1
        )


# ==================================================
# OHLCV bars
# ==================================================

def test_bar_range(bar):
    assert bar.range_ticks == 140


def test_bar_body(bar):
    assert bar.body_ticks == 100


def test_upper_wick(bar):
    assert bar.upper_wick_ticks == 20


def test_lower_wick(bar):
    assert bar.lower_wick_ticks == 20


def test_bullish_bar(bar):
    assert bar.is_bullish
    assert not bar.is_bearish
    assert not bar.is_doji


def test_bearish_bar(bar):
    changed = replace(
        bar,
        close_ticks=79_990
    )

    assert changed.is_bearish
    assert changed.body_ticks == 10
    assert changed.lower_wick_ticks == 10


def test_doji_bar(bar):
    changed = replace(
        bar,
        close_ticks=bar.open_ticks
    )

    assert changed.is_doji
    assert changed.body_ticks == 0


def test_bar_end_timestamp(bar):
    assert bar.end_timestamp == (
        bar.timestamp + timedelta(minutes=1)
    )


def test_second_interval():
    assert BarInterval.SECOND_1.duration == (
        timedelta(seconds=1)
    )


def test_invalid_high_low(bar):
    with pytest.raises(ValueError):
        replace(
            bar,
            high_ticks=79_000
        )


def test_open_outside_range(bar):
    with pytest.raises(ValueError):
        replace(
            bar,
            open_ticks=81_000
        )


def test_close_outside_range(bar):
    with pytest.raises(ValueError):
        replace(
            bar,
            close_ticks=79_000
        )


def test_negative_volume(bar):
    with pytest.raises(ValueError):
        replace(bar, volume=-1)


def test_zero_volume(bar):
    assert replace(bar, volume=0).volume == 0


def test_invalid_interval(bar):
    with pytest.raises(TypeError):
        replace(bar, interval=60)


def test_noninteger_bar_price(bar):
    with pytest.raises(ValueError):
        replace(bar, open_ticks=80_000.5)


# ==================================================
# Session construction
# ==================================================

def test_winter_session():
    session = build_session(date(2026, 1, 5))

    assert session.start.hour == 14
    assert session.start.minute == 30
    assert session.late_window_start.hour == 16
    assert session.end.hour == 17


def test_summer_session():
    session = build_session(date(2026, 7, 6))

    assert session.start.hour == 13
    assert session.start.minute == 30
    assert session.late_window_start.hour == 15
    assert session.end.hour == 16


def test_dst_transition():
    before = build_session(date(2026, 3, 6))
    after = build_session(date(2026, 3, 9))

    assert before.start.hour == 14
    assert after.start.hour == 13


def test_fall_dst_transition():
    before = build_session(date(2026, 10, 30))
    after = build_session(date(2026, 11, 2))

    assert before.start.hour == 13
    assert after.start.hour == 14


def test_session_start_inclusive():
    session = build_session(date(2026, 1, 5))

    assert session.contains(session.start)


def test_session_end_exclusive():
    session = build_session(date(2026, 1, 5))

    assert not session.contains(session.end)


def test_timestamp_before_session():
    session = build_session(date(2026, 1, 5))

    assert not session.contains(
        session.start - timedelta(seconds=1)
    )


def test_late_window_boundary():
    session = build_session(date(2026, 1, 5))

    assert session.is_late_window(
        session.late_window_start
    )

    assert not session.is_late_window(
        session.late_window_start
        - timedelta(seconds=1)
    )


def test_late_window_end_exclusive():
    session = build_session(date(2026, 1, 5))

    assert not session.is_late_window(
        session.end
    )


def test_weekend_rejected():
    with pytest.raises(ValueError):
        build_session(date(2026, 1, 3))


def test_custom_session_config():
    config = SessionConfig(
        start=time(9, 30),
        late_window_start=time(11, 30),
        end=time(13, 0)
    )

    session = build_session(
        date(2026, 1, 5),
        config
    )

    assert session.late_window_start.hour == 16
    assert session.late_window_start.minute == 30
    assert session.end.hour == 18


def test_invalid_session_order():
    with pytest.raises(ValueError):
        SessionConfig(
            start=time(12, 0),
            late_window_start=time(11, 0)
        )


def test_naive_session_membership_timestamp():
    session = build_session(date(2026, 1, 5))

    with pytest.raises(ValueError):
        session.contains(
            datetime(2026, 1, 5, 9, 30)
        )