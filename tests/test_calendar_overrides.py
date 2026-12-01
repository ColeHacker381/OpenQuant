import pytest

from dataclasses import replace

from datetime import (
    date,
    datetime,
    timedelta,
    timezone
)

from openquant.market.calendar_overrides import (
    EARLY_CLOSE_OVERRIDES,
    SPECIAL_SESSION_OVERRIDES,
    local_time_to_utc
)

from openquant.market.exchange_calendar import (
    build_exchange_sessions,
    apply_calendar_overrides
)


# ==================================================
# Holiday close corrections
# ==================================================

@pytest.mark.parametrize(
    "trading_date",
    tuple(EARLY_CLOSE_OVERRIDES)
)
def test_corrected_holiday_close(trading_date):

    sessions = build_exchange_sessions(
        trading_date,
        trading_date
    )

    assert len(sessions) == 1

    session = sessions[0]

    expected = local_time_to_utc(
        trading_date,
        EARLY_CLOSE_OVERRIDES[trading_date]
    )

    assert session.market_close == expected

    assert session.segments[-1][1] == expected


@pytest.mark.parametrize(
    "trading_date,expected_hour",
    [
        (date(2024, 11, 29), 18),
        (date(2024, 12, 24), 18),
        (date(2025, 7, 3), 17),
        (date(2025, 11, 28), 18),
        (date(2025, 12, 24), 18),
        (date(2026, 11, 27), 18)
    ]
)
def test_holiday_close_utc(
    trading_date,
    expected_hour
):

    session = build_exchange_sessions(
        trading_date,
        trading_date
    )[0]

    assert session.market_close.hour == expected_hour

    assert session.market_close.minute == 15


def test_final_holiday_second_included():

    trading_date = date(2024, 11, 29)

    session = build_exchange_sessions(
        trading_date,
        trading_date
    )[0]

    timestamp = datetime(
        2024, 11, 29,
        18, 14, 59,
        tzinfo=timezone.utc
    )

    assert session.contains(timestamp)


def test_holiday_close_exclusive():

    trading_date = date(2024, 11, 29)

    session = build_exchange_sessions(
        trading_date,
        trading_date
    )[0]

    assert not session.contains(
        session.market_close
    )


def test_holiday_research_window_preserved():

    trading_date = date(2025, 7, 3)

    session = build_exchange_sessions(
        trading_date,
        trading_date
    )[0]

    assert session.research_seconds == 9000


# ==================================================
# National Day of Mourning
# ==================================================

def test_mourning_session_exists():

    sessions = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )

    assert len(sessions) == 1


def test_mourning_session_open():

    session = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )[0]

    assert session.market_open == datetime(
        2025, 1, 8,
        23, 0,
        tzinfo=timezone.utc
    )


def test_mourning_session_close():

    session = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )[0]

    assert session.market_close == datetime(
        2025, 1, 9,
        14, 30,
        tzinfo=timezone.utc
    )


def test_mourning_session_duration():

    session = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )[0]

    assert session.scheduled_seconds == 55_800


def test_mourning_no_research_window():

    session = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )[0]

    assert session.research_start is None

    assert session.research_end is None

    assert session.research_seconds == 0


def test_mourning_overnight_candle():

    session = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )[0]

    assert session.contains(
        datetime(
            2025, 1, 8,
            23, 30,
            tzinfo=timezone.utc
        )
    )


def test_mourning_last_second():

    session = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )[0]

    assert session.contains(
        datetime(
            2025, 1, 9,
            14, 29, 59,
            tzinfo=timezone.utc
        )
    )


def test_mourning_cash_open_excluded():

    session = build_exchange_sessions(
        date(2025, 1, 9),
        date(2025, 1, 9)
    )[0]

    assert not session.contains(
        session.market_close
    )


def test_surrounding_sessions():

    sessions = build_exchange_sessions(
        date(2025, 1, 8),
        date(2025, 1, 10)
    )

    assert [
        session.trading_date
        for session in sessions
    ] == [
        date(2025, 1, 8),
        date(2025, 1, 9),
        date(2025, 1, 10)
    ]

    for previous, current in zip(
        sessions,
        sessions[1:]
    ):

        assert (
            previous.market_close
            <= current.market_open
        )


# ==================================================
# Correction behavior
# ==================================================

def test_overrides_are_idempotent():

    start = date(2024, 11, 25)
    end = date(2024, 12, 2)

    sessions = build_exchange_sessions(
        start,
        end
    )

    corrected = apply_calendar_overrides(
        sessions,
        start,
        end
    )

    assert corrected == sessions


def test_unrelated_sessions_unchanged():

    start = date(2025, 1, 13)
    end = date(2025, 1, 17)

    sessions = build_exchange_sessions(
        start,
        end
    )

    assert apply_calendar_overrides(
        sessions,
        start,
        end
    ) == sessions


def test_special_session_restored_from_empty():

    trading_date = date(2025, 1, 9)

    sessions = apply_calendar_overrides(
        (),
        trading_date,
        trading_date
    )

    assert len(sessions) == 1

    assert sessions[0].trading_date == trading_date


def test_missing_holiday_rejected():

    trading_date = date(2024, 11, 29)

    with pytest.raises(
        ValueError,
        match="holiday session missing"
    ):

        apply_calendar_overrides(
            (),
            trading_date,
            trading_date
        )


def test_original_early_close_corrected():

    trading_date = date(2024, 11, 29)

    corrected = build_exchange_sessions(
        trading_date,
        trading_date
    )[0]

    original_close = (
        corrected.market_close
        - timedelta(minutes=15)
    )

    segments = list(corrected.segments)

    segments[-1] = (
        segments[-1][0],
        original_close
    )

    original = replace(
        corrected,

        market_close=original_close,

        segments=tuple(segments)
    )

    result = apply_calendar_overrides(
        (original,),
        trading_date,
        trading_date
    )

    assert result == (corrected,)


def test_unexpected_close_discrepancy_rejected():

    trading_date = date(2024, 11, 29)

    session = build_exchange_sessions(
        trading_date,
        trading_date
    )[0]

    changed = replace(
        session,

        market_close=(
            session.market_close
            - timedelta(hours=1)
        )
    )

    with pytest.raises(
        ValueError,
        match="Unexpected holiday close"
    ):

        apply_calendar_overrides(
            (changed,),
            trading_date,
            trading_date
        )


def test_full_historical_calendar():

    sessions = build_exchange_sessions(
        date(2024, 7, 30),
        date(2026, 11, 30)
    )

    dates = [
        session.trading_date
        for session in sessions
    ]

    assert dates == sorted(set(dates))

    assert date(2025, 1, 9) in dates

    for previous, current in zip(
        sessions,
        sessions[1:]
    ):

        assert (
            previous.market_close
            <= current.market_open
        )