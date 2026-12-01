from dataclasses import dataclass, replace
from datetime import date, datetime

import pandas as pd
import pandas_market_calendars as mcal

from .sessions import build_session
from .models import normalize_timestamp

from .calendar_overrides import (
    EARLY_CLOSE_OVERRIDES,
    SPECIAL_SESSION_OVERRIDES,
    local_time_to_utc
)


@dataclass(frozen=True)
class ExchangeSession:

    trading_date: date

    market_open: datetime
    market_close: datetime

    segments: tuple[
        tuple[datetime, datetime], ...
    ]

    research_start: datetime | None
    research_end: datetime | None

    @property
    def scheduled_seconds(self) -> int:

        return sum(
            int((end - start).total_seconds())
            for start, end in self.segments
        )

    @property
    def research_seconds(self) -> int:

        if self.research_start is None:
            return 0

        return int(
            (
                self.research_end
                - self.research_start
            ).total_seconds()
        )

    def contains(self, timestamp: datetime) -> bool:

        timestamp = normalize_timestamp(timestamp)

        return any(
            start <= timestamp < end
            for start, end in self.segments
        )

    def is_within_dataset(
        self,
        start: datetime,
        end: datetime
    ) -> bool:

        # end is exclusive.
        return (
            start <= self.market_open
            and self.market_close <= end
        )

def apply_calendar_overrides(
    sessions: tuple[ExchangeSession, ...],
    start_date: date,
    end_date: date
) -> tuple[ExchangeSession, ...]:

    by_date = {
        session.trading_date: session
        for session in sessions
    }

    if len(by_date) != len(sessions):
        raise ValueError(
            "Duplicate exchange session dates"
        )

    # Correct existing holiday closing times.
    for trading_date, close_time in (
        EARLY_CLOSE_OVERRIDES.items()
    ):

        if not start_date <= trading_date <= end_date:
            continue

        if trading_date not in by_date:
            raise ValueError(
                f"Expected holiday session missing: "
                f"{trading_date}"
            )

        session = by_date[trading_date]

        corrected_close = local_time_to_utc(
            trading_date,
            close_time
        )

        if session.market_close == corrected_close:
            continue

        difference = (
            corrected_close - session.market_close
        ).total_seconds()

        # Fail explicitly if an unexpected calendar
        # change invalidates our correction assumption.
        if difference != 900:
            raise ValueError(
                f"Unexpected holiday close discrepancy "
                f"on {trading_date}: {difference} seconds"
            )

        segments = list(session.segments)

        final_start, final_end = segments[-1]

        if final_end != session.market_close:
            raise ValueError(
                "Final segment does not match market close"
            )

        segments[-1] = (
            final_start,
            corrected_close
        )

        by_date[trading_date] = replace(
            session,

            market_close=corrected_close,

            segments=tuple(segments)
        )

    # Restore special overnight futures sessions.
    for trading_date, boundaries in (
        SPECIAL_SESSION_OVERRIDES.items()
    ):

        if not start_date <= trading_date <= end_date:
            continue

        market_open, market_close = boundaries

        by_date[trading_date] = ExchangeSession(
            trading_date=trading_date,

            market_open=market_open,

            market_close=market_close,

            segments=(
                (market_open, market_close),
            ),

            research_start=None,

            research_end=None
        )

    return tuple(
        by_date[trading_date]
        for trading_date in sorted(by_date)
    )

def to_datetime(value) -> datetime:

    return pd.Timestamp(value).to_pydatetime()


def subtract_break(
    segments: tuple,
    break_start: datetime,
    break_end: datetime
) -> tuple:

    if break_end <= break_start:
        return segments

    remaining = []

    for start, end in segments:

        if break_end <= start or break_start >= end:

            remaining.append((start, end))
            continue

        if start < break_start:

            remaining.append(
                (start, min(end, break_start))
            )

        if break_end < end:

            remaining.append(
                (max(start, break_end), end)
            )

    return tuple(remaining)


def build_exchange_sessions(
    start_date: date,
    end_date: date
) -> tuple[ExchangeSession, ...]:

    if start_date > end_date:
        raise ValueError("Invalid calendar date range")

    futures_calendar = mcal.get_calendar(
        "CME_Equity"
    )

    cash_calendar = mcal.get_calendar(
        "NYSE"
    )

    futures = futures_calendar.schedule(
        start_date=start_date,
        end_date=end_date,
        tz="UTC",
        interruptions=True
    )

    cash = cash_calendar.schedule(
        start_date=start_date,
        end_date=end_date,
        tz="UTC"
    )

    cash_days = {
        index.date(): row
        for index, row in cash.iterrows()
    }

    sessions = []

    for index, row in futures.iterrows():

        trading_date = index.date()

        market_open = to_datetime(
            row["market_open"]
        )

        market_close = to_datetime(
            row["market_close"]
        )

        if market_close <= market_open:

            raise ValueError(
                f"Invalid exchange session: {trading_date}"
            )

        segments = (
            (market_open, market_close),
        )

        break_pairs = [
            ("break_start", "break_end")
        ]

        for column in row.index:

            if column.startswith("interruption_start_"):

                suffix = column.removeprefix(
                    "interruption_start_"
                )

                break_pairs.append(
                    (
                        column,
                        f"interruption_end_{suffix}"
                    )
                )

        for start_name, end_name in break_pairs:

            start = row.get(start_name)
            end = row.get(end_name)

            if pd.isna(start) and pd.isna(end):
                continue

            if pd.isna(start) or pd.isna(end):

                raise ValueError(
                    "Incomplete exchange interruption"
                )

            segments = subtract_break(
                segments,
                to_datetime(start),
                to_datetime(end)
            )

        if not segments:

            raise ValueError(
                f"No trading segments: {trading_date}"
            )

        research_start = None
        research_end = None

        cash_day = cash_days.get(trading_date)

        if cash_day is not None:

            research = build_session(trading_date)

            cash_open = to_datetime(
                cash_day["market_open"]
            )

            cash_close = to_datetime(
                cash_day["market_close"]
            )

            full_window = any(
                start <= research.start
                and research.end <= end
                for start, end in segments
            )

            if (
                cash_open == research.start
                and cash_close >= research.end
                and full_window
            ):

                research_start = research.start
                research_end = research.end

        sessions.append(
            ExchangeSession(
                trading_date=trading_date,
                market_open=market_open,
                market_close=market_close,
                segments=segments,
                research_start=research_start,
                research_end=research_end
            )
        )

    sessions = apply_calendar_overrides(
        tuple(sessions),
        start_date,
        end_date
    )

    for previous, current in zip(
        sessions,
        sessions[1:]
    ):

        if previous.market_close > current.market_open:

            raise ValueError(
                "Overlapping exchange sessions"
            )

    return tuple(sessions)