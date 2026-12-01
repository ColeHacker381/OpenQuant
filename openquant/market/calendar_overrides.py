from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo


CALENDAR_OVERRIDE_VERSION = "nq_calendar_v1"

NEW_YORK = ZoneInfo("America/New_York")


# Product-specific NQ futures closing times.
# All times are expressed in New York local time.
EARLY_CLOSE_OVERRIDES = {
    date(2024, 11, 29): time(13, 15),
    date(2024, 12, 24): time(13, 15),
    date(2025, 7, 3): time(13, 15),
    date(2025, 11, 28): time(13, 15),
    date(2025, 12, 24): time(13, 15),
    date(2026, 11, 27): time(13, 15)
}


# Futures traded overnight, but the US cash market
# remained closed for the National Day of Mourning.
#
# CME announcement: December 30, 2024.
SPECIAL_SESSION_OVERRIDES = {
    date(2025, 1, 9): (
        datetime(
            2025, 1, 8, 18, 0,
            tzinfo=NEW_YORK
        ).astimezone(timezone.utc),

        datetime(
            2025, 1, 9, 9, 30,
            tzinfo=NEW_YORK
        ).astimezone(timezone.utc)
    )
}


CALENDAR_SOURCES = (
    "https://www.cmegroup.com/trading-hours.html",

    "https://investor.cmegroup.com/news-releases/"
    "news-release-details/cme-group-announces-trading-"
    "hours-us-national-day-mourning-honor",

    "https://www.kibot.com/quality/market-holidays.html",

    "https://marketcalendars.com/markets/"
    "cme-globex-equity?year=2025"
)


def local_time_to_utc(
    trading_date: date,
    local_time: time
) -> datetime:

    return datetime.combine(
        trading_date,
        local_time,
        tzinfo=NEW_YORK
    ).astimezone(timezone.utc)