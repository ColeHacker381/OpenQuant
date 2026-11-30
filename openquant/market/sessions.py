from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

from .models import normalize_timestamp


NEW_YORK = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class ResearchSession:
    trading_date: date

    start: datetime

    late_window_start: datetime

    end: datetime

    def __post_init__(self):
        if type(self.trading_date) is not date:
            raise TypeError("Invalid trading date")

        for name in (
            "start",
            "late_window_start",
            "end"
        ):
            object.__setattr__(
                self,
                name,
                normalize_timestamp(
                    getattr(self, name)
                )
            )

        if not (
            self.start
            < self.late_window_start
            < self.end
        ):
            raise ValueError("Invalid session boundaries")

        if any(
            timestamp.astimezone(NEW_YORK).date()
            != self.trading_date

            for timestamp in (
                self.start,
                self.late_window_start,
                self.end
            )
        ):
            raise ValueError("Session date mismatch")

    def contains(self, timestamp: datetime) -> bool:
        timestamp = normalize_timestamp(timestamp)

        return self.start <= timestamp < self.end

    def is_late_window(self, timestamp: datetime) -> bool:
        timestamp = normalize_timestamp(timestamp)

        return (
            self.late_window_start
            <= timestamp
            < self.end
        )


@dataclass(frozen=True)
class SessionConfig:
    start: time = time(9, 30)

    late_window_start: time = time(11, 0)

    end: time = time(12, 0)

    def __post_init__(self):
        for value in (
            self.start,
            self.late_window_start,
            self.end
        ):
            if not isinstance(value, time):
                raise TypeError("Invalid session time")

            if value.tzinfo is not None:
                raise ValueError(
                    "Session times must be local wall times"
                )

        if not (
            self.start
            < self.late_window_start
            < self.end
        ):
            raise ValueError("Invalid session configuration")


def build_session(
    trading_date: date,
    config: SessionConfig = SessionConfig()
) -> ResearchSession:

    if type(trading_date) is not date:
        raise TypeError("Expected trading date")

    if trading_date.weekday() >= 5:
        raise ValueError("Weekend session is unsupported")

    def local_to_utc(value: time) -> datetime:
        return datetime.combine(
            trading_date,
            value,
            tzinfo=NEW_YORK
        ).astimezone(timezone.utc)

    return ResearchSession(
        trading_date=trading_date,

        start=local_to_utc(config.start),

        late_window_start=local_to_utc(
            config.late_window_start
        ),

        end=local_to_utc(config.end)
    )