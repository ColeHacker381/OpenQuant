import json
import os
import sqlite3
import tempfile

from contextlib import closing
from datetime import timezone
from pathlib import Path

from .persistence import (
    canonical_json,
    fingerprint
)


SCHEMA_VERSION = 1


SCHEMA = """
CREATE TABLE manifest (
    payload TEXT NOT NULL,
    fingerprint TEXT NOT NULL
);

CREATE TABLE outcomes (
    trading_date TEXT NOT NULL,
    window TEXT NOT NULL,
    market_symbol TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    policy TEXT NOT NULL,

    regime TEXT NOT NULL,
    setup_kind TEXT NOT NULL,
    direction TEXT NOT NULL,

    displacement_aligned INTEGER NOT NULL,
    structure_aligned INTEGER NOT NULL,

    signal_price_ticks INTEGER NOT NULL,
    fair_price_ticks INTEGER NOT NULL,
    toward_fair_ticks INTEGER NOT NULL,
    seconds_remaining INTEGER NOT NULL,
    signal_body_ticks INTEGER NOT NULL,
    signal_range_ticks INTEGER NOT NULL,

    status TEXT NOT NULL,
    rejection TEXT,

    planned_stop_ticks INTEGER,
    planned_target_ticks INTEGER,
    planned_target_price_ticks INTEGER,
    target_anchor TEXT,

    entry_bar_at TEXT,
    entry_available_at TEXT,
    entry_price_ticks INTEGER,

    actual_stop_price_ticks INTEGER,
    actual_target_price_ticks INTEGER,
    actual_target_distance_ticks INTEGER,

    quantity INTEGER,
    initial_risk_cents INTEGER,

    exit_bar_at TEXT,
    exit_available_at TEXT,
    exit_price_ticks INTEGER,
    exit_reason TEXT,

    gross_pnl_cents INTEGER,
    commission_cents INTEGER,
    net_pnl_cents INTEGER,
    holding_seconds INTEGER,

    mae_ticks INTEGER,
    mfe_ticks INTEGER,

    entry_wait_seconds INTEGER,
    missing_seconds INTEGER,
    observed_bars INTEGER,

    ambiguous INTEGER,
    gap_stop INTEGER,

    PRIMARY KEY (
        trading_date,
        window,
        market_symbol,
        signal_at,
        direction,
        policy
    ),

    CHECK (
        (status = 'closed' AND net_pnl_cents IS NOT NULL)
        OR
        (status != 'closed' AND net_pnl_cents IS NULL)
    ),

    CHECK (
        net_pnl_cents IS NULL
        OR net_pnl_cents = gross_pnl_cents - commission_cents
    )
);
"""


def timestamp(value):

    if value is None:
        return None

    if value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware")

    return value.astimezone(
        timezone.utc
    ).isoformat()

def outcome_row(outcome) -> dict:

    setup = outcome.setup
    planning = outcome.planning
    plan = planning.plan
    replay = outcome.replay
    trade = outcome.trade

    position = (
        None
        if replay is None
        else replay.position
    )

    signal = setup.signal_bar

    rejection = None

    if outcome.status == "plan_rejected":

        rejection = planning.rejection.value

    elif (
        replay is not None
        and replay.entry_rejection is not None
    ):

        rejection = replay.entry_rejection.value

    return {
        "trading_date": setup.trading_date.isoformat(),
        "window": setup.window,
        "market_symbol": setup.market_symbol,
        "signal_at": timestamp(setup.timestamp),
        "policy": outcome.policy.name,

        "regime": setup.regime.value,
        "setup_kind": setup.kind.value,
        "direction": setup.direction.value,

        "displacement_aligned": int(
            setup.displacement_aligned
        ),

        "structure_aligned": int(
            setup.structure_aligned
        ),

        "signal_price_ticks": setup.signal_price_ticks,
        "fair_price_ticks": setup.fair_price_ticks,
        "toward_fair_ticks": setup.toward_fair_ticks,
        "seconds_remaining": setup.seconds_remaining,

        "signal_body_ticks": abs(
            signal.close_ticks - signal.open_ticks
        ),

        "signal_range_ticks": (
            signal.high_ticks - signal.low_ticks
        ),

        "status": outcome.status,
        "rejection": rejection,

        "planned_stop_ticks": (
            None if plan is None
            else plan.stop_distance_ticks
        ),

        "planned_target_ticks": (
            None if plan is None
            else plan.target_distance_ticks
        ),

        "planned_target_price_ticks": (
            None if plan is None
            else plan.target_price_ticks
        ),

        "target_anchor": (
            None if plan is None
            else plan.anchor.value
        ),

        "entry_bar_at": (
            None if position is None
            else timestamp(position.entry.bar_timestamp)
        ),

        "entry_available_at": (
            None if position is None
            else timestamp(position.entry.available_at)
        ),

        "entry_price_ticks": (
            None if position is None
            else position.entry_price_ticks
        ),

        "actual_stop_price_ticks": (
            None if position is None
            else position.stop_price_ticks
        ),

        "actual_target_price_ticks": (
            None if position is None
            else position.target_price_ticks
        ),

        "actual_target_distance_ticks": (
            None if position is None
            else position.target_distance_ticks
        ),

        "quantity": (
            None if position is None
            else position.quantity
        ),

        "initial_risk_cents": (
            None if position is None
            else position.initial_risk_cents
        ),

        "exit_bar_at": (
            None if trade is None
            else timestamp(trade.exit.bar_timestamp)
        ),

        "exit_available_at": (
            None if trade is None
            else timestamp(trade.exit.available_at)
        ),

        "exit_price_ticks": (
            None if trade is None
            else trade.exit.price_ticks
        ),

        "exit_reason": (
            None if trade is None
            else trade.exit_reason.value
        ),

        "gross_pnl_cents": (
            None if trade is None
            else trade.gross_pnl_cents
        ),

        "commission_cents": (
            None if trade is None
            else trade.commission_cents
        ),

        "net_pnl_cents": (
            None if trade is None
            else trade.net_pnl_cents
        ),

        "holding_seconds": (
            None if trade is None
            else trade.elapsed_bar_seconds
        ),

        "mae_ticks": (
            None if position is None
            else replay.maximum_adverse_excursion_ticks
        ),

        "mfe_ticks": (
            None if position is None
            else replay.maximum_favorable_excursion_ticks
        ),

        "entry_wait_seconds": (
            None if replay is None
            else replay.entry_wait_seconds
        ),

        "missing_seconds": (
            None if replay is None
            else replay.missing_seconds_while_open
        ),

        "observed_bars": (
            None if replay is None
            else replay.observed_bars
        ),

        "ambiguous": (
            None if replay is None
            else int(replay.ambiguous)
        ),

        "gap_stop": (
            None if replay is None
            else int(replay.gap_stop)
        )
    }

def write_outcome_archive(
    path,
    outcomes,
    metadata: dict,
    *,
    expected_rows: int | None = None
) -> dict:

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if path.exists():
        raise FileExistsError(path)

    # Build the complete database in a temporary
    # file before publishing it.

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-",
        suffix=".sqlite",
        dir=path.parent
    )

    os.close(fd)

    temporary = Path(temporary_name)

    count = 0

    try:

        with closing(
            sqlite3.connect(temporary)
        ) as connection:

            connection.executescript(SCHEMA)

            with connection:

                statement = None

                for outcome in outcomes:

                    row = outcome_row(outcome)

                    if statement is None:

                        columns = ", ".join(row)

                        placeholders = ", ".join(
                            f":{column}"
                            for column in row
                        )

                        statement = (
                            f"INSERT INTO outcomes ({columns}) "
                            f"VALUES ({placeholders})"
                        )

                    connection.execute(
                        statement,
                        row
                    )

                    count += 1

                if (
                    expected_rows is not None
                    and count != expected_rows
                ):
                    raise ValueError(
                        "Outcome archive row count mismatch"
                    )

                connection.execute("""
                    CREATE INDEX outcomes_analysis
                    ON outcomes(window, regime, policy)
                """)

                connection.execute("""
                    CREATE INDEX outcomes_date
                    ON outcomes(trading_date, policy)
                """)

                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "row_count": count,
                    "configuration": metadata,
                    "configuration_fingerprint": (
                        fingerprint(metadata)
                    )
                }

                connection.execute(
                    """
                    INSERT INTO manifest
                    VALUES (?, ?)
                    """,

                    (
                        canonical_json(payload),
                        fingerprint(payload)
                    )
                )

        # Verify before publishing.

        manifest = verify_outcome_archive(
            temporary
        )

        # Publish without overwriting an existing
        # research archive, even if one was created
        # while this experiment was running.

        os.link(temporary, path)

        return manifest

    finally:

        temporary.unlink(missing_ok=True)


def verify_outcome_archive(path) -> dict:

    path = Path(path).resolve()

    uri = path.as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as connection:

        records = connection.execute(
            "SELECT payload, fingerprint FROM manifest"
        ).fetchall()

        if len(records) != 1:

            raise ValueError(
                "Invalid archive manifest"
            )

        content, expected = records[0]

        payload = json.loads(content)

        if fingerprint(payload) != expected:

            raise ValueError(
                "Manifest fingerprint mismatch"
            )

        if payload["schema_version"] != SCHEMA_VERSION:

            raise ValueError(
                "Unsupported archive schema"
            )

        if fingerprint(
            payload["configuration"]
        ) != payload["configuration_fingerprint"]:

            raise ValueError(
                "Configuration fingerprint mismatch"
            )

        count = connection.execute(
            "SELECT COUNT(*) FROM outcomes"
        ).fetchone()[0]

        if count != payload["row_count"]:

            raise ValueError(
                "Archive row count mismatch"
            )

        integrity = connection.execute(
            "PRAGMA quick_check"
        ).fetchone()[0]

        if integrity != "ok":

            raise ValueError(
                f"SQLite integrity failure: {integrity}"
            )

    return payload

