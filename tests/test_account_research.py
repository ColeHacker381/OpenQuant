import pytest

from types import SimpleNamespace
from dataclasses import replace
from fractions import Fraction

from openquant.research.account_viability import (
    AccountViability,
    classify_account_viability
)

from openquant.research.cohorts import (
    summarize_cohorts
)

from scripts.demo_sizing import build_config


def account(remaining, active=True):

    return SimpleNamespace(
        is_active=active,

        remaining_drawdown_cents=remaining
    )


@pytest.mark.parametrize(
    "remaining,expected",
    (
        (1400, AccountViability.RISK_STRANDED),

        (1800, AccountViability.RISK_STRANDED),

        (4950, AccountViability.RISK_STRANDED),

        (1700, AccountViability.RISK_STRANDED),

        (5200, AccountViability.RISK_STRANDED),

        (5201, AccountViability.TRADABLE),

        (10000, AccountViability.TRADABLE),

        (None, AccountViability.TRADABLE)
    )
)
def test_account_viability(remaining, expected):

    result = classify_account_viability(
        account(remaining),

        build_config(),

        minimum_stop_ticks=100
    )

    assert result is expected


def test_inactive_account():

    result = classify_account_viability(
        account(100000, active=False),

        build_config(),

        minimum_stop_ticks=100
    )

    assert result is AccountViability.INACTIVE


def test_tighter_stop_changes_viability():

    result = classify_account_viability(
        account(4950),

        build_config(),

        minimum_stop_ticks=40
    )

    assert result is AccountViability.TRADABLE


def test_invalid_stop():

    with pytest.raises(ValueError):

        classify_account_viability(
            account(10000),

            build_config(),

            minimum_stop_ticks=0
        )


def test_invalid_reserve():

    with pytest.raises(ValueError):

        classify_account_viability(
            account(10000),

            build_config(),

            minimum_stop_ticks=100,

            reserve_cents=-1
        )


def report(
    offset,
    *,
    cash=-10000,
    funded=False,
    paid=False,
    viability="tradable",
    status="active"
):

    return {
        "configuration": {
            "start_offset": offset,

            "risk_cents": 10400,

            "days": 70
        },

        "partition": "development",

        "dataset_fingerprint": "dataset",

        "index_fingerprint": "index",

        "reached_funded": funded,

        "received_payout": paid,

        "viability": viability,

        "status": status,

        "net_external_cash_cents": cash,

        "trade_count": 10,

        "wins": 4,

        "winning_pnl_cents": 40000,

        "losing_pnl_cents": -30000,

        "trading_pnl_cents": 10000
    }


def test_cohort_statistics():

    reports = (
        report(
            0,
            cash=-10000,
            viability="risk_stranded"
        ),

        report(
            70,
            cash=13530,
            funded=True,
            paid=True
        ),

        report(
            140,
            cash=-15000,
            funded=True
        )
    )

    stats = summarize_cohorts(reports)

    assert stats["accounts"] == 3

    assert stats["funded_count"] == 2

    assert stats["payout_count"] == 1

    assert stats["stranded_count"] == 1

    assert stats["funding_rate"] == Fraction(2, 3)

    assert stats["payout_rate"] == Fraction(1, 3)

    assert stats["payout_given_funded"] == Fraction(1, 2)

    assert stats["positive_cash_rate"] == Fraction(1, 3)

    assert stats["net_cash_cents"] == -11470

    assert stats["expected_cash_cents"] == Fraction(
        -11470, 3
    )

    assert stats["trades"] == 30

    assert stats["win_rate"] == Fraction(2, 5)

    assert stats["profit_factor"] == Fraction(4, 3)


def test_no_funding():

    stats = summarize_cohorts(
        (report(0), report(70))
    )

    assert stats["funding_rate"] == 0

    assert stats["payout_given_funded"] is None


def test_empty_cohorts_rejected():

    with pytest.raises(ValueError):

        summarize_cohorts(())


def test_duplicate_cohorts_rejected():

    with pytest.raises(ValueError):

        summarize_cohorts(
            (report(0), report(0))
        )


def test_mixed_configuration_rejected():

    first = report(0)

    second = report(70)

    second["configuration"]["risk_cents"] = 20000

    with pytest.raises(ValueError):

        summarize_cohorts((first, second))


def test_mixed_dataset_rejected():

    first = report(0)

    second = report(70)

    second["dataset_fingerprint"] = "different"

    with pytest.raises(ValueError):

        summarize_cohorts((first, second))