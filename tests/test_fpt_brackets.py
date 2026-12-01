import pytest

from dataclasses import replace
from datetime import date, timedelta
from fractions import Fraction

from openquant.market import OHLCVBar, BarInterval
from openquant.market.windows import NY_AM
from openquant.strategy import MarketSnapshot

from openquant.strategy.fpt import (
    FPT_UPDATED,
    FPT_LEGACY,
    TargetMode,
    TargetAnchor,
    BracketConfig,
    BracketRejection,
    BRACKET_FIXED,
    BRACKET_FIXED_RATIO,
    BRACKET_ADAPTIVE,
    detect_setup,
    plan_bracket,
    resolve_bracket,
    generate_adaptive_plans
)


DATE = date(2025, 3, 19)
WINDOW = NY_AM.resolve(DATE)
START = WINDOW.start

SYMBOL = "NQM5"
FAIR = 80_000


# ==================================================
# Helpers
# ==================================================

def bar(minute, opening, close):

    return OHLCVBar(
        timestamp=START + timedelta(minutes=minute),

        symbol=SYMBOL,

        interval=BarInterval.MINUTE_1,

        open_ticks=opening,

        high_ticks=max(opening, close),

        low_ticks=min(opening, close),

        close_ticks=close,

        volume=100
    )


def snapshot(*bars):

    return MarketSnapshot(
        as_of=bars[-1].end_timestamp,

        window=WINDOW,

        market_symbol=SYMBOL,

        fair_price_ticks=FAIR,

        completed_bars=tuple(bars)
    )


def reversion_setup(distance=400, short=False):

    price = FAIR - distance

    bars = (
        bar(20, price - 100, price - 80),

        bar(21, price - 80, price - 60),

        bar(22, price - 60, price)
    )

    if short:

        bars = tuple(
            replace(
                candle,

                open_ticks=2 * FAIR - candle.open_ticks,

                close_ticks=2 * FAIR - candle.close_ticks,

                high_ticks=2 * FAIR - candle.low_ticks,

                low_ticks=2 * FAIR - candle.high_ticks
            )
            for candle in bars
        )

    setup = detect_setup(
        snapshot(*bars),
        FPT_UPDATED
    )

    assert setup is not None

    return setup


def opening_setup(body=80):

    setup = detect_setup(
        snapshot(
            bar(0, FAIR, FAIR + body)
        ),

        FPT_UPDATED
    )

    assert setup is not None

    return setup


@pytest.fixture
def long_setup():

    return reversion_setup()


@pytest.fixture
def short_setup():

    return reversion_setup(short=True)


# ==================================================
# Configuration
# ==================================================

@pytest.mark.parametrize(
    "changes",
    (
        {"fair_capture_bps": 0},

        {"fair_capture_bps": 10_001},

        {"fair_capture_bps": True},

        {"reward_risk_bps": 0},

        {"minimum_target_ticks": 0},

        {"minimum_reward_risk_bps": -1},

        {"scale_opening_bracket": 1},

        {"reversion_target_mode": "fixed_distance"},

        {
            "continuation_target_mode":
                TargetMode.FAIR_VALUE_FRACTION
        }
    )
)
def test_invalid_configuration(changes):

    with pytest.raises((TypeError, ValueError)):
        BracketConfig(**changes)


# ==================================================
# Original fixed bracket baselines
# ==================================================

@pytest.mark.parametrize(
    "config",
    (FPT_LEGACY, FPT_UPDATED)
)
def test_fixed_distance(long_setup, config):

    result = plan_bracket(
        long_setup,
        config,
        BRACKET_FIXED
    )

    assert result.accepted

    plan = result.plan

    assert plan.stop_distance_ticks == 100

    assert plan.target_distance_ticks == 152

    assert plan.reward_risk == Fraction(38, 25)

    assert plan.anchor is TargetAnchor.FILL_RELATIVE


def test_fixed_ratio(long_setup):

    policy = replace(
        BRACKET_FIXED_RATIO,
        reward_risk_bps=20_000
    )

    plan = plan_bracket(
        long_setup,
        FPT_UPDATED,
        policy
    ).plan

    assert plan.target_distance_ticks == 200
    assert plan.reward_risk == 2


def test_fixed_ratio_rounds_down(long_setup):

    config = replace(
        FPT_UPDATED,
        stop_distance_ticks=3
    )

    policy = replace(
        BRACKET_FIXED_RATIO,
        reward_risk_bps=15_000
    )

    plan = plan_bracket(
        long_setup,
        config,
        policy
    ).plan

    # 3 * 1.5 = 4.5 ticks, rounded down.
    assert plan.target_distance_ticks == 4


# ==================================================
# Opening continuation
# ==================================================

@pytest.mark.parametrize(
    "body,expected",
    (
        (80, (100, 152)),

        (100, (100, 152)),

        (101, (200, 304)),

        (160, (200, 304))
    )
)
def test_opening_bracket(body, expected):

    plan = plan_bracket(
        opening_setup(body),
        FPT_UPDATED,
        BRACKET_FIXED
    ).plan

    assert (
        plan.stop_distance_ticks,
        plan.target_distance_ticks
    ) == expected


def test_opening_scaling_can_be_disabled():

    policy = replace(
        BRACKET_FIXED,
        scale_opening_bracket=False
    )

    plan = plan_bracket(
        opening_setup(160),
        FPT_UPDATED,
        policy
    ).plan

    assert plan.stop_distance_ticks == 100
    assert plan.target_distance_ticks == 152


def test_adaptive_uses_fixed_continuation():

    plan = plan_bracket(
        opening_setup(160),
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    assert plan.target_mode is (
        TargetMode.FIXED_DISTANCE
    )

    assert plan.anchor is TargetAnchor.FILL_RELATIVE

    assert plan.stop_distance_ticks == 200
    assert plan.target_distance_ticks == 304


# ==================================================
# Fair-value targets
# ==================================================

@pytest.mark.parametrize(
    "capture,expected",
    (
        (2500, 100),
        (5000, 200),
        (7500, 300),
        (10000, 400)
    )
)
def test_fair_capture_fraction(
    long_setup, capture, expected
):

    policy = replace(
        BRACKET_ADAPTIVE,
        fair_capture_bps=capture
    )

    plan = plan_bracket(
        long_setup,
        FPT_UPDATED,
        policy
    ).plan

    assert plan.anchor is TargetAnchor.SIGNAL_PRICE

    assert plan.target_distance_ticks == expected

    assert plan.reward_risk == Fraction(expected, 100)


def test_long_absolute_target(long_setup):

    plan = plan_bracket(
        long_setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    assert long_setup.signal_price_ticks == 79_600

    assert plan.target_price_ticks == 79_900

    assert (
        plan.signal_geometry.stop_price_ticks
        == 79_500
    )


def test_short_absolute_target(short_setup):

    plan = plan_bracket(
        short_setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    assert short_setup.signal_price_ticks == 80_400

    assert plan.target_price_ticks == 80_100

    assert (
        plan.signal_geometry.stop_price_ticks
        == 80_500
    )


@pytest.mark.parametrize("short", (False, True))
def test_full_capture_targets_fair_price(short):

    setup = reversion_setup(
        distance=401,
        short=short
    )

    policy = replace(
        BRACKET_ADAPTIVE,
        fair_capture_bps=10_000
    )

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        policy
    ).plan

    assert plan.target_price_ticks == FAIR


def test_fraction_rounds_down():

    setup = reversion_setup(distance=101)

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    # 101 * 75% = 75.75 ticks.
    assert plan.target_distance_ticks == 75


# ==================================================
# Geometry filters
# ==================================================

def test_target_rounds_to_zero():

    result = plan_bracket(
        reversion_setup(distance=1),

        FPT_UPDATED,

        BRACKET_ADAPTIVE
    )

    assert not result.accepted

    assert result.rejection is (
        BracketRejection.TARGET_TOO_SMALL
    )


def test_minimum_target_boundary(long_setup):

    policy = replace(
        BRACKET_ADAPTIVE,
        minimum_target_ticks=300
    )

    assert plan_bracket(
        long_setup,
        FPT_UPDATED,
        policy
    ).accepted

    rejected = plan_bracket(
        long_setup,

        FPT_UPDATED,

        replace(
            policy,
            minimum_target_ticks=301
        )
    )

    assert rejected.rejection is (
        BracketRejection.TARGET_TOO_SMALL
    )


def test_minimum_reward_risk_boundary(long_setup):

    policy = replace(
        BRACKET_ADAPTIVE,

        minimum_reward_risk_bps=30_000
    )

    assert plan_bracket(
        long_setup,
        FPT_UPDATED,
        policy
    ).accepted

    result = plan_bracket(
        long_setup,

        FPT_UPDATED,

        replace(
            policy,
            minimum_reward_risk_bps=30_001
        )
    )

    assert not result.accepted

    assert result.rejection is (
        BracketRejection.REWARD_RISK_TOO_LOW
    )


# ==================================================
# Fill-price geometry
# ==================================================

@pytest.mark.parametrize(
    "short",
    (False, True)
)
def test_same_price_resolution(short):

    setup = reversion_setup(short=short)

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    resolved = resolve_bracket(
        plan,
        setup.signal_price_ticks
    )

    assert resolved.accepted

    assert resolved.geometry == plan.signal_geometry


def test_fixed_distance_shifts_target(long_setup):

    plan = plan_bracket(
        long_setup,
        FPT_UPDATED,
        BRACKET_FIXED
    ).plan

    resolved = resolve_bracket(
        plan,
        long_setup.signal_price_ticks + 20
    )

    assert resolved.geometry.target_distance_ticks == 152

    assert (
        resolved.geometry.target_price_ticks
        == plan.target_price_ticks + 20
    )

    assert (
        resolved.geometry.reward_risk
        == plan.reward_risk
    )


@pytest.mark.parametrize("short", (False, True))
def test_entry_toward_target_reduces_reward(short):

    setup = reversion_setup(short=short)

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    entry = (
        setup.signal_price_ticks
        + setup.direction_sign * 40
    )

    resolved = resolve_bracket(
        plan, entry
    )

    assert resolved.accepted

    assert (
        resolved.geometry.target_price_ticks
        == plan.target_price_ticks
    )

    assert resolved.geometry.target_distance_ticks == 260

    assert resolved.geometry.reward_risk == Fraction(13, 5)


@pytest.mark.parametrize("short", (False, True))
def test_entry_away_from_target_increases_reward(short):

    setup = reversion_setup(short=short)

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    entry = (
        setup.signal_price_ticks
        - setup.direction_sign * 40
    )

    resolved = resolve_bracket(
        plan, entry
    )

    assert resolved.accepted

    assert (
        resolved.geometry.target_price_ticks
        == plan.target_price_ticks
    )

    assert resolved.geometry.target_distance_ticks == 340

    assert resolved.geometry.reward_risk == Fraction(17, 5)


@pytest.mark.parametrize("short", (False, True))
@pytest.mark.parametrize("overshoot", (0, 1, 40))
def test_target_already_reached(short, overshoot):

    setup = reversion_setup(short=short)

    plan = plan_bracket(
        setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    entry = (
        plan.target_price_ticks
        + setup.direction_sign * overshoot
    )

    result = resolve_bracket(plan, entry)

    assert not result.accepted

    assert result.rejection is (
        BracketRejection.TARGET_REACHED
    )


def test_fill_can_violate_minimum_rrr(long_setup):

    policy = replace(
        BRACKET_ADAPTIVE,

        minimum_reward_risk_bps=25_000
    )

    plan = plan_bracket(
        long_setup,
        FPT_UPDATED,
        policy
    ).plan

    result = resolve_bracket(
        plan,

        long_setup.signal_price_ticks + 60
    )

    assert not result.accepted

    assert result.rejection is (
        BracketRejection.REWARD_RISK_TOO_LOW
    )


def test_fill_can_violate_minimum_target(long_setup):

    policy = replace(
        BRACKET_ADAPTIVE,

        minimum_target_ticks=200
    )

    plan = plan_bracket(
        long_setup,
        FPT_UPDATED,
        policy
    ).plan

    result = resolve_bracket(
        plan,

        long_setup.signal_price_ticks + 101
    )

    assert result.rejection is (
        BracketRejection.TARGET_TOO_SMALL
    )


def test_resolution_does_not_mutate_plan(long_setup):

    plan = plan_bracket(
        long_setup,
        FPT_UPDATED,
        BRACKET_ADAPTIVE
    ).plan

    original_geometry = plan.signal_geometry

    resolve_bracket(
        plan,
        long_setup.signal_price_ticks + 100
    )

    assert plan.signal_geometry == original_geometry


# ==================================================
# Candidate parameter grid
# ==================================================

def test_candidate_grid(long_setup):

    results = generate_adaptive_plans(
        long_setup,

        FPT_UPDATED,

        stop_distances_ticks=(40, 100, 200),

        capture_fractions_bps=(2500, 5000, 7500, 10000)
    )

    assert len(results) == 12

    assert all(result.accepted for result in results)

    assert {
        result.plan.stop_distance_ticks
        for result in results
    } == {40, 100, 200}

    assert {
        result.plan.target_distance_ticks
        for result in results
    } == {100, 200, 300, 400}

    assert all(
        result.plan.setup is long_setup
        for result in results
    )


def test_grid_preserves_rejected_candidates(long_setup):

    policy = replace(
        BRACKET_ADAPTIVE,

        minimum_reward_risk_bps=20_000
    )

    results = generate_adaptive_plans(
        long_setup,

        FPT_UPDATED,

        stop_distances_ticks=(100, 200),

        capture_fractions_bps=(2500, 10000),

        base_policy=policy
    )

    assert len(results) == 4

    assert sum(r.accepted for r in results) == 2


def test_duplicate_grid_parameters(long_setup):

    results = generate_adaptive_plans(
        long_setup,

        FPT_UPDATED,

        stop_distances_ticks=(100, 100),

        capture_fractions_bps=(7500, 7500)
    )

    assert len(results) == 1


def test_grid_rejects_continuation():

    with pytest.raises(ValueError):

        generate_adaptive_plans(
            opening_setup(),

            FPT_UPDATED,

            stop_distances_ticks=(100,),

            capture_fractions_bps=(7500,)
        )