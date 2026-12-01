import pytest

from dataclasses import replace
from datetime import date, timedelta
from fractions import Fraction

from openquant.market import (
    OHLCVBar,
    BarInterval
)

from openquant.market.windows import NY_AM

from openquant.strategy import MarketSnapshot

from openquant.strategy.fpt import (
    FPTConfig,
    FPT_LEGACY,
    FPT_UPDATED,
    OpeningConfig,
    DisplacementConfig,
    DisplacementConfirmation,
    DirectionalBias,
    measure_candle,
    measure_displacement,
    qualifies_displacement,
    detect_opening_candidate,
    opening_bracket_ticks
)


DATE = date(2025, 3, 19)

WINDOW = NY_AM.resolve(DATE)

START = WINDOW.start

SYMBOL = "NQM5"

FAIR = 80_000


# ==================================================
# Helpers
# ==================================================

def bar(
    minute,
    opening,
    close,
    *,
    high=None,
    low=None
):

    high = (
        max(opening, close)
        if high is None
        else high
    )

    low = (
        min(opening, close)
        if low is None
        else low
    )

    return OHLCVBar(
        timestamp=START + timedelta(minutes=minute),

        symbol=SYMBOL,

        interval=BarInterval.MINUTE_1,

        open_ticks=opening,

        high_ticks=high,

        low_ticks=low,

        close_ticks=close,

        volume=100
    )


def snapshot(*bars, fair=FAIR):

    return MarketSnapshot(
        as_of=bars[-1].end_timestamp,

        window=WINDOW,

        market_symbol=SYMBOL,

        fair_price_ticks=fair,

        completed_bars=tuple(bars)
    )


def displacement_config(
    confirmation=DisplacementConfirmation.NONE,
    **changes
):

    return DisplacementConfig(
        confirmation=confirmation,
        **changes
    )


@pytest.fixture
def previous():

    return bar(
        0,
        80_000,
        80_040,
        high=80_060,
        low=79_990
    )


# ==================================================
# Configuration and presets
# ==================================================

def test_legacy_preset():

    assert FPT_LEGACY.continuation_minutes == 15

    assert not FPT_LEGACY.opening.enabled

    assert (
        FPT_LEGACY.displacement.confirmation

        is DisplacementConfirmation.BODY
    )


def test_updated_preset():

    assert FPT_UPDATED.continuation_minutes == 5

    assert FPT_UPDATED.opening.enabled

    assert (
        FPT_UPDATED.displacement.confirmation

        is DisplacementConfirmation.NONE
    )

    assert FPT_UPDATED.opening.large_body_multiplier == 2


def test_original_config_compatibility():

    config = FPTConfig()

    assert config.continuation_minutes == 15

    assert config.reward_risk == pytest.approx(1.52)


def test_nested_parameter_modification():

    original = FPT_UPDATED

    changed = replace(
        original,

        displacement=replace(
            original.displacement,

            body_ratio_threshold_bps=15_000
        )
    )

    assert (
        original.displacement.body_ratio_threshold_bps

        == 10_000
    )

    assert (
        changed.displacement.body_ratio_threshold_bps

        == 15_000
    )

    assert original != changed


@pytest.mark.parametrize(
    "changes",
    (
        {"minimum_body_ticks": 0},

        {"body_ratio_threshold_bps": -1},

        {"body_ratio_threshold_bps": True},

        {"require_contiguous": 1},

        {"confirmation": "wick"}
    )
)
def test_invalid_displacement_config(changes):

    with pytest.raises((TypeError, ValueError)):

        DisplacementConfig(**changes)


@pytest.mark.parametrize(
    "changes",
    (
        {"enabled": 1},

        {"large_body_threshold_ticks": 0},

        {"large_body_multiplier": 0},

        {"large_body_multiplier": 1.5}
    )
)
def test_invalid_opening_config(changes):

    with pytest.raises((TypeError, ValueError)):

        OpeningConfig(**changes)


# ==================================================
# Candle features
# ==================================================

def test_bullish_candle_measurements():

    features = measure_candle(
        bar(
            0,
            80_000,
            80_040,
            high=80_060,
            low=79_990
        )
    )

    assert features.direction is DirectionalBias.LONG

    assert features.body_ticks == 40

    assert features.range_ticks == 70

    assert features.upper_wick_ticks == 20

    assert features.lower_wick_ticks == 10

    assert features.body_to_range == Fraction(4, 7)


def test_bearish_candle_measurements():

    features = measure_candle(
        bar(
            0,
            80_040,
            80_000,
            high=80_060,
            low=79_990
        )
    )

    assert features.direction is DirectionalBias.SHORT

    assert features.body_ticks == 40

    assert features.upper_wick_ticks == 20

    assert features.lower_wick_ticks == 10


def test_doji_measurements():

    features = measure_candle(
        bar(
            0,
            80_000,
            80_000,
            high=80_020,
            low=79_980
        )
    )

    assert features.direction is DirectionalBias.NEUTRAL

    assert features.body_ticks == 0

    assert features.body_to_range == 0


def test_zero_range_candle():

    features = measure_candle(
        bar(0, 80_000, 80_000)
    )

    assert features.range_ticks == 0

    assert features.body_to_range is None


# ==================================================
# Mechanical displacement
# ==================================================

def test_insufficient_history():

    result = measure_displacement(
        snapshot(
            bar(0, 80_000, 80_040)
        )
    )

    assert result is None


def test_mechanical_displacement(previous):

    current = bar(
        1,
        79_970,
        80_030
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.body_ratio == Fraction(3, 2)

    assert features.direction is DirectionalBias.LONG

    assert features.close_beyond_body_ticks == -10

    assert features.close_beyond_wick_ticks == -30

    assert qualifies_displacement(
        features,
        displacement_config()
    )


def test_equal_body_size_rejected(previous):

    current = bar(
        1,
        80_040,
        80_080
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.body_ratio == 1

    assert not qualifies_displacement(
        features,
        displacement_config()
    )


def test_smaller_body_rejected(previous):

    current = bar(
        1,
        80_040,
        80_060
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert not qualifies_displacement(
        features,
        displacement_config()
    )


def test_relative_size_rule_can_be_relaxed(previous):

    current = bar(
        1,
        80_040,
        80_070
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert qualifies_displacement(
        features,

        displacement_config(
            body_ratio_threshold_bps=5000
        )
    )


def test_exact_custom_ratio_boundary(previous):

    current = bar(
        1,
        80_000,
        80_060
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.body_ratio == Fraction(3, 2)

    assert not qualifies_displacement(
        features,

        displacement_config(
            body_ratio_threshold_bps=15_000
        )
    )

    assert qualifies_displacement(
        features,

        displacement_config(
            body_ratio_threshold_bps=14_999
        )
    )


def test_minimum_body_size(previous):

    current = bar(
        1,
        80_000,
        80_060
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert not qualifies_displacement(
        features,

        displacement_config(
            minimum_body_ticks=61
        )
    )

    assert qualifies_displacement(
        features,

        displacement_config(
            minimum_body_ticks=60
        )
    )


def test_previous_doji():

    previous = bar(
        0,
        80_000,
        80_000
    )

    current = bar(
        1,
        80_000,
        80_020
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.body_ratio is None

    assert qualifies_displacement(
        features,
        displacement_config()
    )


def test_current_doji_rejected(previous):

    current = bar(
        1,
        80_040,
        80_040
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert not qualifies_displacement(
        features,
        displacement_config()
    )


# ==================================================
# Body and wick confirmation
# ==================================================

def test_body_confirmation_without_wick(previous):

    current = bar(
        1,
        79_990,
        80_045
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.breaks_previous_body

    assert not features.breaks_previous_wick

    assert features.close_beyond_body_ticks == 5

    assert features.close_beyond_wick_ticks == -15

    assert qualifies_displacement(
        features,

        displacement_config(
            DisplacementConfirmation.BODY
        )
    )

    assert not qualifies_displacement(
        features,

        displacement_config(
            DisplacementConfirmation.WICK
        )
    )


def test_bullish_wick_confirmation(previous):

    current = bar(
        1,
        80_000,
        80_061
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.close_beyond_wick_ticks == 1

    assert qualifies_displacement(
        features,

        displacement_config(
            DisplacementConfirmation.WICK
        )
    )


def test_bearish_wick_confirmation():

    previous = bar(
        0,
        80_000,
        79_960,
        high=80_010,
        low=79_940
    )

    current = bar(
        1,
        80_000,
        79_939
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.direction is DirectionalBias.SHORT

    assert features.close_beyond_body_ticks == 21

    assert features.close_beyond_wick_ticks == 1

    assert qualifies_displacement(
        features,

        displacement_config(
            DisplacementConfirmation.WICK
        )
    )


def test_exact_body_touch_not_break(previous):

    current = bar(
        1,
        79_980,
        80_040
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.close_beyond_body_ticks == 0

    assert not features.breaks_previous_body


def test_exact_wick_touch_not_break(previous):

    current = bar(
        1,
        80_000,
        80_060
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert features.close_beyond_wick_ticks == 0

    assert not features.breaks_previous_wick


def test_legacy_and_updated_differ(previous):

    current = bar(
        1,
        79_970,
        80_030
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert not qualifies_displacement(
        features,
        FPT_LEGACY.displacement
    )

    assert qualifies_displacement(
        features,
        FPT_UPDATED.displacement
    )


# ==================================================
# Missing observations and chronology
# ==================================================

def test_noncontiguous_candles_rejected(previous):

    current = bar(
        2,
        80_000,
        80_100
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert not features.contiguous

    assert not qualifies_displacement(
        features,
        displacement_config()
    )


def test_noncontiguous_experimental_variant(previous):

    current = bar(
        2,
        80_000,
        80_100
    )

    features = measure_displacement(
        snapshot(previous, current)
    )

    assert qualifies_displacement(
        features,

        displacement_config(
            require_contiguous=False
        )
    )


def test_future_candle_rejected(previous):

    current = bar(
        1,
        80_000,
        80_100
    )

    invalid = replace(
        snapshot(previous, current),

        as_of=current.timestamp
    )

    with pytest.raises(
        ValueError,
        match="decision time"
    ):

        measure_displacement(invalid)


def test_overlapping_candles_rejected(previous):

    with pytest.raises(
        ValueError,
        match="overlap"
    ):

        measure_displacement(
            snapshot(previous, previous)
        )


def test_future_changes_do_not_modify_features(previous):

    current = bar(
        1,
        80_000,
        80_100
    )

    original = snapshot(
        previous,
        current
    )

    before = measure_displacement(original)

    # Later snapshots contain new market information.

    later = snapshot(
        previous,
        current,
        bar(2, 80_100, 79_500)
    )

    measure_displacement(later)

    assert measure_displacement(original) == before


# ==================================================
# Opening continuation
# ==================================================

@pytest.mark.parametrize(
    "closing,direction",
    (
        (80_080, DirectionalBias.LONG),

        (79_920, DirectionalBias.SHORT)
    )
)
def test_opening_direction(closing, direction):

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, closing)
        ),

        FPT_UPDATED
    )

    assert candidate is not None

    assert candidate.direction is direction

    assert candidate.body_ticks == 80

    assert candidate.timestamp == (
        START + timedelta(minutes=1)
    )


def test_opening_disabled_in_legacy():

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, 80_080)
        ),

        FPT_LEGACY
    )

    assert candidate is None


def test_opening_doji_rejected():

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, FAIR)
        ),

        FPT_UPDATED
    )

    assert candidate is None


def test_opening_requires_fair_price():

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, 80_080),
            fair=None
        ),

        FPT_UPDATED
    )

    assert candidate is None


def test_opening_cannot_repeat():

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, 80_080),

            bar(1, 80_080, 80_120)
        ),

        FPT_UPDATED
    )

    assert candidate is None


def test_late_first_candle_not_opening():

    candidate = detect_opening_candidate(
        snapshot(
            bar(1, FAIR, 80_080)
        ),

        FPT_UPDATED
    )

    assert candidate is None


def test_pure_reversion_disables_opening():

    config = replace(
        FPT_UPDATED,

        continuation_minutes=0
    )

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, 80_080)
        ),

        config
    )

    assert candidate is None


# ==================================================
# Opening bracket policies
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
def test_opening_bracket_boundary(body, expected):

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, FAIR + body)
        ),

        FPT_UPDATED
    )

    assert opening_bracket_ticks(
        candidate,
        FPT_UPDATED
    ) == expected


def test_opening_multiplier_is_configurable():

    config = replace(
        FPT_UPDATED,

        opening=replace(
            FPT_UPDATED.opening,

            large_body_multiplier=3
        )
    )

    candidate = detect_opening_candidate(
        snapshot(
            bar(0, FAIR, FAIR + 120)
        ),

        config
    )

    assert opening_bracket_ticks(
        candidate,
        config
    ) == (300, 456)


def test_bracket_policy_does_not_change_setup():

    original = FPT_UPDATED

    changed = replace(
        original,

        stop_distance_ticks=200,

        target_distance_ticks=500
    )

    current = snapshot(
        bar(0, FAIR, FAIR + 80)
    )

    first = detect_opening_candidate(
        current,
        original
    )

    second = detect_opening_candidate(
        current,
        changed
    )

    assert first == second

    assert opening_bracket_ticks(
        first,
        original
    ) != opening_bracket_ticks(
        second,
        changed
    )