import pytest

from dataclasses import replace
from datetime import date, timedelta

from openquant.market import (
    OHLCVBar,
    BarInterval
)

from openquant.market.windows import NY_AM

from openquant.strategy import MarketSnapshot

from openquant.strategy.fpt import (
    FPTConfig,
    FPT_UPDATED,
    DirectionalBias,
    StructureMode,
    StructureConfirmation,
    StructureConfig,
    measure_structure,
    structure_directions
)


DATE = date(2025, 3, 19)

WINDOW = NY_AM.resolve(DATE)

START = WINDOW.start

SYMBOL = "NQM5"

BASE = 80_000


# ==================================================
# Helpers
# ==================================================

def bar(
    minute,
    *,
    high=100,
    low=0,
    close=50,
    opening=None,
    symbol=SYMBOL
):

    if opening is None:

        opening = close

    return OHLCVBar(
        timestamp=(
            START + timedelta(minutes=minute)
        ),

        symbol=symbol,

        interval=BarInterval.MINUTE_1,

        open_ticks=BASE + opening,

        high_ticks=BASE + high,

        low_ticks=BASE + low,

        close_ticks=BASE + close,

        volume=100
    )


def snapshot(*bars):

    return MarketSnapshot(
        as_of=bars[-1].end_timestamp,

        window=WINDOW,

        market_symbol=SYMBOL,

        fair_price_ticks=BASE,

        completed_bars=tuple(bars)
    )


def swing_config(**changes):

    return replace(
        StructureConfig(
            mode=StructureMode.SWING
        ),

        **changes
    )


@pytest.fixture
def swing_bars():

    # The center candle is a potential swing high.
    #
    # Highs:
    # 100, 110, 140, 120, 115
    #
    # Pivot: candle 2
    # Confirmed: close of candle 4

    return (
        bar(0, high=100),

        bar(1, high=110),

        bar(2, high=140),

        bar(3, high=120),

        bar(4, high=115)
    )


# ==================================================
# Configuration
# ==================================================

def test_default_structure_config():

    config = StructureConfig()

    assert config.mode is StructureMode.ROLLING

    assert config.lookback_bars == 2

    assert config.confirmation is (
        StructureConfirmation.CLOSE
    )


def test_fpt_nested_structure_config():

    original = FPT_UPDATED

    changed = replace(
        original,

        structure=replace(
            original.structure,

            mode=StructureMode.SWING
        )
    )

    assert original.structure.mode is (
        StructureMode.ROLLING
    )

    assert changed.structure.mode is (
        StructureMode.SWING
    )

    assert original != changed


@pytest.mark.parametrize(
    "changes",
    (
        {"lookback_bars": 0},

        {"lookback_bars": True},

        {"swing_left_bars": 0},

        {"swing_right_bars": 0},

        {"swing_search_bars": 4},

        {"minimum_break_ticks": 0},

        {"mode": "rolling"},

        {"confirmation": "close"},

        {"first_break_only": 1},

        {"require_contiguous": 1}
    )
)
def test_invalid_structure_config(changes):

    with pytest.raises((TypeError, ValueError)):

        StructureConfig(**changes)


# ==================================================
# Rolling structure
# ==================================================

def test_insufficient_rolling_history():

    features = measure_structure(
        snapshot(
            bar(0),
            bar(1)
        )
    )

    assert features.bullish is None

    assert features.bearish is None


def test_bullish_rolling_break():

    config = StructureConfig()

    current = snapshot(
        bar(0, high=100),

        bar(1, high=120),

        bar(
            2,

            high=150,

            close=130
        )
    )

    features = measure_structure(
        current,
        config
    )

    assert (
        features.bullish.level.price_ticks
        == BASE + 120
    )

    assert features.bullish.close_break_ticks == 10

    assert features.bullish.wick_break_ticks == 30

    assert structure_directions(
        features,
        config
    ) == (DirectionalBias.LONG,)


def test_bearish_rolling_break():

    config = StructureConfig()

    current = snapshot(
        bar(0, low=20),

        bar(1, low=10),

        bar(
            2,

            low=-20,

            close=0
        )
    )

    features = measure_structure(
        current,
        config
    )

    assert (
        features.bearish.level.price_ticks
        == BASE + 10
    )

    assert features.bearish.close_break_ticks == 10

    assert features.bearish.wick_break_ticks == 30

    assert structure_directions(
        features,
        config
    ) == (DirectionalBias.SHORT,)


def test_current_candle_excluded_from_reference():

    features = measure_structure(
        snapshot(
            bar(0, high=100),

            bar(1, high=110),

            bar(
                2,

                high=300,

                close=200
            )
        )
    )

    assert (
        features.bullish.level.price_ticks
        == BASE + 110
    )


def test_rolling_level_known_before_signal():

    current = snapshot(
        bar(0),

        bar(1),

        bar(2)
    )

    features = measure_structure(current)

    assert (
        features.bullish.level.known_at

        == current.latest_bar.timestamp
    )


def test_rolling_lookback_is_configurable():

    current = snapshot(
        bar(0, high=200),

        bar(1, high=100),

        bar(2, high=110),

        bar(
            3,

            high=150,

            close=140
        )
    )

    short = StructureConfig(
        lookback_bars=2
    )

    long = StructureConfig(
        lookback_bars=3
    )

    assert structure_directions(
        measure_structure(current, short),

        short
    ) == (DirectionalBias.LONG,)

    assert structure_directions(
        measure_structure(current, long),

        long
    ) == ()


def test_equal_rolling_high_uses_latest_origin():

    features = measure_structure(
        snapshot(
            bar(0, high=120),

            bar(1, high=120),

            bar(2)
        )
    )

    assert features.bullish.level.origin_at == (
        START + timedelta(minutes=1)
    )


# ==================================================
# Confirmation policies
# ==================================================

def test_wick_break_without_close():

    current = snapshot(
        bar(0, high=100),

        bar(1, high=120),

        bar(
            2,

            high=150,

            close=110
        )
    )

    close_config = StructureConfig()

    wick_config = replace(
        close_config,

        confirmation=StructureConfirmation.WICK
    )

    features = measure_structure(current)

    assert structure_directions(
        features,
        close_config
    ) == ()

    assert structure_directions(
        features,
        wick_config
    ) == (DirectionalBias.LONG,)


def test_exact_touch_not_break():

    config = StructureConfig()

    features = measure_structure(
        snapshot(
            bar(0, high=100),

            bar(1, high=120),

            bar(
                2,

                high=120,

                close=120
            )
        )
    )

    assert features.bullish.close_break_ticks == 0

    assert structure_directions(
        features,
        config
    ) == ()


def test_minimum_break_boundary():

    current = snapshot(
        bar(0, high=100),

        bar(1, high=120),

        bar(
            2,

            high=140,

            close=125
        )
    )

    features = measure_structure(current)

    assert structure_directions(
        features,

        StructureConfig(
            minimum_break_ticks=5
        )
    ) == (DirectionalBias.LONG,)

    assert structure_directions(
        features,

        StructureConfig(
            minimum_break_ticks=6
        )
    ) == ()


def test_dual_direction_wick_break_preserved():

    config = StructureConfig(
        confirmation=StructureConfirmation.WICK
    )

    features = measure_structure(
        snapshot(
            bar(0, high=100, low=0),

            bar(1, high=120, low=-10),

            bar(
                2,

                high=150,

                low=-30,

                close=50
            )
        ),

        config
    )

    assert structure_directions(
        features,
        config
    ) == (
        DirectionalBias.LONG,

        DirectionalBias.SHORT
    )


# ==================================================
# Confirmed swings
# ==================================================

def test_swing_cannot_be_used_on_confirmation_candle(
    swing_bars
):

    config = swing_config()

    features = measure_structure(
        snapshot(*swing_bars),

        config
    )

    # Candle 4 is the current decision candle.
    # It must not also serve as an already
    # completed right-hand confirmation candle.

    assert features.bullish is None


def test_confirmed_swing_available_next_candle(
    swing_bars
):

    config = swing_config()

    features = measure_structure(
        snapshot(
            *swing_bars,

            bar(
                5,

                high=160,

                close=150
            )
        ),

        config
    )

    level = features.bullish.level

    assert level.price_ticks == BASE + 140

    assert level.origin_at == (
        START + timedelta(minutes=2)
    )

    assert level.known_at == (
        START + timedelta(minutes=5)
    )

    assert structure_directions(
        features,
        config
    ) == (DirectionalBias.LONG,)


def test_confirmed_swing_low():

    config = swing_config()

    features = measure_structure(
        snapshot(
            bar(0, low=0),

            bar(1, low=-10),

            bar(2, low=-40),

            bar(3, low=-20),

            bar(4, low=-15),

            bar(
                5,

                low=-60,

                close=-50
            )
        ),

        config
    )

    assert (
        features.bearish.level.price_ticks
        == BASE - 40
    )

    assert structure_directions(
        features,
        config
    ) == (DirectionalBias.SHORT,)


def test_equal_highs_do_not_define_strict_swing():

    config = swing_config()

    features = measure_structure(
        snapshot(
            bar(0, high=100),

            bar(1, high=110),

            bar(2, high=140),

            bar(3, high=140),

            bar(4, high=115),

            bar(5, high=160)
        ),

        config
    )

    assert features.bullish is None


def test_right_confirmation_is_configurable(
    swing_bars
):

    current = snapshot(*swing_bars)

    faster = swing_config(
        swing_right_bars=1
    )

    slower = swing_config(
        swing_right_bars=2
    )

    assert (
        measure_structure(current, faster)
        .bullish is not None
    )

    assert (
        measure_structure(current, slower)
        .bullish is None
    )


def test_swing_search_limit():

    config = swing_config(
        swing_search_bars=5
    )

    current = snapshot(
        bar(0, high=100),

        bar(1, high=110),

        bar(2, high=140),

        bar(3, high=120),

        bar(4, high=115),

        bar(5, high=110),

        bar(6, high=100),

        bar(7, high=90)
    )

    features = measure_structure(
        current,
        config
    )

    assert features.bullish is None


# ==================================================
# First break versus repeated break
# ==================================================

def test_previously_broken_swing_rejected(
    swing_bars
):

    config = swing_config()

    current = snapshot(
        *swing_bars,

        bar(
            5,

            high=160,

            close=150
        ),

        bar(
            6,

            high=170,

            close=160
        )
    )

    features = measure_structure(
        current,
        config
    )

    assert features.bullish.close_break_ticks == 20

    assert (
        features.bullish.prior_close_break_ticks
        == 10
    )

    assert structure_directions(
        features,
        config
    ) == ()


def test_repeated_breaks_can_be_enabled(
    swing_bars
):

    config = swing_config(
        first_break_only=False
    )

    features = measure_structure(
        snapshot(
            *swing_bars,

            bar(
                5,

                high=160,

                close=150
            ),

            bar(
                6,

                high=170,

                close=160
            )
        ),

        config
    )

    assert structure_directions(
        features,
        config
    ) == (DirectionalBias.LONG,)


def test_first_close_break_after_previous_wick(
    swing_bars
):

    close_config = swing_config()

    wick_config = replace(
        close_config,

        confirmation=StructureConfirmation.WICK
    )

    features = measure_structure(
        snapshot(
            *swing_bars,

            bar(
                5,

                high=160,

                close=130
            ),

            bar(
                6,

                high=170,

                close=150
            )
        ),

        close_config
    )

    assert structure_directions(
        features,
        close_config
    ) == (DirectionalBias.LONG,)

    assert structure_directions(
        features,
        wick_config
    ) == ()


# ==================================================
# Missing data and chronological validity
# ==================================================

def test_missing_minute_resets_structure():

    current = snapshot(
        bar(0),

        bar(2),

        bar(
            3,

            high=150,

            close=140
        )
    )

    features = measure_structure(current)

    assert features.gap_encountered

    assert features.bullish is None


def test_missing_minute_can_be_allowed():

    config = StructureConfig(
        require_contiguous=False
    )

    features = measure_structure(
        snapshot(
            bar(0),

            bar(2),

            bar(
                3,

                high=150,

                close=140
            )
        ),

        config
    )

    assert features.gap_encountered

    assert structure_directions(
        features,
        config
    ) == (DirectionalBias.LONG,)


def test_structure_recovers_after_gap():

    features = measure_structure(
        snapshot(
            bar(0),

            bar(2),

            bar(3),

            bar(
                4,

                high=150,

                close=140
            )
        )
    )

    assert features.bullish is not None


def test_duplicate_candle_rejected():

    candle = bar(0)

    with pytest.raises(
        ValueError,

        match="overlap"
    ):

        measure_structure(
            snapshot(
                candle,

                candle,

                bar(1)
            )
        )


def test_contract_mismatch_rejected():

    with pytest.raises(
        ValueError,

        match="contract mismatch"
    ):

        measure_structure(
            snapshot(
                bar(0, symbol="NQU5"),

                bar(1),

                bar(2)
            )
        )


def test_future_candle_rejected():

    current = snapshot(
        bar(0),

        bar(1),

        bar(2)
    )

    invalid = replace(
        current,

        as_of=current.latest_bar.timestamp
    )

    with pytest.raises(
        ValueError,

        match="decision time"
    ):

        measure_structure(invalid)


# ==================================================
# Feature independence
# ==================================================

def test_confirmation_does_not_change_raw_features():

    current = snapshot(
        bar(0),

        bar(1),

        bar(
            2,

            high=150,

            close=90
        )
    )

    close_config = StructureConfig()

    wick_config = replace(
        close_config,

        confirmation=StructureConfirmation.WICK
    )

    assert (
        measure_structure(current, close_config)

        == measure_structure(current, wick_config)
    )


def test_future_prices_do_not_change_prior_features(
    swing_bars
):

    config = swing_config()

    past = snapshot(
        *swing_bars,

        bar(
            5,

            high=160,

            close=150
        )
    )

    before = measure_structure(
        past,
        config
    )

    future_a = snapshot(
        *past.completed_bars,

        bar(6, high=500, close=400)
    )

    future_b = snapshot(
        *past.completed_bars,

        bar(6, low=-500, close=-400)
    )

    measure_structure(future_a, config)

    measure_structure(future_b, config)

    assert measure_structure(
        past,
        config
    ) == before


def test_bracket_configuration_is_independent():

    original = FPTConfig()

    changed = replace(
        original,

        stop_distance_ticks=200,

        target_distance_ticks=500
    )

    current = snapshot(
        bar(0),

        bar(1),

        bar(
            2,

            high=160,

            close=150
        )
    )

    assert (
        measure_structure(
            current,

            original.structure
        )

        == measure_structure(
            current,

            changed.structure
        )
    )