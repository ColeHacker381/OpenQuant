import pytest

from dataclasses import replace

from datetime import (
    date,
    timedelta
)

from openquant.market import (
    OHLCVBar,
    BarInterval
)

from openquant.market.windows import (
    NY_AM,
    ASIA,
    LONDON,
    NY_PM
)

from openquant.strategy import MarketSnapshot

from openquant.strategy.fpt import (
    FPTConfig,
    MarketRegime,
    DirectionalBias,
    PriceLocation,
    analyze_context
)


DATE = date(2025, 3, 19)

FAIR = 80_000

SYMBOL = "NQM5"


def snapshot(
    minute,
    displacement,
    *,
    spec=NY_AM,
    fair=FAIR
):

    window = spec.resolve(DATE)

    timestamp = (
        window.start

        + timedelta(minutes=minute)
    )

    price = FAIR + displacement

    bar = OHLCVBar(
        timestamp=timestamp - timedelta(minutes=1),

        symbol=SYMBOL,

        interval=BarInterval.MINUTE_1,

        open_ticks=price,

        high_ticks=price,

        low_ticks=price,

        close_ticks=price,

        volume=100
    )

    return MarketSnapshot(
        as_of=timestamp,

        window=window,

        market_symbol=SYMBOL,

        fair_price_ticks=fair,

        completed_bars=(bar,)
    )


# ==================================================
# Configuration
# ==================================================

def test_default_configuration():

    config = FPTConfig()

    assert config.continuation_minutes == 15

    assert config.stop_distance_ticks == 100

    assert config.target_distance_ticks == 152

    assert config.reward_risk == pytest.approx(1.52)


@pytest.mark.parametrize(
    "changes",
    (
        {"continuation_minutes": -1},

        {"continuation_minutes": True},

        {"continuation_minutes": 1.5},

        {"minimum_fair_distance_ticks": 0},

        {"stop_distance_ticks": 0},

        {"target_distance_ticks": -1}
    )
)
def test_invalid_configuration(changes):

    with pytest.raises(ValueError):

        FPTConfig(**changes)


# ==================================================
# Continuation and reversion
# ==================================================

@pytest.mark.parametrize(
    "minute,displacement,regime,bias",
    (
        (
            1,
            100,
            MarketRegime.CONTINUATION,
            DirectionalBias.LONG
        ),

        (
            1,
            -100,
            MarketRegime.CONTINUATION,
            DirectionalBias.SHORT
        ),

        (
            14,
            100,
            MarketRegime.CONTINUATION,
            DirectionalBias.LONG
        ),

        (
            15,
            100,
            MarketRegime.REVERSION,
            DirectionalBias.SHORT
        ),

        (
            15,
            -100,
            MarketRegime.REVERSION,
            DirectionalBias.LONG
        ),

        (
            60,
            -100,
            MarketRegime.REVERSION,
            DirectionalBias.LONG
        )
    )
)
def test_regime_and_bias(
    minute,
    displacement,
    regime,
    bias
):

    context = analyze_context(
        snapshot(minute, displacement)
    )

    assert context.regime is regime

    assert context.bias is bias


def test_custom_continuation_boundary():

    config = FPTConfig(
        continuation_minutes=10
    )

    before = analyze_context(
        snapshot(9, 100),
        config
    )

    at_boundary = analyze_context(
        snapshot(10, 100),
        config
    )

    assert before.bias is DirectionalBias.LONG

    assert at_boundary.bias is DirectionalBias.SHORT


def test_pure_reversion_configuration():

    context = analyze_context(
        snapshot(1, 100),

        FPTConfig(
            continuation_minutes=0
        )
    )

    assert context.regime is MarketRegime.REVERSION

    assert context.bias is DirectionalBias.SHORT


# ==================================================
# Fair-price context
# ==================================================

@pytest.mark.parametrize(
    "displacement,location",
    (
        (100, PriceLocation.ABOVE),

        (-100, PriceLocation.BELOW),

        (0, PriceLocation.AT_FAIR_PRICE)
    )
)
def test_price_location(
    displacement,
    location
):

    context = analyze_context(
        snapshot(5, displacement)
    )

    assert context.location is location

    assert context.displacement_ticks == displacement


@pytest.mark.parametrize(
    "minute",
    (5, 20)
)
def test_at_fair_price_is_neutral(minute):

    context = analyze_context(
        snapshot(minute, 0)
    )

    assert context.bias is DirectionalBias.NEUTRAL

    assert not context.has_directional_bias


def test_missing_fair_price():

    context = analyze_context(
        snapshot(
            5,
            100,
            fair=None
        )
    )

    assert context.location is PriceLocation.UNKNOWN

    assert context.displacement_ticks is None

    assert context.bias is DirectionalBias.NEUTRAL


@pytest.mark.parametrize(
    "displacement",
    (-19, 0, 19)
)
def test_minimum_distance_filter(displacement):

    config = FPTConfig(
        minimum_fair_distance_ticks=20
    )

    context = analyze_context(
        snapshot(5, displacement),

        config
    )

    assert context.bias is DirectionalBias.NEUTRAL


def test_exact_minimum_distance_qualifies():

    config = FPTConfig(
        minimum_fair_distance_ticks=20
    )

    context = analyze_context(
        snapshot(5, 20),

        config
    )

    assert context.bias is DirectionalBias.LONG


# ==================================================
# Independent strategy windows
# ==================================================

@pytest.mark.parametrize(
    "spec",
    (ASIA, LONDON, NY_AM, NY_PM)
)
def test_regime_is_relative_to_window(spec):

    early = analyze_context(
        snapshot(
            5,
            100,
            spec=spec
        )
    )

    late = analyze_context(
        snapshot(
            20,
            100,
            spec=spec
        )
    )

    assert early.elapsed_seconds == 300

    assert early.bias is DirectionalBias.LONG

    assert late.elapsed_seconds == 1200

    assert late.bias is DirectionalBias.SHORT


def test_independent_fair_price_references():

    original = snapshot(5, 100)

    changed = replace(
        original,

        fair_price_ticks=80_200
    )

    first = analyze_context(original)

    second = analyze_context(changed)

    assert first.displacement_ticks == 100

    assert second.displacement_ticks == -100

    assert first.bias is DirectionalBias.LONG

    assert second.bias is DirectionalBias.SHORT


# ==================================================
# Strategy boundaries
# ==================================================

def test_window_end_is_closed():

    context = analyze_context(
        snapshot(90, 100)
    )

    assert context.regime is MarketRegime.CLOSED

    assert context.bias is DirectionalBias.NEUTRAL


def test_future_window_timestamp_rejected():

    current = snapshot(5, 100)

    changed = replace(
        current,

        as_of=(
            current.window.start

            - timedelta(seconds=1)
        )
    )

    with pytest.raises(
        ValueError,
        match="precedes"
    ):

        analyze_context(changed)


# ==================================================
# Deterministic analysis
# ==================================================

def test_repeated_analysis_is_identical():

    current = snapshot(10, 100)

    assert (
        analyze_context(current)

        == analyze_context(current)
    )


def test_context_does_not_depend_on_account_state():

    current = snapshot(10, 100)

    context = analyze_context(current)

    assert context.bias is DirectionalBias.LONG

    assert not hasattr(context, "balance_cents")

    assert not hasattr(context, "quantity")