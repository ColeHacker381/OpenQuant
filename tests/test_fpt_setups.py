import pytest

from dataclasses import replace
from datetime import date, timedelta

from openquant.market import (
    OHLCVBar,
    BarInterval
)

from openquant.market.windows import (
    NY_AM,
    extract_window_history
)

from openquant.strategy import MarketSnapshot

from openquant.strategy.fpt import (
    FPT_LEGACY,
    FPT_UPDATED,
    EntryConfig,
    EntryMode,
    SetupKind,
    MarketRegime,
    DirectionalBias,
    StructureConfirmation,
    qualifies_entry,
    detect_setup,
    iter_setups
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

    return OHLCVBar(
        timestamp=START + timedelta(minutes=minute),

        symbol=SYMBOL,

        interval=BarInterval.MINUTE_1,

        open_ticks=opening,

        high_ticks=(
            max(opening, close)
            if high is None
            else high
        ),

        low_ticks=(
            min(opening, close)
            if low is None
            else low
        ),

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


def configuration(mode=EntryMode.EITHER):

    return replace(
        FPT_UPDATED,

        entry=replace(
            FPT_UPDATED.entry,

            mode=mode
        )
    )


@pytest.fixture
def prior():

    return (
        bar(
            20,
            79_880,
            79_900,
            high=79_950,
            low=79_870
        ),

        bar(
            21,
            79_880,
            79_900,
            high=79_930,
            low=79_860
        )
    )


@pytest.fixture
def displacement_only(prior):

    return snapshot(
        *prior,

        bar(
            22,
            79_870,
            79_920
        )
    )


@pytest.fixture
def structure_only(prior):

    return snapshot(
        *prior,

        bar(
            22,
            79_950,
            79_955
        )
    )


@pytest.fixture
def both(prior):

    return snapshot(
        *prior,

        bar(
            22,
            79_880,
            79_960
        )
    )


@pytest.fixture
def neither(prior):

    return snapshot(
        *prior,

        bar(
            22,
            79_900,
            79_905
        )
    )


def mirror(candle):

    # Reflect prices around fair value to
    # produce the corresponding short case.

    return replace(
        candle,

        open_ticks=2 * FAIR - candle.open_ticks,

        close_ticks=2 * FAIR - candle.close_ticks,

        high_ticks=2 * FAIR - candle.low_ticks,

        low_ticks=2 * FAIR - candle.high_ticks
    )


# ==================================================
# Configuration
# ==================================================

def test_legacy_entry_policy():

    assert FPT_LEGACY.entry.mode is EntryMode.BOTH

    assert FPT_LEGACY.entry.allow_continuation_technical


def test_updated_entry_policy():

    assert FPT_UPDATED.entry.mode is EntryMode.EITHER

    assert not (
        FPT_UPDATED.entry.allow_continuation_technical
    )


@pytest.mark.parametrize(
    "changes",
    (
        {"mode": "either"},
        {"allow_reversion": 1},
        {"allow_continuation_technical": 1}
    )
)
def test_invalid_entry_config(changes):

    with pytest.raises(TypeError):

        EntryConfig(**changes)


# ==================================================
# Entry truth table
# ==================================================

@pytest.mark.parametrize(
    "displacement,structure,accepted_modes",
    (
        (
            False,
            False,
            ()
        ),

        (
            True,
            False,
            (
                EntryMode.DISPLACEMENT,
                EntryMode.EITHER
            )
        ),

        (
            False,
            True,
            (
                EntryMode.STRUCTURE,
                EntryMode.EITHER
            )
        ),

        (
            True,
            True,
            tuple(EntryMode)
        )
    )
)
def test_entry_truth_table(
    displacement,
    structure,
    accepted_modes
):

    for mode in EntryMode:

        assert qualifies_entry(
            mode,
            displacement,
            structure
        ) == (mode in accepted_modes)


# ==================================================
# Complete setup detection
# ==================================================

@pytest.mark.parametrize(
    "mode",
    tuple(EntryMode)
)
def test_displacement_only_policy(
    displacement_only,
    mode
):

    setup = detect_setup(
        displacement_only,

        configuration(mode)
    )

    allowed = mode in (
        EntryMode.DISPLACEMENT,
        EntryMode.EITHER
    )

    assert (setup is not None) == allowed

    if setup is not None:

        assert setup.kind is SetupKind.DISPLACEMENT

        assert setup.displacement_aligned

        assert not setup.structure_aligned


@pytest.mark.parametrize(
    "mode",
    tuple(EntryMode)
)
def test_structure_only_policy(
    structure_only,
    mode
):

    setup = detect_setup(
        structure_only,

        configuration(mode)
    )

    allowed = mode in (
        EntryMode.STRUCTURE,
        EntryMode.EITHER
    )

    assert (setup is not None) == allowed

    if setup is not None:

        assert setup.kind is SetupKind.STRUCTURE

        assert setup.structure_aligned

        assert not setup.displacement_aligned


@pytest.mark.parametrize(
    "mode",
    tuple(EntryMode)
)
def test_both_conditions_produce_one_setup(
    both,
    mode
):

    setup = detect_setup(
        both,

        configuration(mode)
    )

    assert setup is not None

    assert setup.kind is SetupKind.BOTH

    assert setup.displacement_aligned

    assert setup.structure_aligned


@pytest.mark.parametrize(
    "mode",
    tuple(EntryMode)
)
def test_neither_condition_rejected(
    neither,
    mode
):

    assert detect_setup(
        neither,

        configuration(mode)
    ) is None


def test_presets_produce_different_setups(
    displacement_only
):

    assert detect_setup(
        displacement_only,
        FPT_LEGACY
    ) is None

    assert detect_setup(
        displacement_only,
        FPT_UPDATED
    ) is not None


# ==================================================
# Direction and fair-price geometry
# ==================================================

def test_long_reversion_geometry(both):

    setup = detect_setup(
        both,
        FPT_UPDATED
    )

    assert setup.regime is MarketRegime.REVERSION

    assert setup.direction is DirectionalBias.LONG

    assert setup.direction_sign == 1

    assert setup.signal_price_ticks == 79_960

    assert setup.fair_price_ticks == FAIR

    assert setup.fair_distance_ticks == 40

    assert setup.toward_fair_ticks == 40

    assert setup.reversion_distance_ticks == 40


def test_short_reversion_geometry(both):

    reflected = snapshot(
        *(
            mirror(candle)
            for candle in both.completed_bars
        )
    )

    setup = detect_setup(
        reflected,
        FPT_UPDATED
    )

    assert setup.direction is DirectionalBias.SHORT

    assert setup.direction_sign == -1

    assert setup.signal_price_ticks == 80_040

    assert setup.fair_distance_ticks == 40

    assert setup.toward_fair_ticks == 40

    assert setup.reversion_distance_ticks == 40


def test_continuation_fair_price_is_behind():

    setup = detect_setup(
        snapshot(
            bar(0, FAIR, FAIR + 80)
        ),

        FPT_UPDATED
    )

    assert setup.regime is MarketRegime.CONTINUATION

    assert setup.kind is SetupKind.OPENING

    assert setup.fair_distance_ticks == 80

    assert setup.toward_fair_ticks == -80

    assert setup.reversion_distance_ticks == 0


def test_setup_timing(both):

    setup = detect_setup(
        both,
        FPT_UPDATED
    )

    assert setup.timestamp == both.as_of

    assert setup.trading_date == DATE

    assert setup.window == WINDOW.name

    assert setup.window_end == WINDOW.end

    assert setup.seconds_remaining == 67 * 60

    assert setup.market_symbol == SYMBOL


def test_missing_fair_price_rejected(both):

    missing = replace(
        both,
        fair_price_ticks=None
    )

    assert detect_setup(
        missing,
        FPT_UPDATED
    ) is None


def test_fair_price_deadband(both):

    config = replace(
        FPT_UPDATED,

        minimum_fair_distance_ticks=41
    )

    assert detect_setup(
        both,
        config
    ) is None


def test_exact_fair_distance_boundary(both):

    config = replace(
        FPT_UPDATED,

        minimum_fair_distance_ticks=40
    )

    assert detect_setup(
        both,
        config
    ) is not None


def test_at_fair_price_rejected(prior):

    current = snapshot(
        *prior,

        bar(22, 79_880, FAIR)
    )

    assert detect_setup(
        current,
        FPT_UPDATED
    ) is None


# ==================================================
# Opening continuation
# ==================================================

@pytest.mark.parametrize(
    "mode",
    tuple(EntryMode)
)
def test_opening_independent_of_entry_mode(mode):

    setup = detect_setup(
        snapshot(
            bar(0, FAIR, FAIR + 80)
        ),

        configuration(mode)
    )

    assert setup is not None

    assert setup.kind is SetupKind.OPENING

    assert setup.opening is not None

    assert not setup.displacement_aligned

    assert not setup.structure_aligned


def test_opening_doji_rejected():

    assert detect_setup(
        snapshot(
            bar(0, FAIR, FAIR)
        ),

        FPT_UPDATED
    ) is None


def test_legacy_opening_disabled():

    assert detect_setup(
        snapshot(
            bar(0, FAIR, FAIR + 80)
        ),

        FPT_LEGACY
    ) is None


def test_opening_is_not_a_reversion_distance_filter():

    config = replace(
        FPT_UPDATED,

        minimum_fair_distance_ticks=100
    )

    setup = detect_setup(
        snapshot(
            bar(0, FAIR, FAIR + 20)
        ),

        config
    )

    assert setup is not None

    assert setup.kind is SetupKind.OPENING


# ==================================================
# Regime-specific entry policies
# ==================================================

@pytest.fixture
def continuation():

    return snapshot(
        bar(0, FAIR, FAIR + 20),

        bar(1, FAIR + 20, FAIR + 40),

        bar(2, FAIR + 40, FAIR + 100)
    )


def test_updated_technical_continuation_disabled(
    continuation
):

    assert detect_setup(
        continuation,
        FPT_UPDATED
    ) is None


def test_technical_continuation_can_be_enabled(
    continuation
):

    config = replace(
        FPT_UPDATED,

        entry=replace(
            FPT_UPDATED.entry,

            allow_continuation_technical=True
        )
    )

    setup = detect_setup(
        continuation,
        config
    )

    assert setup is not None

    assert setup.kind is SetupKind.BOTH

    assert setup.regime is MarketRegime.CONTINUATION

    assert setup.direction is DirectionalBias.LONG

    assert setup.opening is None


def test_reversion_can_be_disabled(both):

    config = replace(
        FPT_UPDATED,

        entry=replace(
            FPT_UPDATED.entry,

            allow_reversion=False
        )
    )

    assert detect_setup(
        both,
        config
    ) is None


def test_window_end_not_tradable():

    current = snapshot(
        bar(89, 79_800, 79_900)
    )

    assert detect_setup(
        current,
        FPT_UPDATED
    ) is None


# ==================================================
# Structural ambiguity
# ==================================================

def test_dual_structure_break_does_not_qualify(
    prior
):

    config = replace(
        configuration(EntryMode.STRUCTURE),

        structure=replace(
            FPT_UPDATED.structure,

            confirmation=StructureConfirmation.WICK
        )
    )

    current = snapshot(
        *prior,

        bar(
            22,
            79_870,
            79_920,

            high=79_960,

            low=79_850
        )
    )

    assert detect_setup(
        current,
        config
    ) is None


def test_dual_break_preserves_valid_displacement(
    prior
):

    config = replace(
        configuration(EntryMode.EITHER),

        structure=replace(
            FPT_UPDATED.structure,

            confirmation=StructureConfirmation.WICK
        )
    )

    current = snapshot(
        *prior,

        bar(
            22,
            79_870,
            79_920,

            high=79_960,

            low=79_850
        )
    )

    setup = detect_setup(
        current,
        config
    )

    assert setup.kind is SetupKind.DISPLACEMENT

    assert not setup.structure_aligned


# ==================================================
# Independence and deterministic setup identity
# ==================================================

def test_bracket_changes_do_not_change_setup(both):

    changed = replace(
        FPT_UPDATED,

        stop_distance_ticks=300,

        target_distance_ticks=800
    )

    assert detect_setup(
        both,
        FPT_UPDATED
    ) == detect_setup(
        both,
        changed
    )


def test_setup_identity_preserved_across_modes(both):

    first = detect_setup(
        both,

        configuration(EntryMode.DISPLACEMENT)
    )

    second = detect_setup(
        both,

        configuration(EntryMode.STRUCTURE)
    )

    assert first.key == second.key

    assert first == second


def test_setup_contains_no_account_or_bracket(both):

    setup = detect_setup(
        both,
        FPT_UPDATED
    )

    for field in (
        "account_id",
        "balance_cents",
        "quantity",
        "stop_distance_ticks",
        "target_distance_ticks"
    ):

        assert not hasattr(setup, field)


# ==================================================
# Causal historical iteration
# ==================================================

def second(offset, price):

    return OHLCVBar(
        timestamp=START + timedelta(seconds=offset),

        symbol=SYMBOL,

        interval=BarInterval.SECOND_1,

        open_ticks=price,

        high_ticks=price,

        low_ticks=price,

        close_ticks=price,

        volume=10
    )


def test_future_market_changes_preserve_setup_prefix():

    common = (
        second(0, FAIR),

        second(59, FAIR + 80)
    )

    history_a = extract_window_history(
        WINDOW,

        SYMBOL,

        (
            *common,

            second(60, FAIR + 80),

            second(119, FAIR + 200)
        )
    )

    history_b = extract_window_history(
        WINDOW,

        SYMBOL,

        (
            *common,

            second(60, FAIR + 80),

            second(119, FAIR - 200)
        )
    )

    setups_a = tuple(
        iter_setups(
            history_a,
            FPT_UPDATED
        )
    )

    setups_b = tuple(
        iter_setups(
            history_b,
            FPT_UPDATED
        )
    )

    assert setups_a

    assert setups_b

    assert setups_a[0] == setups_b[0]

    assert setups_a[0].timestamp == (
        START + timedelta(minutes=1)
    )

    assert setups_a[0].kind is SetupKind.OPENING