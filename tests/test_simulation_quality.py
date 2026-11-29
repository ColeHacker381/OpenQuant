import pytest

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from random import Random
from datetime import timedelta

from scripts.experiment_lifecycle import (
    build_revision,
    build_simulator
)

from scripts.demo_lifecycle import (
    build_revision as build_transition_revision
)

from openquant.propfirm.ruleset import (
    DrawdownType,
    DrawdownRules,
    BreachAction,
    FeeRules
)

from openquant.propfirm.validation import (
    SimulationMode
)

from openquant.propfirm.revision import (
    UnresolvedRule,
    UnresolvedReason
)

from openquant.simulation.accounting import (
    audit_lifecycle_accounting,
    AccountingInvariantError
)

from openquant.simulation.capabilities import (
    OutcomeCapabilities,
    SimulationCapabilityError,
    inspect_capabilities,
    require_capabilities
)

from openquant.simulation.lifecycle import (
    AccountLifecycle
)

from openquant.simulation.events import (
    SessionStarted,
    SessionEnded,
    TradeRealized
)

from openquant.simulation.outcomes import (
    BernoulliOutcomeSource,
    ReplayOutcomeSource,
    TradeOpportunity
)

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies,
    BufferPayoutPolicy,
    MaximumPayoutPolicy,
    DrawdownRelativeRiskPolicy,
    ResetPolicy
)


# ==================================================
# Helpers
# ==================================================

@pytest.fixture
def simulator():

    return build_simulator(
        build_revision(),

        evaluation_risk=100,

        funded_risk=150
    )


def modify_stage(revision, stage, **kwargs):

    ruleset = revision.firm.ruleset

    updated_stage = replace(
        getattr(ruleset, stage),
        **kwargs
    )

    return replace(
        revision,

        firm=replace(
            revision.firm,

            ruleset=replace(
                ruleset,

                **{stage: updated_stage}
            )
        )
    )


def trade_day(lifecycle, timestamp, pnl):

    session_id = timestamp.date().isoformat()

    lifecycle.process(
        SessionStarted(
            timestamp,
            session_id
        )
    )

    if lifecycle.account.is_active:

        lifecycle.process(
            TradeRealized(
                timestamp + timedelta(minutes=1),
                pnl
            )
        )

    if lifecycle.account.is_active:

        lifecycle.process(
            SessionEnded(
                timestamp + timedelta(hours=1),

                session_id,

                positions_flat=True
            )
        )


# ==================================================
# Capability validation
# ==================================================

def test_synthetic_capability_report(simulator):

    report = inspect_capabilities(
        simulator.revision,

        simulator.config.mode,

        OutcomeCapabilities()
    )

    assert report.supported

    assert report.has_approximations


def test_approximations_require_permission(simulator):

    report = inspect_capabilities(
        simulator.revision,

        simulator.config.mode,

        OutcomeCapabilities()
    )

    with pytest.raises(
        SimulationCapabilityError
    ):

        require_capabilities(report)


def test_explicit_approximation_permission(simulator):

    report = inspect_capabilities(
        simulator.revision,

        simulator.config.mode,

        OutcomeCapabilities()
    )

    require_capabilities(
        report,
        allow_approximations=True
    )


def test_equity_path_warning(simulator):

    report = inspect_capabilities(
        simulator.revision,

        simulator.config.mode,

        OutcomeCapabilities(
            complete_equity_path=False
        )
    )

    assert any(
        issue.path.endswith(".drawdown")

        for issue in report.warnings
    )


def test_complete_equity_path_removes_warning(
    simulator
):

    report = inspect_capabilities(
        simulator.revision,

        simulator.config.mode,

        OutcomeCapabilities(
            complete_equity_path=True
        )
    )

    assert not any(
        issue.path.endswith(".drawdown")

        for issue in report.warnings
    )


def test_unresolved_rule_blocks_simulation(
    simulator
):

    revision = replace(
        simulator.revision,

        metadata=replace(
            simulator.revision.metadata,

            unresolved_rules=(
                UnresolvedRule(
                    path="ruleset.funded.payout",

                    reason=UnresolvedReason.UNKNOWN,

                    description=(
                        "Unknown payout restriction"
                    )
                ),
            )
        )
    )

    report = inspect_capabilities(
        revision,

        simulator.config.mode,

        OutcomeCapabilities()
    )

    assert not report.supported

    with pytest.raises(
        SimulationCapabilityError
    ):

        require_capabilities(
            report,

            allow_approximations=True
        )


def test_evaluation_only_ignores_funded_warnings(
    simulator
):

    report = inspect_capabilities(
        simulator.revision,

        SimulationMode.EVALUATION_ONLY,

        OutcomeCapabilities()
    )

    assert not any(
        issue.path.startswith("ruleset.funded")

        for issue in report.issues
    )


# ==================================================
# Lifecycle accounting audits
# ==================================================

@pytest.fixture
def lifecycle(simulator):

    return AccountLifecycle.purchase(
        "audit_account",

        build_transition_revision(),

        simulator.config.start,

        require_verified=False
    )


def test_fresh_account_audit(lifecycle):

    audit_lifecycle_accounting(
        lifecycle.account
    )


def test_audit_is_read_only(lifecycle):

    before = deepcopy(
        lifecycle.account
    )

    audit_lifecycle_accounting(
        lifecycle.account
    )

    assert lifecycle.account == before


def test_failed_evaluation_audit(
    lifecycle,
    simulator
):

    trade_day(
        lifecycle,

        simulator.config.start,

        -100_000
    )

    audit_lifecycle_accounting(
        lifecycle.account
    )


def test_reset_archive_audit(
    lifecycle,
    simulator
):

    start = simulator.config.start

    trade_day(
        lifecycle,
        start,
        -100_000
    )

    lifecycle.reset(
        start + timedelta(days=1)
    )

    audit_lifecycle_accounting(
        lifecycle.account
    )


def test_archive_corruption_detected(
    lifecycle,
    simulator
):

    start = simulator.config.start

    trade_day(
        lifecycle,
        start,
        -100_000
    )

    lifecycle.reset(
        start + timedelta(days=1)
    )

    archive = lifecycle.account.stage_history

    archive[0] = replace(
        archive[0],

        ending_balance_cents=(
            archive[0].ending_balance_cents
            + 1
        )
    )

    with pytest.raises(
        AccountingInvariantError
    ):

        audit_lifecycle_accounting(
            lifecycle.account
        )


def test_cash_chronology_corruption_detected(
    lifecycle,
    simulator
):

    start = simulator.config.start

    trade_day(
        lifecycle,
        start,
        -100_000
    )

    lifecycle.reset(
        start + timedelta(days=1)
    )

    lifecycle.account.cash_flows.reverse()

    with pytest.raises(
        AccountingInvariantError
    ):

        audit_lifecycle_accounting(
            lifecycle.account
        )


# ==================================================
# Deterministic boundary cases
# ==================================================

@pytest.mark.parametrize(
    "probability",
    [0.0, 1.0]
)
def test_extreme_win_rates(
    simulator,
    probability
):

    updated = replace(
        simulator,

        source=BernoulliOutcomeSource(
            probability,
            Fraction(2),
            5
        )
    )

    result = updated.run(42)

    if probability == 0:

        assert not (
            result.lifecycle.evaluation_passed
        )

        assert result.lifecycle.payout_count == 0

    else:

        assert (
            result.lifecycle.evaluation_passed
        )

        assert result.lifecycle.reached_funded

        assert result.lifecycle.received_payout


def test_result_cash_conservation(simulator):

    for seed in range(30):

        result = simulator.run(seed)

        account = result.lifecycle

        assert account.net_cash_cents == (
            account.cash_received_cents
            - account.expenses_cents
        )


def test_result_counter_conservation(simulator):

    for seed in range(30):

        result = simulator.run(seed)

        assert result.opportunities_inspected == (
            result.opportunities_executed

            + result.authorization_rejections

            + result.risk_policy_skips
        )

        assert (
            result.lifecycle.total_trades

            <= result.opportunities_executed
        )


# ==================================================
# Randomized simulation configuration
# ==================================================

def randomized_simulator(base, seed):

    rng = Random(seed)

    revision = base.revision

    drawdown_type = rng.choice(
        list(DrawdownType)
    )

    evaluation = (
        revision.firm.ruleset.evaluation
    )

    funded = (
        revision.firm.ruleset.funded
    )

    revision = modify_stage(
        revision,

        "evaluation",

        drawdown=DrawdownRules(
            drawdown_type,
            1000
        ),

        daily_loss=replace(
            evaluation.daily_loss,

            action=rng.choice(
                list(BreachAction)
            )
        ),

        fees=replace(
            evaluation.fees,
            reset=75
        )
    )

    revision = modify_stage(
        revision,

        "funded",

        drawdown=DrawdownRules(
            drawdown_type,
            1000,

            trailing_stop_balance=(
                None

                if drawdown_type
                is DrawdownType.STATIC

                else 25_100
            )
        ),

        daily_loss=replace(
            funded.daily_loss,

            action=rng.choice(
                list(BreachAction)
            )
        )
    )

    risk = rng.randint(
        2500,
        30_000
    )

    policy = rng.choice((
        FixedRiskPolicy(risk),

        DrawdownRelativeRiskPolicy(
            fraction=Fraction(
                rng.randint(1, 4),
                10
            ),

            maximum_risk_cents=risk,

            minimum_risk_cents=1000,

            reserve_cents=2500
        )
    ))

    return replace(
        base,

        revision=revision,

        source=BernoulliOutcomeSource(
            win_probability=rng.choice((
                0.0,
                0.35,
                0.41,
                0.50,
                0.65,
                1.0
            )),

            reward_risk=Fraction(
                rng.randint(10, 30),
                10
            ),

            trades_per_session=rng.randint(
                1, 8
            )
        ),

        risk_policies=StageRiskPolicies(
            evaluation=FixedRiskPolicy(risk),

            funded=policy,

            live=policy
        ),

        payout_policy=rng.choice((
            MaximumPayoutPolicy(),

            BufferPayoutPolicy(
                reserve_cents=rng.randint(
                    25_000,
                    150_000
                )
            )
        )),

        reset_policy=ResetPolicy(
            maximum_resets=rng.randint(0, 2)
        ),

        config=replace(
            base.config,

            maximum_sessions=rng.randint(
                5, 100
            ),

            commission_cents=rng.randint(
                0, 1000
            )
        )
    )


# ==================================================
# Randomized integration tests
# ==================================================

@pytest.mark.parametrize(
    "seed",
    range(100)
)
def test_randomized_strict_fast_equivalence(
    simulator,
    seed
):

    candidate = randomized_simulator(
        simulator,
        seed
    )

    strict = replace(
        candidate,

        config=replace(
            candidate.config,
            strict=True
        )
    )

    fast = replace(
        candidate,

        config=replace(
            candidate.config,
            strict=False
        )
    )

    strict_result = strict.run(seed)

    fast_result = fast.run(seed)

    assert strict_result == fast_result

    result = strict_result.lifecycle

    assert result.net_cash_cents == (
        result.cash_received_cents
        - result.expenses_cents
    )

    assert result.payout_count >= 0

    assert result.reset_count >= 0

    assert (
        strict_result.sessions_consumed

        <= candidate.config.maximum_sessions
    )


@pytest.mark.parametrize(
    "seed",
    range(30)
)
def test_randomized_reproducibility(
    simulator,
    seed
):

    candidate = randomized_simulator(
        simulator,
        seed
    )

    assert (
        candidate.run(seed)
        == candidate.run(seed)
    )


@pytest.mark.parametrize(
    "seed",
    range(20)
)
def test_configuration_remains_unchanged(
    simulator,
    seed
):

    candidate = randomized_simulator(
        simulator,
        seed
    )

    before = deepcopy(candidate)

    candidate.run(seed)

    assert candidate == before

# ==================================================
# Profile-guided optimization regression tests
# ==================================================

from dataclasses import FrozenInstanceError

from itertools import islice

from openquant.propfirm.validation import (
    get_cached_type_hints
)

from openquant.propfirm.ruleset import (
    DrawdownRules
)

from openquant.simulation.simulator import (
    _NORMAL_TRADE_REQUEST,
    _NEWS_TRADE_REQUEST
)


def test_type_hint_cache():

    get_cached_type_hints.cache_clear()

    first = get_cached_type_hints(
        DrawdownRules
    )

    second = get_cached_type_hints(
        DrawdownRules
    )

    assert first is second

    info = get_cached_type_hints.cache_info()

    assert info.misses == 1

    assert info.hits == 1


def test_cached_type_hints_are_immutable():

    hints = get_cached_type_hints(
        DrawdownRules
    )

    with pytest.raises(TypeError):

        hints["amount"] = str


def test_cached_requests_are_immutable():

    with pytest.raises(FrozenInstanceError):

        _NORMAL_TRADE_REQUEST.during_news = True


def test_cached_request_contexts():

    assert not (
        _NORMAL_TRADE_REQUEST.during_news
    )

    assert _NEWS_TRADE_REQUEST.during_news

    assert (
        _NORMAL_TRADE_REQUEST.proposed
        == _NEWS_TRADE_REQUEST.proposed
    )


def test_cached_exposure_is_immutable():

    with pytest.raises(FrozenInstanceError):

        _NORMAL_TRADE_REQUEST.proposed.micro_contracts = 2


def test_reused_outcomes_are_immutable():

    source = BernoulliOutcomeSource(
        win_probability=1.0,

        reward_risk=Fraction(38, 25),

        trades_per_session=5
    )

    sessions = list(
        islice(source.sessions(42), 3)
    )

    first = sessions[0][0]

    with pytest.raises(FrozenInstanceError):

        first.return_r = Fraction(-1)


def test_winning_outcome_reuse():

    source = BernoulliOutcomeSource(
        win_probability=1.0,

        reward_risk=Fraction(38, 25),

        trades_per_session=5
    )

    sessions = list(
        islice(source.sessions(42), 3)
    )

    first = sessions[0][0]

    assert all(
        opportunity is first

        for session in sessions

        for opportunity in session
    )


def test_losing_outcome_reuse():

    source = BernoulliOutcomeSource(
        win_probability=0.0,

        reward_risk=Fraction(38, 25),

        trades_per_session=5
    )

    sessions = list(
        islice(source.sessions(42), 3)
    )

    first = sessions[0][0]

    assert first.return_r == Fraction(-1)

    assert all(
        opportunity is first

        for session in sessions

        for opportunity in session
    )


def test_optimized_outcomes_preserve_random_stream():

    seed = 42

    rng = Random(seed)

    source = BernoulliOutcomeSource(
        win_probability=0.41,

        reward_risk=Fraction(38, 25),

        trades_per_session=5
    )

    expected = [
        Fraction(38, 25)

        if rng.random() < 0.41

        else Fraction(-1)

        for _ in range(500)
    ]

    actual = [
        opportunity.return_r

        for session in islice(
            source.sessions(seed),
            100
        )

        for opportunity in session
    ]

    assert actual == expected


@pytest.mark.parametrize(
    "seed",
    range(20)
)
def test_cache_does_not_change_results(
    simulator,
    seed
):

    get_cached_type_hints.cache_clear()

    first = simulator.run(seed)

    second = simulator.run(seed)

    assert first == second