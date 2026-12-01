from .account import (
    AccountState,
    SessionRecord,
    CashFlow
)

from .enums import AccountStatus

from .enums import CashFlowType

from .events import (
    SessionStarted,
    SessionEnded,
    EquityUpdated,
    TradeRealized
)


class AccountingError(ValueError):
    pass


class AccountingInvariantError(RuntimeError):
    pass

def assert_accounting_invariants(
    account: AccountState
) -> None:

    monetary_fields = (
        "starting_balance_cents",
        "balance_cents",
        "unrealized_pnl_cents",
        "realized_pnl_cents",
        "commissions_cents",
        "gross_withdrawals_cents",
        "session_realized_pnl_cents",
        "lifetime_gross_withdrawals_cents"
    )

    for name in monetary_fields:

        if type(getattr(account, name)) is not int:

            raise AccountingInvariantError(
                f"{name} must be integer cents"
            )

    expected_balance = (
        account.starting_balance_cents
        + account.realized_pnl_cents
        - account.gross_withdrawals_cents
    )

    if account.balance_cents != expected_balance:

        raise AccountingInvariantError(
            f"Balance mismatch: "
            f"expected {expected_balance}, "
            f"found {account.balance_cents}"
        )

    nonnegative_fields = (
        "commissions_cents",
        "trade_count",
        "session_trade_count",
        "payout_count",
        "gross_withdrawals_cents",
        "lifetime_payout_count",
        "lifetime_gross_withdrawals_cents"
    )

    for name in nonnegative_fields:

        value = getattr(account, name)

        if type(value) is not int or value < 0:

            raise AccountingInvariantError(
                f"{name} must be a nonnegative integer"
            )

    if (
        account.session_trade_count
        > account.trade_count
    ):

        raise AccountingInvariantError(
            "Session trade count exceeds stage trade count"
        )

    if (
        account.payout_count
        > account.lifetime_payout_count
    ):

        raise AccountingInvariantError(
            "Stage payout count exceeds lifetime count"
        )

    if (
        account.gross_withdrawals_cents
        > account.lifetime_gross_withdrawals_cents
    ):

        raise AccountingInvariantError(
            "Stage withdrawals exceed lifetime withdrawals"
        )

    if account.has_active_session:

        if (
            type(account.session_start_balance_cents)
            is not int

            or type(account.session_start_equity_cents)
            is not int
        ):

            raise AccountingInvariantError(
                "Active session requires starting values"
            )

    else:

        if (
            account.session_start_balance_cents is not None
            or account.session_start_equity_cents is not None
            or account.session_realized_pnl_cents != 0
            or account.session_trade_count != 0
            or account.session_locked
        ):

            raise AccountingInvariantError(
                "Inactive session contains stale state"
            )

    index = account.payout_cycle_start_index

    if (
        type(index) is not int
        or not 0 <= index <= len(
            account.session_history
        )
    ):

        raise AccountingInvariantError(
            "Invalid payout cycle index"
        )

    if (
        account.lifetime_payout_count
        != len(account.payout_history)
    ):

        raise AccountingInvariantError(
            "Lifetime payout count mismatch"
        )

    if account.payout_count == 0:

        if account.last_payout_timestamp is not None:

            raise AccountingInvariantError(
                "Unexpected payout timestamp"
            )

    elif account.last_payout_timestamp is None:

        raise AccountingInvariantError(
            "Missing payout timestamp"
        )

    if type(account.terminal_liquidation_pending) is not bool:

        raise AccountingInvariantError(
            "Invalid terminal liquidation flag"
        )

    if account.terminal_liquidation_pending:

        if account.status is not AccountStatus.TERMINATED:

            raise AccountingInvariantError(
                "Pending terminal liquidation requires "
                "a terminated account"
            )

        if not account.has_active_session:

            raise AccountingInvariantError(
                "Pending liquidation requires "
                "an active accounting session"
            )


def start_session(
    account: AccountState,
    event: SessionStarted
) -> None:

    if account.has_active_session:

        raise AccountingError(
            "A trading session is already active"
        )

    if any(
        record.session_id == event.session_id

        for record in account.session_history
    ):

        raise AccountingError(
            f"Session already completed: {event.session_id}"
        )

    account.session_id = event.session_id

    account.session_start_balance_cents = (
        account.balance_cents
    )

    account.session_start_equity_cents = (
        account.equity_cents
    )

    account.session_realized_pnl_cents = 0

    account.session_trade_count = 0

    account.session_locked = False

def update_equity(
    account: AccountState,
    event: EquityUpdated
) -> None:

    if not account.has_active_session:

        raise AccountingError(
            "Equity update requires an active session"
        )

    account.unrealized_pnl_cents = (
        event.unrealized_pnl_cents
    )

def realize_trade(
    account: AccountState,
    event: TradeRealized
) -> None:

    if not account.has_active_session:

        raise AccountingError(
            "Realized trade requires an active session"
        )

    net_pnl = event.net_pnl_cents

    # Update stage-level accounting
    account.balance_cents += net_pnl

    account.realized_pnl_cents += net_pnl

    account.commissions_cents += (
        event.commission_cents
    )

    account.trade_count += 1

    # Update session-level accounting
    account.session_realized_pnl_cents += (
        net_pnl
    )

    account.session_trade_count += 1

    # Replace aggregate unrealized PnL
    account.unrealized_pnl_cents = (
        event.remaining_unrealized_pnl_cents
    )

def end_session(
    account: AccountState,
    event: SessionEnded
) -> None:

    if not account.has_active_session:

        raise AccountingError(
            "No active session to end"
        )

    if account.session_id != event.session_id:

        raise AccountingError(
            "Session ID does not match the active session"
        )

    record = SessionRecord(
        session_id=account.session_id,

        starting_balance_cents=(
            account.session_start_balance_cents
        ),

        ending_balance_cents=(
            account.balance_cents
        ),

        net_trading_pnl_cents=(
            account.session_realized_pnl_cents
        ),

        trade_count=(
            account.session_trade_count
        )
    )

    account.session_history.append(record)

    # Clear temporary session state
    account.session_id = None

    account.session_start_balance_cents = None

    account.session_start_equity_cents = None

    account.session_realized_pnl_cents = 0

    account.session_trade_count = 0

    account.session_locked = False


def record_cash_flow(
    account: AccountState,
    flow: CashFlow
) -> None:

    if not isinstance(flow, CashFlow):

        raise TypeError(
            "Expected a CashFlow instance"
        )

    if flow.type is CashFlowType.PAYOUT:

        raise AccountingError(
            "Payout accounting requires the payout engine"
        )

    account.cash_flows.append(flow)

def audit_payout_accounting(
    account: AccountState
) -> None:

    assert_accounting_invariants(account)

    records = account.payout_history

    gross_total = sum(
        record.gross_amount_cents
        for record in records
    )

    trader_total = sum(
        record.trader_amount_cents
        for record in records
    )

    cash_total = sum(
        flow.amount_cents

        for flow in account.cash_flows

        if flow.type is CashFlowType.PAYOUT
    )

    if (
        gross_total
        != account.lifetime_gross_withdrawals_cents
    ):

        raise AccountingInvariantError(
            "Lifetime gross payout total mismatch"
        )

    if trader_total != cash_total:

        raise AccountingInvariantError(
            "Payout history and cash ledger disagree"
        )

    stage_records = [
        record

        for record in records

        if record.stage is account.stage
    ]

    if len(stage_records) != account.payout_count:

        raise AccountingInvariantError(
            "Stage payout count mismatch"
        )

    if sum(
        record.gross_amount_cents
        for record in stage_records
    ) != account.gross_withdrawals_cents:

        raise AccountingInvariantError(
            "Stage withdrawal total mismatch"
        )

    if stage_records:

        if (
            account.last_payout_timestamp
            != stage_records[-1].timestamp
        ):

            raise AccountingInvariantError(
                "Last payout timestamp mismatch"
            )

    for record in records:

        if (
            record.balance_before_cents
            - record.balance_after_cents
            != record.gross_amount_cents
        ):

            raise AccountingInvariantError(
                "Invalid payout balance adjustment"
            )

        if not (
            0 <= record.trader_amount_cents
            <= record.gross_amount_cents
        ):

            raise AccountingInvariantError(
                "Invalid payout profit split"
            )


def audit_lifecycle_accounting(
    account: AccountState
) -> None:

    audit_payout_accounting(account)

    def require(condition, message):

        if not condition:

            raise AccountingInvariantError(
                message
            )

    # External cash must be conserved.

    expenses = sum(
        -flow.amount_cents

        for flow in account.cash_flows

        if flow.amount_cents < 0
    )

    received = sum(
        flow.amount_cents

        for flow in account.cash_flows

        if flow.amount_cents > 0
    )

    require(
        account.net_cash_flow_cents
        == received - expenses,

        "Lifetime cash accounting mismatch"
    )

    require(
        account.total_cash_expenses_cents
        == expenses,

        "Lifetime expense mismatch"
    )

    require(
        account.total_cash_received_cents
        == received,

        "Lifetime revenue mismatch"
    )

    # Verify every archived stage's balance.

    for index, stage in enumerate(
        account.stage_history
    ):

        expected_balance = (
            stage.starting_balance_cents

            + stage.realized_pnl_cents

            - stage.gross_withdrawals_cents
        )

        require(
            stage.ending_balance_cents
            == expected_balance,

            f"Archived stage {index} "
            "balance mismatch"
        )

        require(
            stage.commissions_cents >= 0,

            f"Archived stage {index} "
            "has negative commissions"
        )

        require(
            stage.trade_count >= 0,

            f"Archived stage {index} "
            "has negative trade count"
        )

        if stage.started_at is not None:

            require(
                stage.started_at <= stage.ended_at,

                f"Archived stage {index} "
                "has invalid timestamps"
            )

    # Stage and lifetime withdrawal totals
    # must agree.

    archived_withdrawals = sum(
        stage.gross_withdrawals_cents

        for stage in account.stage_history
    )

    require(
        archived_withdrawals
        + account.gross_withdrawals_cents

        == account.lifetime_gross_withdrawals_cents,

        "Archived withdrawal totals mismatch"
    )

    archived_payout_count = sum(
        stage.payout_count

        for stage in account.stage_history
    )

    require(
        archived_payout_count
        + account.payout_count

        == account.lifetime_payout_count,

        "Archived payout counts mismatch"
    )

    # Cash flow records must remain chronological.

    for previous, current in zip(
        account.cash_flows,
        account.cash_flows[1:]
    ):

        require(
            previous.timestamp <= current.timestamp,

            "Cash ledger is not chronological"
        )

    # Payout records must remain chronological.

    for previous, current in zip(
        account.payout_history,
        account.payout_history[1:]
    ):

        require(
            previous.timestamp <= current.timestamp,

            "Payout history is not chronological"
        )

    # Archived stages cannot overlap.

    for previous, current in zip(
        account.stage_history,
        account.stage_history[1:]
    ):

        if current.started_at is not None:

            require(
                previous.ended_at
                <= current.started_at,

                "Archived stages overlap"
            )

    if (
        account.stage_history
        and account.stage_started_at is not None
    ):

        require(
            account.stage_history[-1].ended_at

            <= account.stage_started_at,

            "Current stage overlaps archive"
        )