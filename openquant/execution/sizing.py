from dataclasses import dataclass
from enum import Enum

from ..market.instruments import require_integer
from ..propfirm.ruleset import TradingRules

from .config import ExecutionConfig


class RiskMode(str, Enum):

    GROSS = "gross"

    ALL_IN = "all_in"


@dataclass(frozen=True)
class ContractRisk:

    gross_stop_cents: int

    stop_slippage_cents: int

    round_trip_commission_cents: int

    @property
    def all_in_cents(self) -> int:

        return (
            self.gross_stop_cents
            + self.stop_slippage_cents
            + self.round_trip_commission_cents
        )


def calculate_contract_risk(
    config: ExecutionConfig,
    stop_distance_ticks: int
) -> ContractRisk:

    if not isinstance(config, ExecutionConfig):

        raise TypeError(
            "Invalid execution configuration"
        )

    require_integer(
        stop_distance_ticks,
        "Stop distance",
        1
    )

    tick_value = (
        config.execution_instrument.tick_value_cents
    )

    return ContractRisk(
        gross_stop_cents=(
            stop_distance_ticks * tick_value
        ),

        stop_slippage_cents=(
            config.costs.stop_slippage_ticks
            * tick_value
        ),

        round_trip_commission_cents=(
            config.costs.round_trip_commission_cents(1)
        )
    )

@dataclass(frozen=True)
class SizingResult:

    quantity: int

    risk_mode: RiskMode

    risk_budget_cents: int

    contract_risk: ContractRisk

    budget_quantity: int

    contract_limit: int | None

    loss_distance_quantity: int | None

    @property
    def can_trade(self) -> bool:

        return self.quantity > 0

    @property
    def gross_risk_cents(self) -> int:

        return (
            self.quantity
            * self.contract_risk.gross_stop_cents
        )

    @property
    def all_in_risk_cents(self) -> int:

        return (
            self.quantity
            * self.contract_risk.all_in_cents
        )

    @property
    def budget_used_cents(self) -> int:

        if self.risk_mode is RiskMode.GROSS:

            return self.gross_risk_cents

        return self.all_in_risk_cents

    @property
    def unused_budget_cents(self) -> int:

        return (
            self.risk_budget_cents
            - self.budget_used_cents
        )

    @property
    def limiting_factors(self) -> tuple[str, ...]:

        reasons = []

        if self.quantity == self.budget_quantity:

            reasons.append("risk_budget")

        if (
            self.contract_limit is not None

            and self.quantity == self.contract_limit
        ):

            reasons.append("contract_limit")

        if (
            self.loss_distance_quantity is not None

            and self.quantity == self.loss_distance_quantity
        ):

            reasons.append("loss_distance")

        return tuple(reasons)

def size_position(
    config: ExecutionConfig,
    *,
    stop_distance_ticks: int,
    risk_budget_cents: int,
    risk_mode: RiskMode = RiskMode.ALL_IN,
    max_contracts: int | None = None,
    loss_distance_cents: int | None = None,
    reserve_cents: int = 1
) -> SizingResult:

    require_integer(
        risk_budget_cents,
        "Risk budget",
        0
    )

    require_integer(
        reserve_cents,
        "Reserve",
        0
    )

    if not isinstance(risk_mode, RiskMode):

        raise TypeError("Invalid risk mode")

    if max_contracts is not None:

        require_integer(
            max_contracts,
            "Contract limit",
            0
        )

    if loss_distance_cents is not None:

        require_integer(
            loss_distance_cents,
            "Loss distance",
            0
        )

    contract_risk = calculate_contract_risk(
        config,
        stop_distance_ticks
    )

    budget_risk_per_contract = (
        contract_risk.gross_stop_cents

        if risk_mode is RiskMode.GROSS

        else contract_risk.all_in_cents
    )

    budget_quantity = (
        risk_budget_cents
        // budget_risk_per_contract
    )

    limits = [budget_quantity]

    if max_contracts is not None:

        limits.append(max_contracts)

    loss_distance_quantity = None

    if loss_distance_cents is not None:

        available = max(
            0,
            loss_distance_cents - reserve_cents
        )

        # Account loss boundaries always account
        # for modeled execution costs, regardless
        # of the chosen risk-budget convention.

        loss_distance_quantity = (
            available
            // contract_risk.all_in_cents
        )

        limits.append(loss_distance_quantity)

    return SizingResult(
        quantity=min(limits),

        risk_mode=risk_mode,

        risk_budget_cents=risk_budget_cents,

        contract_risk=contract_risk,

        budget_quantity=budget_quantity,

        contract_limit=max_contracts,

        loss_distance_quantity=loss_distance_quantity
    )

def contract_limit_for(
    config: ExecutionConfig,
    trading_rules: TradingRules | None
) -> int | None:

    if trading_rules is None:

        return None

    if not isinstance(trading_rules, TradingRules):

        raise TypeError("Invalid trading rules")

    symbol = config.execution_instrument.symbol

    if symbol == "NQ":

        return trading_rules.max_mini_contracts

    if symbol == "MNQ":

        return trading_rules.max_micro_contracts

    raise ValueError(
        f"Unsupported execution instrument: {symbol}"
    )