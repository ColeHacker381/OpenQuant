from dataclasses import dataclass
from enum import Enum

from ..propfirm.ruleset import (
    DrawdownType,
    BalanceReference,
    TransitionType
)

from ..propfirm.validation import SimulationMode
from ..propfirm.revision import FirmRevision


class CapabilitySeverity(str, Enum):

    ERROR = "error"

    WARNING = "warning"


@dataclass(frozen=True)
class CapabilityIssue:

    path: str

    message: str

    severity: CapabilitySeverity


@dataclass(frozen=True)
class CapabilityReport:

    issues: tuple[CapabilityIssue, ...]

    @property
    def errors(self):

        return tuple(
            issue

            for issue in self.issues

            if issue.severity
            is CapabilitySeverity.ERROR
        )

    @property
    def warnings(self):

        return tuple(
            issue

            for issue in self.issues

            if issue.severity
            is CapabilitySeverity.WARNING
        )

    @property
    def supported(self) -> bool:

        return not self.errors

    @property
    def has_approximations(self) -> bool:

        return bool(self.warnings)

    def __str__(self):

        lines = [
            "Simulation supported"
            if self.supported
            else "Simulation unsupported"
        ]

        for issue in self.issues:

            lines.append(
                f"{issue.severity.value.upper()} "
                f"{issue.path}: {issue.message}"
            )

        return "\n".join(lines)


class SimulationCapabilityError(ValueError):

    pass

@dataclass(frozen=True)
class OutcomeCapabilities:

    complete_equity_path: bool = False

    actual_contract_sizing: bool = False

    exchange_calendar: bool = False

    verified_news_context: bool = False

    actual_execution_costs: bool = False

def selected_stages(
    revision: FirmRevision,
    mode: SimulationMode
):

    ruleset = revision.firm.ruleset

    if mode is SimulationMode.EVALUATION_ONLY:

        names = ("evaluation",)

    elif mode is SimulationMode.FUNDED_ONLY:

        names = ("funded",)

    elif mode is SimulationMode.FULL_LIFECYCLE:

        names = (
            "evaluation",
            "funded",
            "live"
        )

    else:

        raise ValueError(
            "Unsupported simulation mode"
        )

    return tuple(
        (name, getattr(ruleset, name))

        for name in names

        if getattr(ruleset, name) is not None
    )

def inspect_capabilities(
    revision: FirmRevision,
    mode: SimulationMode,
    outcome: OutcomeCapabilities
) -> CapabilityReport:

    issues = []

    def warning(path, message):

        issues.append(
            CapabilityIssue(
                path,
                message,
                CapabilitySeverity.WARNING
            )
        )

    def error(path, message):

        issues.append(
            CapabilityIssue(
                path,
                message,
                CapabilitySeverity.ERROR
            )
        )

    stages = selected_stages(
        revision,
        mode
    )

    if not stages:

        error(
            "ruleset",
            "No applicable account stages"
        )

    for unresolved in (
        revision.metadata.unresolved_rules
    ):

        # Conservatively reject unresolved rules,
        # even if their stage applicability is unclear.

        error(
            unresolved.path,

            f"Unresolved rule: "
            f"{unresolved.description}"
        )

    for name, rules in stages:

        prefix = f"ruleset.{name}"

        drawdown = rules.drawdown

        if drawdown is not None:

            equity_required = (
                drawdown.breach_reference
                is BalanceReference.EQUITY

                or (
                    drawdown.type
                    is DrawdownType.TRAILING_INTRADAY

                    and drawdown.reference
                    is BalanceReference.EQUITY
                )
            )

            if (
                equity_required

                and not outcome.complete_equity_path
            ):

                warning(
                    f"{prefix}.drawdown",

                    "Intermediate equity breaches "
                    "may not be observable"
                )

        daily_loss = rules.daily_loss

        if (
            daily_loss is not None

            and daily_loss.reference
            is BalanceReference.EQUITY

            and not outcome.complete_equity_path
        ):

            warning(
                f"{prefix}.daily_loss",

                "Intermediate daily loss breaches "
                "may not be observable"
            )

        trading = rules.trading

        if trading is not None:

            has_contract_limits = (
                trading.max_mini_contracts
                is not None

                or trading.max_micro_contracts
                is not None
            )

            if (
                has_contract_limits

                and not outcome.actual_contract_sizing
            ):

                warning(
                    f"{prefix}.trading",

                    "Synthetic exposure does not "
                    "establish actual contract sizing"
                )

            if (
                not trading.allow_news

                and not outcome.verified_news_context
            ):

                warning(
                    f"{prefix}.trading.allow_news",

                    "News restrictions rely on "
                    "incomplete external context"
                )

        if name == "evaluation":

            warning(
                f"{prefix}.profit_target",

                "Passing is evaluated at completed "
                "flat-session boundaries"
            )

            if rules.maximum_calendar_days is not None:

                warning(
                    f"{prefix}.maximum_calendar_days",

                    "Expiration uses the baseline "
                    "purchase-based UTC convention"
                )

        if name in ("funded", "live"):

            warning(
                f"{prefix}.payout",

                "Payouts settle immediately "
                "and preserve the drawdown floor"
            )

        if name == "funded":

            warning(
                f"{prefix}.starting_balance",

                "Funded capital starts at "
                "the nominal account size"
            )

            transition = rules.live_transition

            if (
                mode is SimulationMode.FULL_LIFECYCLE

                and transition is not None

                and transition.transition_type
                is TransitionType.MANUAL_REVIEW
            ):

                error(
                    f"{prefix}.live_transition",

                    "Discretionary live review "
                    "has no outcome model"
                )

            if (
                mode is SimulationMode.FULL_LIFECYCLE

                and transition is not None
            ):

                warning(
                    f"{prefix}.live_transition",

                    "Unwithdrawn funded capital "
                    "is not transferred into live"
                )

        if rules.fees.recurring > 0:

            warning(
                f"{prefix}.fees.recurring",

                "Billing uses fixed elapsed-day "
                "intervals rather than calendar months"
            )

    if not outcome.exchange_calendar:

        warning(
            "simulation.calendar",

            "Synthetic weekday calendar is used"
        )

    if not outcome.actual_execution_costs:

        warning(
            "simulation.commissions",

            "Execution costs are synthetic"
        )

    return CapabilityReport(
        issues=tuple(issues)
    )

def require_capabilities(
    report: CapabilityReport,
    *,
    allow_approximations: bool = False
) -> None:

    if not report.supported:

        raise SimulationCapabilityError(
            str(report)
        )

    if (
        report.has_approximations

        and not allow_approximations
    ):

        raise SimulationCapabilityError(
            str(report)
        )

