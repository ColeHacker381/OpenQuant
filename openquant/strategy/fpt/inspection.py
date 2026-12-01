from dataclasses import dataclass

from ...execution import OpportunityResult
from .strategy import FPTDecision, intent_from_plan


@dataclass(frozen=True)
class InspectionRecord:

    decision: FPTDecision

    opportunity: OpportunityResult | None = None

    @property
    def setup(self):
        return self.decision.setup

    @property
    def plan(self):
        return self.decision.result.plan

    @property
    def trade(self):

        if self.opportunity is None:
            return None

        if self.opportunity.execution is None:
            return None

        return self.opportunity.execution.settled_trade

    @property
    def status(self):

        if not self.decision.result.accepted:
            return "plan_rejected"

        if self.opportunity is None:
            raise ValueError("Missing opportunity result")

        return self.opportunity.status.value

    @property
    def rejection(self):

        if not self.decision.result.accepted:
            return self.decision.result.rejection.value

        if self.opportunity.entry_rejection is not None:
            return self.opportunity.entry_rejection.value

        return None


def build_inspection_records(
    decisions,
    opportunities
) -> tuple[InspectionRecord, ...]:

    decisions = tuple(decisions)
    opportunities = tuple(opportunities)

    # One FPT decision per window and timestamp.
    # Inputs must belong to a single trading date.

    dates = {
        decision.setup.trading_date
        for decision in decisions
    }

    if len(dates) > 1:
        raise ValueError(
            "Inspection requires a single trading date"
        )

    results = {}

    for item in opportunities:

        opportunity = item.opportunity

        key = (
            opportunity.window,
            opportunity.submitted_at
        )

        if key in results:
            raise ValueError(
                "Duplicate opportunity result"
            )

        results[key] = item

    records = []
    seen = set()

    for decision in decisions:

        setup = decision.setup

        key = (
            setup.window,
            setup.timestamp
        )

        if key in seen:
            raise ValueError(
                "Duplicate FPT decision"
            )

        seen.add(key)

        if not decision.result.accepted:

            if key in results:
                raise ValueError(
                    "Rejected plan has an opportunity"
                )

            records.append(
                InspectionRecord(decision)
            )

            continue

        if key not in results:
            raise ValueError(
                f"Missing execution result: {key}"
            )

        item = results.pop(key)

        expected = intent_from_plan(
            decision.result.plan
        )

        opportunity = item.opportunity

        if (
            opportunity.direction != expected.direction

            or opportunity.stop_distance_ticks
            != expected.stop_distance_ticks

            or opportunity.target_distance_ticks
            != expected.target_distance_ticks

            or opportunity.anchored_target
            != expected.anchored_target
        ):
            raise ValueError(
                "Execution differs from recorded plan"
            )

        records.append(
            InspectionRecord(decision, item)
        )

    if results:
        raise ValueError(
            "Unmatched opportunity results"
        )

    return tuple(
        sorted(
            records,

            key=lambda record: record.setup.timestamp
        )
    )