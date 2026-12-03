from dataclasses import replace
from argparse import ArgumentParser

from openquant.simulation.policies import (
    FixedRiskPolicy,
    StageRiskPolicies
)

from openquant.strategy.fpt import (
    FPTConfig,

    EntryMode,

    DisplacementConfirmation,

    StructureMode,

    StructureConfirmation
)


def add_stage_risk_arguments(
    parser: ArgumentParser
):

    for stage in (
        "evaluation",
        "funded",
        "live"
    ):

        parser.add_argument(
            f"--{stage}-risk",

            type=int,

            default=None,

            help=(
                f"{stage.capitalize()} risk budget "
                "in dollars; defaults to --risk"
            )
        )


def build_stage_risk_policies(
    default_risk: int,
    *,
    evaluation: int | None = None,
    funded: int | None = None,
    live: int | None = None
) -> StageRiskPolicies:

    amounts = {
        "evaluation": evaluation,
        "funded": funded,
        "live": live
    }

    policies = {}

    for stage, amount in amounts.items():

        if amount is None:

            amount = default_risk

        if type(amount) is not int or amount < 1:

            raise ValueError(
                f"Invalid {stage} risk budget"
            )

        policies[stage] = FixedRiskPolicy(
            amount * 100
        )

    return StageRiskPolicies(**policies)

MARKET_INTEGER_ARGUMENTS = (
    "continuation_minutes",
    "target_ticks",
    "opening_min_body_ticks",
    "opening_large_body_ticks",
    "opening_multiplier",
    "displacement_body_ratio_bps",
    "displacement_min_body_ticks",
    "structure_lookback",
    "minimum_break_ticks"
)


def add_market_arguments(
    parser: ArgumentParser
):

    for name in MARKET_INTEGER_ARGUMENTS:

        parser.add_argument(
            "--" + name.replace("_", "-"),

            type=int,

            default=None
        )

    for name in (
        "opening_mode",
        "technical_continuation"
    ):

        parser.add_argument(
            "--" + name.replace("_", "-"),

            choices=("on", "off"),

            default=None
        )

    for name, enum_type in (
        ("entry_mode", EntryMode),

        (
            "displacement_confirmation",
            DisplacementConfirmation
        ),

        ("structure_mode", StructureMode),

        (
            "structure_confirmation",
            StructureConfirmation
        )
    ):

        parser.add_argument(
            "--" + name.replace("_", "-"),

            choices=tuple(
                member.value for member in enum_type
            ),

            default=None
        )


def apply_market_overrides(
    config: FPTConfig,
    args
) -> FPTConfig:

    def changes(mapping):

        result = {}

        for field, argument in mapping.items():

            value = getattr(
                args,
                argument,
                None
            )

            if value is not None:

                result[field] = value

        return result

    opening = changes({
        "minimum_body_ticks":
            "opening_min_body_ticks",

        "large_body_threshold_ticks":
            "opening_large_body_ticks",

        "large_body_multiplier":
            "opening_multiplier"
    })

    if args.opening_mode is not None:

        opening["enabled"] = (
            args.opening_mode == "on"
        )

    displacement = changes({
        "body_ratio_threshold_bps":
            "displacement_body_ratio_bps",

        "minimum_body_ticks":
            "displacement_min_body_ticks"
    })

    if args.displacement_confirmation is not None:

        displacement["confirmation"] = (
            DisplacementConfirmation(
                args.displacement_confirmation
            )
        )

    structure = changes({
        "lookback_bars":
            "structure_lookback",

        "minimum_break_ticks":
            "minimum_break_ticks"
    })

    if args.structure_mode is not None:

        structure["mode"] = StructureMode(
            args.structure_mode
        )

    if args.structure_confirmation is not None:

        structure["confirmation"] = (
            StructureConfirmation(
                args.structure_confirmation
            )
        )

    entry = {}

    if args.entry_mode is not None:

        entry["mode"] = EntryMode(
            args.entry_mode
        )

    if args.technical_continuation is not None:

        entry["allow_continuation_technical"] = (
            args.technical_continuation == "on"
        )

    return replace(
        config,

        **changes({
            "continuation_minutes":
                "continuation_minutes",

            "target_distance_ticks":
                "target_ticks"
        }),

        opening=replace(
            config.opening,
            **opening
        ),

        displacement=replace(
            config.displacement,
            **displacement
        ),

        structure=replace(
            config.structure,
            **structure
        ),

        entry=replace(
            config.entry,
            **entry
        )
    )