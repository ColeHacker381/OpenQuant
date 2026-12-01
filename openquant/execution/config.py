from dataclasses import dataclass
from .costs import ExecutionCosts

from ..market.instruments import (
    FuturesInstrument,
    NQ
)

from .enums import IntrabarPolicy


@dataclass(frozen=True)
class ExecutionConfig:

    market_instrument: FuturesInstrument = NQ

    execution_instrument: FuturesInstrument = NQ

    allow_price_proxy: bool = False

    intrabar_policy: IntrabarPolicy = (
        IntrabarPolicy.STOP_FIRST
    )

    costs: ExecutionCosts = ExecutionCosts()

    def __post_init__(self):

        for instrument in (
            self.market_instrument,
            self.execution_instrument
        ):

            if not isinstance(
                instrument,
                FuturesInstrument
            ):

                raise TypeError(
                    "Expected futures instrument"
                )

        if type(self.allow_price_proxy) is not bool:

            raise TypeError(
                "Invalid price proxy flag"
            )

        if not isinstance(
            self.intrabar_policy,
            IntrabarPolicy
        ):

            raise TypeError(
                "Invalid intrabar policy"
            )

        if (
            self.market_instrument.tick_size
            != self.execution_instrument.tick_size
        ):

            raise ValueError(
                "Market and execution tick sizes differ"
            )

        if (
            self.uses_price_proxy

            and not self.allow_price_proxy
        ):

            raise ValueError(
                "Cross-instrument execution requires "
                "explicit price proxy permission"
            )

        if not isinstance(self.costs, ExecutionCosts):

            raise TypeError(
                "Invalid execution cost configuration"
            )

    @property
    def uses_price_proxy(self) -> bool:

        return (
            self.market_instrument
            != self.execution_instrument
        )