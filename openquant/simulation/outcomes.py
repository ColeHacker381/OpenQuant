from dataclasses import dataclass
from fractions import Fraction
from random import Random
from typing import Protocol
from collections.abc import Iterator
from math import isfinite

@dataclass(frozen=True)
class TradeOpportunity:

    return_r: Fraction

    intratrade_path_r: tuple[Fraction, ...] = ()

    during_news: bool = False

    def __post_init__(self):

        if not isinstance(self.return_r, Fraction):

            raise TypeError(
                "Trade return must be a Fraction"
            )

        if not isinstance(
            self.intratrade_path_r,
            tuple
        ):

            raise TypeError(
                "Intratrade path must be a tuple"
            )

        if any(
            not isinstance(value, Fraction)

            for value in self.intratrade_path_r
        ):

            raise TypeError(
                "Intratrade values must be Fractions"
            )

        if type(self.during_news) is not bool:

            raise TypeError(
                "during_news must be boolean"
            )

def scale_return(
    risk_cents: int,
    return_r: Fraction
) -> int:

    if type(risk_cents) is not int or risk_cents < 0:

        raise ValueError(
            "Risk must be nonnegative integer cents"
        )

    if not isinstance(return_r, Fraction):

        raise TypeError(
            "Return must be a Fraction"
        )

    return (
        risk_cents
        * return_r.numerator
        // return_r.denominator
    )

class OutcomeSource(Protocol):

    def sessions(
        self,
        seed: int
    ) -> Iterator[tuple[TradeOpportunity, ...]]:

        ...

@dataclass(frozen=True)
class ReplayOutcomeSource:

    history: tuple[
        tuple[TradeOpportunity, ...], ...
    ]

    def sessions(
        self,
        seed: int
    ) -> Iterator[tuple[TradeOpportunity, ...]]:

        yield from self.history


@dataclass(frozen=True)
class BernoulliOutcomeSource:

    win_probability: float

    reward_risk: Fraction

    trades_per_session: int

    def __post_init__(self):

        if (
            type(self.win_probability)
            not in (int, float)

            or not isfinite(self.win_probability)

            or not 0 <= self.win_probability <= 1
        ):

            raise ValueError(
                "Invalid win probability"
            )

        if (
            not isinstance(
                self.reward_risk,
                Fraction
            )

            or self.reward_risk <= 0
        ):

            raise ValueError(
                "Reward/risk must be a positive Fraction"
            )

        if (
            type(self.trades_per_session) is not int

            or self.trades_per_session <= 0
        ):

            raise ValueError(
                "Invalid trades per session"
            )

    def sessions(
        self,
        seed: int
    ) -> Iterator[tuple[TradeOpportunity, ...]]:

        rng = Random(seed)

        winning_trade = TradeOpportunity(
            self.reward_risk
        )

        losing_trade = TradeOpportunity(
            Fraction(-1)
        )

        while True:

            yield tuple(
                winning_trade

                if rng.random()
                < self.win_probability

                else losing_trade

                for _ in range(
                    self.trades_per_session
                )
            )