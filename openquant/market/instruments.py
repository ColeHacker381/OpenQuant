from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction


def require_integer(value, name, minimum=None):
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")

    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


@dataclass(frozen=True)
class FuturesInstrument:
    symbol: str
    name: str
    exchange: str
    tick_size: Fraction
    tick_value_cents: int

    def __post_init__(self):
        for value in (self.symbol, self.name, self.exchange):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Invalid instrument identifier")

        if (
            not isinstance(self.tick_size, Fraction)
            or self.tick_size <= 0
        ):
            raise ValueError("Invalid tick size")

        require_integer(
            self.tick_value_cents,
            "Tick value",
            1
        )

    @property
    def point_value_cents(self) -> Fraction:
        return Fraction(
            self.tick_value_cents
        ) / self.tick_size

    def price_to_ticks(self, price) -> int:
        if type(price) not in (
            int, float, str, Decimal, Fraction
        ):
            raise ValueError("Invalid price")

        try:
            if isinstance(price, Fraction):
                value = price
            else:
                value = Fraction(Decimal(str(price)))

        except (
            ValueError,
            InvalidOperation,
            OverflowError
        ) as error:
            raise ValueError("Invalid price") from error

        ticks = value / self.tick_size

        if ticks.denominator != 1:
            raise ValueError(
                f"Price {price} is not aligned "
                f"to tick size {self.tick_size}"
            )

        return ticks.numerator

    def ticks_to_price(self, ticks: int) -> Fraction:
        require_integer(ticks, "Ticks")

        return ticks * self.tick_size

    def pnl_cents(
        self,
        movement_ticks: int,
        contracts: int = 1
    ) -> int:

        require_integer(
            movement_ticks,
            "Movement ticks"
        )

        require_integer(
            contracts,
            "Contracts",
            1
        )

        return (
            movement_ticks
            * contracts
            * self.tick_value_cents
        )


NQ = FuturesInstrument(
    symbol="NQ",
    name="E-mini Nasdaq-100",
    exchange="CME",
    tick_size=Fraction(1, 4),
    tick_value_cents=500
)

MNQ = FuturesInstrument(
    symbol="MNQ",
    name="Micro E-mini Nasdaq-100",
    exchange="CME",
    tick_size=Fraction(1, 4),
    tick_value_cents=50
)


def get_instrument(symbol: str) -> FuturesInstrument:
    if not isinstance(symbol, str):
        raise TypeError("Symbol must be a string")

    instruments = {
        "NQ": NQ,
        "MNQ": MNQ
    }

    try:
        return instruments[symbol.strip().upper()]
    except KeyError:
        raise ValueError(
            f"Unsupported instrument: {symbol}"
        ) from None