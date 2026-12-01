from dataclasses import dataclass


@dataclass(frozen=True)
class FPTConfig:

    """
    Versioned research interpretation of
    Fair Price Theory.

    Distances are expressed in integer ticks.

    Defaults are provisional research parameters,
    not empirically optimized values.
    """

    continuation_minutes: int = 15

    minimum_fair_distance_ticks: int = 1

    stop_distance_ticks: int = 100

    target_distance_ticks: int = 152

    def __post_init__(self):

        for name, minimum in (
            ("continuation_minutes", 0),

            ("minimum_fair_distance_ticks", 1),

            ("stop_distance_ticks", 1),

            ("target_distance_ticks", 1)
        ):

            value = getattr(self, name)

            if type(value) is not int or value < minimum:

                raise ValueError(
                    f"{name} must be an integer "
                    f"greater than or equal to {minimum}"
                )

    @property
    def reward_risk(self) -> float:

        return (
            self.target_distance_ticks
            / self.stop_distance_ticks
        )