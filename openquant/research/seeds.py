from dataclasses import dataclass


@dataclass(frozen=True)
class SeedPlan:

    base_seed: int = 42

    trial_count: int = 1000

    def __post_init__(self):

        if type(self.base_seed) is not int:

            raise TypeError(
                "Base seed must be an integer"
            )

        if self.base_seed < 0:

            raise ValueError(
                "Base seed must be nonnegative"
            )

        if type(self.trial_count) is not int:

            raise TypeError(
                "Trial count must be an integer"
            )

        if self.trial_count <= 0:

            raise ValueError(
                "Trial count must be positive"
            )

    def seed_for(
        self,
        index: int
    ) -> int:

        if type(index) is not int:

            raise TypeError(
                "Trial index must be an integer"
            )

        if not 0 <= index < self.trial_count:

            raise IndexError(
                "Trial index outside seed plan"
            )

        return self.base_seed + index

    def __iter__(self):

        return iter(
            range(
                self.base_seed,

                self.base_seed + self.trial_count
            )
        )

    def overlaps(
        self,
        other: "SeedPlan"
    ) -> bool:

        return (
            self.base_seed
            < other.base_seed + other.trial_count

            and other.base_seed
            < self.base_seed + self.trial_count
        )

    def next_plan(
        self,
        trial_count: int
    ) -> "SeedPlan":

        return SeedPlan(
            base_seed=(
                self.base_seed + self.trial_count
            ),

            trial_count=trial_count
        )