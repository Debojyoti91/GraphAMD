"""Timing boundaries for distinct external evaluation protocols."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OnlineTimings:
    """Measured generation and screening for an explicit attempt budget."""

    attempts: int
    distinct_qualified: int
    generation_seconds: float
    screening_seconds: float

    def __post_init__(self) -> None:
        if self.attempts <= 0 or not 0 <= self.distinct_qualified <= self.attempts:
            raise ValueError("Invalid attempt or qualified-product count")
        if self.generation_seconds <= 0 or self.screening_seconds < 0:
            raise ValueError("Invalid timing boundary")

    @property
    def generation_productivity(self) -> float:
        return 60 * self.distinct_qualified / self.generation_seconds

    @property
    def online_productivity(self) -> float:
        return (
            60
            * self.distinct_qualified
            / (self.generation_seconds + self.screening_seconds)
        )


@dataclass(frozen=True)
class ReinventProtocol:
    """Counts for independent adaptation and evaluation or one shared online budget."""

    adaptation_calls: int
    evaluation_calls: int

    @property
    def total_calls(self) -> int:
        return self.adaptation_calls + self.evaluation_calls

    @classmethod
    def equal_total(cls, calls: int) -> "ReinventProtocol":
        """Allocate four fifths of nominal calls to adaptation."""
        if calls <= 0 or calls % 5:
            raise ValueError("The archived split requires a positive multiple of five")
        return cls(calls * 4 // 5, calls // 5)
