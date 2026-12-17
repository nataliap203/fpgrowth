"""Parameters of the experiments."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

DATA_DIR = Path(__file__).parents[2] / "data"
RESULTS_DIR = DATA_DIR.parent / "results"

# E2: scalability in the number of transactions, E3: scalability in the number of items.
E2_DATASETS = ("retail", "T10I4D100K", "connect")
E3_DATASETS = ("retail", "mushrooms", "T10I4D100K")
# Sizes of the samples of E2 (percent of transactions) and E3 (percent of the distinct items, k).
SAMPLE_PERCENTS = tuple(range(10, 101, 10))

REPEATS = 3  # every measurement is repeated, the median is reported
TIMEOUT_SECONDS = 600  # limit of one run
SEED = 0  # seed of the random samples


def percent(value: str) -> Fraction:
    """Exact relative support from percent written as text: '0.3' -> 3/1000 (a float would not be exact)."""
    return Fraction(value) / 100


def percents(*values: str) -> tuple[Fraction, ...]:
    return tuple(percent(value) for value in values)


@dataclass(frozen=True)
class DatasetConfig:
    name: str  # the data file is DATA_DIR / f"{name}.txt"
    e1_thresholds: tuple[Fraction, ...]  # relative minimum supports of E1 (1 = 100%), descending
    fixed_threshold: Fraction | None = None  # relative minimum support of E2 and E3, None if not used there

    def __post_init__(self) -> None:
        thresholds = self.e1_thresholds if self.fixed_threshold is None else (*self.e1_thresholds, self.fixed_threshold)
        if not self.e1_thresholds:
            raise ValueError(f"{self.name}: no thresholds of E1")
        if any(not 0 < threshold <= 1 for threshold in thresholds):
            raise ValueError(f"{self.name}: thresholds must be in (0, 100%], got {thresholds}")
        if any(higher <= lower for higher, lower in pairwise(self.e1_thresholds)):
            raise ValueError(f"{self.name}: thresholds of E1 must be strictly descending, got {self.e1_thresholds}")

    @property
    def path(self) -> Path:
        return DATA_DIR / f"{self.name}.txt"


DATASETS: dict[str, DatasetConfig] = {
    dataset.name: dataset
    for dataset in (
        DatasetConfig(
            name="retail",
            e1_thresholds=percents("1", "0.5", "0.3", "0.2", "0.1"),
            fixed_threshold=percent("0.5"),
        ),
        DatasetConfig(
            name="T10I4D100K",
            e1_thresholds=percents("3", "1", "0.5", "0.2", "0.1"),
            fixed_threshold=percent("0.5"),
        ),
        DatasetConfig(
            name="mushrooms",
            e1_thresholds=percents("50", "40", "30", "25", "20"),
            fixed_threshold=percent("30"),
        ),
        DatasetConfig(
            name="chess",
            e1_thresholds=percents("95", "90", "85", "80", "75"),
        ),
        DatasetConfig(
            name="connect",
            e1_thresholds=percents("95", "90", "85", "80", "75"),
            fixed_threshold=percent("90"),
        ),
    )
}
