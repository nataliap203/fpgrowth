"""Comparison of FP-growth with mlxtend.frequent_patterns.fpgrowth.

Results are compared as {frozenset(pattern): absolute support}, not only by the number of patterns.
"""

import random
from collections.abc import Hashable, Sequence
from pathlib import Path

import pandas as pd
import pytest
from mlxtend.frequent_patterns import fpgrowth as mlxtend_fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from fpgrowth_project.data import absolute_min_support, load_transactions
from fpgrowth_project.fpgrowth import fp_growth
from fpgrowth_project.fptree import FPTree

DATA_DIR = Path(__file__).parent.parent / "data"

Patterns = dict[frozenset[Hashable], int]


def ours(transactions: Sequence[Sequence[Hashable]], min_support: int) -> Patterns:
    tree = FPTree([(trans, 1) for trans in transactions], min_support)
    return dict(fp_growth(tree, min_support))


def library(transactions: Sequence[Sequence[Hashable]], min_support: int) -> Patterns:
    """mlxtend takes a relative threshold and compares floats, so pass (min_support - 0.5) / n.

    ceil(((s - 0.5) / n) * n) is s, and count / n >= (s - 0.5) / n holds exactly when count >= s,
    with a margin far above rounding errors. Supports are converted back to counts.
    """
    n = len(transactions)
    encoder = TransactionEncoder()
    one_hot = encoder.fit(transactions).transform(transactions)
    frame = pd.DataFrame(one_hot, columns=encoder.columns_)
    result = mlxtend_fpgrowth(frame, min_support=(min_support - 0.5) / n, use_colnames=True)
    return {frozenset(items): round(support * n) for items, support in zip(result["itemsets"], result["support"])}


def assert_same_patterns(found: Patterns, expected: Patterns) -> None:
    missing = {pattern: support for pattern, support in expected.items() if pattern not in found}
    extra = {pattern: support for pattern, support in found.items() if pattern not in expected}
    different = {
        pattern: (found[pattern], expected[pattern])
        for pattern in found.keys() & expected.keys()
        if found[pattern] != expected[pattern]
    }
    assert not (missing or extra or different), (
        f"{len(found)} patterns found, {len(expected)} expected; "
        f"missing: {list(missing.items())[:5]}, extra: {list(extra.items())[:5]}, "
        f"different support (found, expected): {list(different.items())[:5]}"
    )


def load_dataset(name: str, sample_size: int | None) -> list[list[int]]:
    path = DATA_DIR / name
    if not path.is_file():
        pytest.skip(f"dataset not found: {path}")
    transactions = load_transactions(path)
    if sample_size is not None:
        # Fixed seed: the same sample in every run. The original order of transactions is kept.
        indexes = sorted(random.Random(0).sample(range(len(transactions)), sample_size))
        transactions = [transactions[index] for index in indexes]
    return transactions


# The one-hot frame of the whole retail (88 162 x 16 470) does not fit in memory, so the big sparse sets
# are compared on samples and at high thresholds.
DATASETS = [
    pytest.param("mushrooms.txt", None, 0.5, id="mushrooms-50%"),  # 163 patterns
    pytest.param("mushrooms.txt", None, 0.3, id="mushrooms-30%"),  # 2 587 patterns
    pytest.param("mushrooms.txt", None, 0.2, id="mushrooms-20%"),  # 53 337 patterns
    pytest.param("chess.txt", None, 0.9, id="chess-90%"),  # 622 patterns
    pytest.param("chess.txt", None, 0.8, id="chess-80%"),  # 8 227 patterns
    pytest.param("chess.txt", None, 0.7, id="chess-70%"),  # 48 731 patterns
    pytest.param("retail.txt", 5000, 0.02, id="retail-sample-2%"),  # 54 patterns
    pytest.param("retail.txt", 5000, 0.005, id="retail-sample-0.5%"),  # 619 patterns
    pytest.param("T10I4D100K.txt", 5000, 0.02, id="T10I4D100K-sample-2%"),  # 154 patterns
    pytest.param("T10I4D100K.txt", 5000, 0.005, id="T10I4D100K-sample-0.5%"),  # 1 466 patterns
]


@pytest.mark.parametrize(("name", "sample_size", "min_support_rel"), DATASETS)
def test_dataset_matches_mlxtend(name, sample_size, min_support_rel):
    transactions = load_dataset(name, sample_size)
    min_support = absolute_min_support(min_support_rel, len(transactions))

    found = ours(transactions, min_support)

    assert found, "the threshold is too high for this dataset, the comparison would be empty"
    assert_same_patterns(found, library(transactions, min_support))


def random_database(seed: int) -> tuple[list[list[int]], int]:
    rng = random.Random(seed)
    n_items = rng.randint(1, 12)
    n_transactions = rng.randint(1, 30)
    transactions = [rng.sample(range(n_items), rng.randint(0, n_items)) for _ in range(n_transactions)]
    transactions[0] = rng.sample(range(n_items), rng.randint(1, n_items))  # mlxtend needs at least one item
    return transactions, rng.randint(1, n_transactions)


@pytest.mark.parametrize("seed", range(300))
def test_random_small_database_matches_mlxtend(seed):
    transactions, min_support = random_database(seed)

    assert_same_patterns(ours(transactions, min_support), library(transactions, min_support))
