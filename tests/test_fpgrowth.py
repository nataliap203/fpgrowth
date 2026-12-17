"""Unit tests of FP-growth, based on the running example of Han, Pei, Yin (SIGMOD 2000)."""

import sys
from collections.abc import Hashable
from itertools import combinations, islice

import pytest

from fpgrowth_project.data import DB, MIN_SUPPORT
from fpgrowth_project.fpgrowth import fp_growth
from fpgrowth_project.fptree import FPTree


def patterns(**supports: int) -> dict[frozenset[str], int]:
    """patterns(cp=3) == {frozenset({"c", "p"}): 3}."""
    return {frozenset(items): support for items, support in supports.items()}


# All frequent patterns of Example 2, grouped by the suffix item.
EXAMPLE_2 = {
    "p": patterns(p=3, cp=3),
    "m": patterns(m=3, am=3, cm=3, fm=3, cam=3, fam=3, fcm=3, fcam=3),
    "b": patterns(b=3),
    "a": patterns(a=3, fa=3, ca=3, fca=3),
    "c": patterns(c=4, fc=3),
    "f": patterns(f=4),
}


def build(db: list[list[str]], min_support: int) -> FPTree:
    return FPTree([(trans, 1) for trans in db], min_support)


def mine(db: list[list[str]], min_support: int) -> list[tuple[frozenset[Hashable], int]]:
    return list(fp_growth(build(db, min_support), min_support))


def brute_force(db: list[list[str]], min_support: int) -> dict[frozenset[str], int]:
    """Frequent patterns found by counting every possible itemset."""
    items = sorted({item for trans in db for item in trans})
    result = {}
    for length in range(1, len(items) + 1):
        for candidate in combinations(items, length):
            support = sum(set(candidate) <= set(trans) for trans in db)
            if support >= min_support:
                result[frozenset(candidate)] = support
    return result


def test_paper_database_gives_all_patterns_of_example_2():
    expected = {pattern: support for group in EXAMPLE_2.values() for pattern, support in group.items()}

    assert dict(mine(DB, MIN_SUPPORT)) == expected


def test_paper_database_gives_exactly_18_patterns():
    found = mine(DB, MIN_SUPPORT)

    assert len(found) == 18
    assert len({pattern for pattern, _ in found}) == 18


def test_paper_database_longest_pattern_and_cp():
    found = dict(mine(DB, MIN_SUPPORT))

    assert found[frozenset("fcam")] == 3
    assert found[frozenset("cp")] == 3
    assert max(len(pattern) for pattern in found) == 4


@pytest.mark.parametrize("item", ["p", "m"])
def test_patterns_of_item_match_example_2(item):
    # Patterns with p include all those where p is the suffix; patterns with m exclude the ones with p.
    excluded = {"m": {"p"}, "p": set()}[item]
    found = {pattern: s for pattern, s in mine(DB, MIN_SUPPORT) if item in pattern and not excluded & pattern}

    assert found == EXAMPLE_2[item]


def test_no_pattern_is_generated_twice():
    found = [pattern for pattern, _ in mine(DB, MIN_SUPPORT)]

    assert len(found) == len(set(found))


def test_single_path_gives_all_combinations_with_minimum_support():
    # Lemma 3.2: single path a:3 -> b:2 -> c:1
    db = [["a", "b", "c"], ["a", "b"], ["a"]]
    assert build(db, 1).is_single_path()

    assert dict(mine(db, 1)) == patterns(a=3, b=2, c=1, ab=2, ac=1, bc=1, abc=1)


def test_alpha_is_added_to_every_pattern():
    tree = build([["a", "b"], ["a", "b"]], 2)

    found = dict(fp_growth(tree, 2, frozenset("x")))

    assert found == patterns(ax=2, bx=2, abx=2)


def test_mining_does_not_change_the_tree():
    tree = build(DB, MIN_SUPPORT)
    node_count = tree.node_count()
    supports = {item: tree.item_support(item) for item in tree.header_table}

    first = list(fp_growth(tree, MIN_SUPPORT))

    assert tree.node_count() == node_count
    assert {item: tree.item_support(item) for item in tree.header_table} == supports
    assert list(fp_growth(tree, MIN_SUPPORT)) == first


@pytest.mark.parametrize("min_support", [1, 2])
@pytest.mark.parametrize("db", [[], [[]], [[], []]], ids=["no transactions", "one empty", "two empty"])
def test_database_without_items_gives_no_patterns(db, min_support):
    assert mine(db, min_support) == []


def test_database_without_frequent_items_gives_no_patterns():
    assert mine([["a"], ["b"]], 2) == []


@pytest.mark.parametrize("min_support", [5, 6, 100])
def test_threshold_above_every_support_gives_no_patterns(min_support):
    # In the paper database the highest support is 4 (f and c).
    assert mine(DB, min_support) == []


def test_threshold_equal_to_the_highest_support_gives_only_those_items():
    assert dict(mine(DB, 4)) == patterns(f=4, c=4)


def test_repeated_items_in_a_transaction_are_counted_once():
    db = [["a", "a", "b"], ["a", "b", "b", "b"]]

    assert dict(mine(db, 2)) == patterns(a=2, b=2, ab=2)
    assert dict(mine(db, 3)) == {}


def test_repeated_items_give_the_same_patterns_as_a_database_without_them():
    with_repeats = [[item, item] + trans for trans in DB for item in trans[:1]]

    assert dict(mine(with_repeats, MIN_SUPPORT)) == dict(mine(DB, MIN_SUPPORT))


def test_very_long_transaction_with_few_frequent_items():
    unique_items = [f"x{number}" for number in range(sys.getrecursionlimit() + 1000)]
    db = [unique_items + ["a", "b"], ["a", "b"]]

    assert dict(mine(db, 2)) == patterns(a=2, b=2, ab=2)


def test_very_long_transaction_of_frequent_items():
    # A single path of this length has 2^length patterns, so only the first ones are taken.
    transaction = [f"x{number}" for number in range(sys.getrecursionlimit() + 1000)]
    tree = build([transaction, transaction], 2)

    first = list(islice(fp_growth(tree, 2), 10))

    assert len(first) == 10
    assert all(len(pattern) == 1 and support == 2 for pattern, support in first)
    assert len({pattern for pattern, _ in first}) == 10


@pytest.mark.parametrize("min_support", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize(
    "db",
    [
        DB,
        [["a", "b", "c"], ["a", "b", "d"], ["a", "c", "d"], ["b", "c", "d"], ["a", "b", "c", "d"]],
        [["a", "b"], ["c", "d"], ["a", "c"], ["b", "d"], ["a", "d"], ["b", "c"]],
        [["a", "b", "c"]] * 4 + [["d", "e"]] * 2,
    ],
    ids=["paper", "dense", "pairs", "repeated"],
)
def test_result_matches_brute_force(db, min_support):
    assert dict(mine(db, min_support)) == brute_force(db, min_support)
