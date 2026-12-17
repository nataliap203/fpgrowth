"""Unit tests of the data module."""

import pytest

from fpgrowth_project.data import DB, MIN_SUPPORT, absolute_min_support, load_transactions


def test_paper_database_has_five_transactions_of_table_1():
    assert len(DB) == 5
    assert [len(trans) for trans in DB] == [8, 7, 5, 5, 8]
    assert MIN_SUPPORT == 3


def test_load_transactions_reads_one_transaction_per_line(tmp_path):
    path = tmp_path / "db.dat"
    path.write_text("1 2 3\n4 5\n6\n")

    assert load_transactions(path) == [[1, 2, 3], [4, 5], [6]]


def test_load_transactions_keeps_item_order_and_duplicates(tmp_path):
    path = tmp_path / "db.dat"
    path.write_text("3 1 2 1\n")

    assert load_transactions(path) == [[3, 1, 2, 1]]


def test_load_transactions_skips_empty_and_comment_lines(tmp_path):
    path = tmp_path / "db.dat"
    path.write_text("# comment\n%metadata\n@CONVERTED\n1 2\n\n   \n3\n")

    assert load_transactions(path) == [[1, 2], [3]]


def test_load_transactions_accepts_extra_spaces_and_missing_final_newline(tmp_path):
    path = tmp_path / "db.dat"
    path.write_text("  1   2 \n3")

    assert load_transactions(path) == [[1, 2], [3]]


def test_load_transactions_of_empty_file(tmp_path):
    path = tmp_path / "db.dat"
    path.write_text("")

    assert load_transactions(path) == []


def test_load_transactions_rejects_non_integer_items(tmp_path):
    path = tmp_path / "db.dat"
    path.write_text("1 a\n")

    with pytest.raises(ValueError):
        load_transactions(path)


@pytest.mark.parametrize(
    ("min_support_rel", "n_transactions", "expected"),
    [
        (0.6, 5, 3),  # Example 1: 3 of 5 transactions
        (0.5, 5, 3),  # rounded up: 2.5 -> 3
        (0.5, 4, 2),
        (1.0, 7, 7),
        (0.001, 10, 1),  # never below 1 for a non-empty database
        (0.07, 100, 7),  # 0.07 * 100 is 7.000000000000001 in floating point
        (0.29, 100, 29),  # 0.29 * 100 is 28.999999999999996 in floating point
        (0.3, 10, 3),
        (0.1, 3, 1),
        (1e-05, 100_000, 1),
    ],
)
def test_absolute_min_support_rounds_up(min_support_rel, n_transactions, expected):
    assert absolute_min_support(min_support_rel, n_transactions) == expected


@pytest.mark.parametrize("min_support_rel", [0, -0.1, 1.01])
def test_absolute_min_support_rejects_relative_support_outside_0_1(min_support_rel):
    with pytest.raises(ValueError):
        absolute_min_support(min_support_rel, 100)
