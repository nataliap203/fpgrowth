"""Unit tests of the command line interface."""

import pytest

from fpgrowth_project.data import DB
from fpgrowth_project.main import main

# 3 transactions: 1 2 3 / 1 2 / 1. With minimum support 2 the patterns are 1, 2 and 1 2.
SMALL_DB = "1 2 3\n1 2\n1\n"
SMALL_PATTERNS = {"1 #SUP: 3", "2 #SUP: 2", "1 2 #SUP: 2"}


@pytest.fixture
def small_file(tmp_path):
    path = tmp_path / "small.dat"
    path.write_text(SMALL_DB)
    return path


@pytest.fixture
def paper_file(tmp_path):
    """Table 1 with the items replaced by numbers."""
    numbers = {item: number for number, item in enumerate(sorted({i for trans in DB for i in trans}), start=1)}
    path = tmp_path / "paper.dat"
    path.write_text("".join(" ".join(str(numbers[item]) for item in trans) + "\n" for trans in DB))
    return path


def lines(text: str) -> set[str]:
    return set(text.splitlines())


def test_absolute_threshold_prints_patterns_to_stdout(small_file, capsys):
    main([str(small_file), "--min-support", "2"])

    captured = capsys.readouterr()
    assert lines(captured.out) == SMALL_PATTERNS
    assert "transactions: 3, min support: 2, patterns: 3" in captured.err


def test_percent_threshold_is_converted_to_absolute(small_file, capsys):
    main([str(small_file), "--min-support-percent", "60"])  # ceil(0.6 * 3) = 2

    captured = capsys.readouterr()
    assert lines(captured.out) == SMALL_PATTERNS
    assert "min support: 2," in captured.err


def test_percent_threshold_is_rounded_up(small_file, capsys):
    main([str(small_file), "-p", "66.7"])  # ceil(0.667 * 3) = 3

    assert "min support: 3," in capsys.readouterr().err


def test_percent_threshold_is_exact(tmp_path, capsys):
    path = tmp_path / "hundred.dat"
    path.write_text("1\n" * 100)

    main([str(path), "-p", "7"])  # 7 / 100 * 100 is 7.000000000000001 in floating point

    assert "min support: 7," in capsys.readouterr().err


def test_paper_example_gives_18_patterns(paper_file, capsys):
    main([str(paper_file), "-s", "3"])

    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 18
    assert "patterns: 18" in captured.err


def test_output_file_gets_the_patterns_and_stdout_stays_empty(small_file, tmp_path, capsys):
    output = tmp_path / "patterns.txt"

    main([str(small_file), "-s", "2", "-o", str(output)])

    captured = capsys.readouterr()
    assert captured.out == ""
    assert lines(output.read_text()) == SMALL_PATTERNS
    assert "patterns: 3" in captured.err


def test_no_frequent_patterns_gives_empty_output(small_file, capsys):
    main([str(small_file), "-s", "4"])

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "patterns: 0" in captured.err


@pytest.mark.parametrize(
    "arguments",
    [
        [],  # no input file
        ["{file}"],  # no threshold
        ["{file}", "-s", "2", "-p", "50"],  # both thresholds
        ["{file}", "-s", "0"],
        ["{file}", "-s", "-1"],
        ["{file}", "-s", "two"],
        ["{file}", "-p", "0"],
        ["{file}", "-p", "100.5"],
        ["{file}", "-p", "-5"],
        ["{file}", "-p", "abc"],
    ],
)
def test_invalid_arguments_exit_with_usage_error(small_file, arguments):
    with pytest.raises(SystemExit) as exit_info:
        main([argument.format(file=small_file) for argument in arguments])

    assert exit_info.value.code == 2


def test_missing_input_file_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        main([str(tmp_path / "missing.dat"), "-s", "2"])

    assert exit_info.value.code == 2


def test_file_with_non_integer_items_is_a_usage_error(tmp_path):
    path = tmp_path / "bad.dat"
    path.write_text("1 a\n")

    with pytest.raises(SystemExit) as exit_info:
        main([str(path), "-s", "1"])

    assert exit_info.value.code == 2
