"""Unit tests of the experiment configuration."""

from fractions import Fraction

import pytest

from fpgrowth_project.config import DATA_DIR, DATASETS, DatasetConfig, percent, percents

# Table of the experiments: dataset -> (thresholds of E1 in percent, fixed threshold of E2 and E3 in percent).
TABLE = {
    "retail": (["1", "0.5", "0.3", "0.2", "0.1"], "0.5"),
    "T10I4D100K": (["3", "1", "0.5", "0.2", "0.1"], "0.5"),
    "mushrooms": (["50", "40", "30", "25", "20"], "30"),
    "chess": (["95", "90", "85", "80", "75"], None),
    "connect": (["95", "90", "85", "80", "75"], "90"),
}


def test_datasets_of_the_table_in_order():
    assert list(DATASETS) == list(TABLE)


@pytest.mark.parametrize("name", TABLE)
def test_parameters_of_the_table(name):
    e1_percent, fixed_percent = TABLE[name]
    dataset = DATASETS[name]

    assert dataset.name == name
    assert dataset.e1_thresholds == tuple(Fraction(value) / 100 for value in e1_percent)
    assert dataset.fixed_threshold == (None if fixed_percent is None else Fraction(fixed_percent) / 100)


@pytest.mark.parametrize("name", TABLE)
def test_thresholds_of_e1_descend(name):
    thresholds = DATASETS[name].e1_thresholds

    assert list(thresholds) == sorted(thresholds, reverse=True)
    assert len(set(thresholds)) == len(thresholds)


@pytest.mark.parametrize("name", TABLE)
def test_data_file_exists(name):
    if not DATA_DIR.is_dir():
        pytest.skip("no data directory")

    assert DATASETS[name].path == DATA_DIR / f"{name}.txt"
    assert DATASETS[name].path.is_file()


def test_percent_is_exact():
    assert percent("0.3") == Fraction(3, 1000)
    assert percent("0.1") == Fraction(1, 1000)
    assert percent("100") == 1
    assert percents("1", "0.5") == (Fraction(1, 100), Fraction(1, 200))


@pytest.mark.parametrize(
    "arguments",
    [
        {"e1_thresholds": ()},
        {"e1_thresholds": percents("1", "2")},  # ascending
        {"e1_thresholds": percents("2", "2")},  # not strictly descending
        {"e1_thresholds": percents("101")},
        {"e1_thresholds": percents("0")},
        {"e1_thresholds": percents("-1")},
        {"e1_thresholds": percents("2", "1"), "fixed_threshold": percent("0")},
        {"e1_thresholds": percents("2", "1"), "fixed_threshold": percent("150")},
    ],
)
def test_invalid_parameters_are_rejected(arguments):
    with pytest.raises(ValueError):
        DatasetConfig(name="a", **arguments)
