"""Unit tests of the experiments."""

import csv
import json
import os
import platform
import time
from fractions import Fraction
from pathlib import Path

import pytest

from fpgrowth_project import config, experiments
from fpgrowth_project.config import DATASETS
from fpgrowth_project.experiments import (
    FIELDS,
    Task,
    build_plan,
    machine_info,
    main,
    measure,
    percent_label,
    project_items,
    read_results,
    run_isolated,
    run_plan,
    sample_transactions,
    save_machine_info,
)

# Table 1 as numbers: f=1 c=2 a=3 b=4 m=5 p=6 l=7 o=8 d=9 g=10 i=11 h=12 j=13 k=14 s=15 e=16 n=17.
# The rows and items are ordered so that items of equal support are first seen as f, c, a, b, m, p (Figure 1).
PAPER_FILE = "1 2 3 4 5 7 8\n1 3 2 9 10 11 5 6\n4 1 12 13 8\n4 2 14 15 6\n3 1 2 16 7 6 5 17\n"


# Targets of the runs in separate processes have to be importable, so they live at the module level.
def fake_measure(task: Task) -> dict:
    return {"time_s": 1.5, "n_transactions": 10, "n_patterns": 42}


def failing_measure(task: Task) -> dict:
    if task.parameter == "2":
        raise RuntimeError("boom")
    return fake_measure(task)


def returning(argument: int) -> dict:
    return {"value": argument}


def raising(argument: int) -> dict:
    raise ValueError("wrong value")


def sleeping(argument: int) -> dict:
    time.sleep(60)
    return {}


def crashing(argument: int) -> dict:
    os._exit(3)


def task(parameter: str = "1", **kwargs) -> Task:
    return Task("a", "E1", parameter, Path("a.txt"), Fraction(1, 2), **kwargs)


def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, rows: list[dict[str, str]], header: list[str] = FIELDS) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=header, restval="")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def paper_path(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text(PAPER_FILE)
    return path


# plan


def test_percent_label():
    assert percent_label(Fraction(3, 1000)) == "0.3"
    assert percent_label(Fraction(1, 100)) == "1"
    assert percent_label(Fraction(95, 100)) == "95"
    assert percent_label(Fraction(1, 1000)) == "0.1"


def test_plan_size_and_unique_keys():
    tasks = build_plan()

    assert len([t for t in tasks if t.experiment == "E1"]) == 25  # 5 datasets x 5 thresholds
    assert len([t for t in tasks if t.experiment == "E2"]) == 30  # 3 datasets x 10 sizes
    assert len([t for t in tasks if t.experiment == "E3"]) == 30  # 3 datasets x 10 sizes
    assert len({t.key for t in tasks}) == len(tasks)


def test_plan_e1_uses_all_datasets_and_their_thresholds():
    retail = [t for t in build_plan(experiments=["E1"]) if t.dataset == "retail"]

    assert [t.parameter for t in retail] == ["1", "0.5", "0.3", "0.2", "0.1"]
    assert [t.min_support_rel for t in retail] == list(DATASETS["retail"].e1_thresholds)
    assert {t.dataset for t in build_plan(experiments=["E1"])} == set(DATASETS)


def test_plan_e2_and_e3_use_the_fixed_threshold_and_the_datasets_of_the_plan():
    e2 = build_plan(experiments=["E2"])
    e3 = build_plan(experiments=["E3"])

    assert {t.dataset for t in e2} == {"retail", "T10I4D100K", "connect"}
    assert {t.dataset for t in e3} == {"retail", "mushrooms", "T10I4D100K"}
    assert all(t.min_support_rel == DATASETS[t.dataset].fixed_threshold for t in e2 + e3)
    assert [t.parameter for t in e2 if t.dataset == "connect"] == [str(p) for p in range(10, 101, 10)]
    assert all(t.transactions_percent == int(t.parameter) and t.items_percent == 100 for t in e2)
    assert all(t.items_percent == int(t.parameter) and t.transactions_percent == 100 for t in e3)


def test_chess_is_only_in_e1():
    assert {t.experiment for t in build_plan() if t.dataset == "chess"} == {"E1"}


def test_plan_can_be_limited_to_datasets_and_experiments():
    tasks = build_plan(experiments=["E1", "E3"], names=["mushrooms"])

    assert {(t.dataset, t.experiment) for t in tasks} == {("mushrooms", "E1"), ("mushrooms", "E3")}


def test_plan_paths_point_to_the_data_files():
    assert all(t.path == config.DATA_DIR / f"{t.dataset}.txt" for t in build_plan())


# samples


def test_sample_of_transactions_has_the_requested_size_and_order():
    transactions = [[number] for number in range(100)]

    sample = sample_transactions(transactions, 30, seed=0)

    assert len(sample) == 30
    assert sample == sorted(sample)  # the original order is kept
    assert all(trans in transactions for trans in sample)
    assert len({trans[0] for trans in sample}) == 30  # no repeats


def test_sample_of_transactions_is_the_same_for_the_same_seed():
    transactions = [[number] for number in range(100)]

    assert sample_transactions(transactions, 30, 0) == sample_transactions(transactions, 30, 0)
    assert sample_transactions(transactions, 30, 0) != sample_transactions(transactions, 30, 1)


def test_sample_of_all_transactions_is_the_database():
    transactions = [[1], [2]]

    assert sample_transactions(transactions, 100, 0) == transactions


def test_sample_has_at_least_one_transaction():
    assert len(sample_transactions([[1], [2], [3]], 10, 0)) == 1
    assert sample_transactions([], 10, 0) == []


@pytest.mark.parametrize("percent", [0, -10, 101, 1000])
@pytest.mark.parametrize("function", [sample_transactions, project_items])
def test_sample_size_outside_0_100_is_rejected(function, percent):
    with pytest.raises(ValueError, match="sample size"):
        function([[1, 2], [2, 3]], percent, 0)


@pytest.mark.parametrize("function", [sample_transactions, project_items])
def test_smallest_and_largest_sample_size_are_accepted(function):
    assert function([[1, 2], [2, 3]], 1, 0)
    assert function([[1, 2], [2, 3]], 100, 0)


def test_projection_keeps_all_transactions_and_only_chosen_items():
    transactions = [[1, 2, 3, 4], [3, 4, 5, 6], [7, 8, 9, 10], [1, 10]]

    projected = project_items(transactions, 50, seed=0)  # k = 5 of 10 items

    assert len(projected) == len(transactions)
    chosen = {item for trans in projected for item in trans}
    assert chosen <= set(range(1, 11))
    assert all(
        trans == [item for item in original if item in chosen] for trans, original in zip(projected, transactions)
    )


def test_projection_chooses_k_items_and_is_deterministic():
    transactions = [list(range(1, 21))]  # 20 distinct items

    projected = project_items(transactions, 30, seed=0)

    assert len(projected[0]) == 6
    assert projected == project_items(transactions, 30, seed=0)
    assert projected != project_items(transactions, 30, seed=1)


def test_projection_onto_all_items_is_the_database():
    transactions = [[1, 2], [2, 3]]

    assert project_items(transactions, 100, 0) == transactions


# measurement


def test_measure_paper_example(paper_path):
    result = measure(Task("paper", "E1", "60", paper_path, Fraction(3, 5)))

    assert result["n_transactions"] == 5
    assert result["n_items"] == 17
    assert result["min_support"] == 3
    assert result["n_patterns"] == 18
    assert result["pattern_lengths"] == "1:6;2:7;3:4;4:1"
    assert result["n_nodes"] == 11  # Figure 1
    assert result["frequent_occurrences"] == 20  # f:4 c:4 a:3 b:3 m:3 p:3
    assert result["compression"] == pytest.approx(20 / 11)
    assert isinstance(result["time_s"], float)
    assert result["time_s"] > 0


def test_measure_threshold_above_all_supports(paper_path):
    result = measure(Task("paper", "E1", "100", paper_path, Fraction(1)))

    assert result["n_patterns"] == 0
    assert result["pattern_lengths"] == ""
    assert result["n_nodes"] == 0
    assert result["compression"] == ""


def test_measure_e2_uses_a_sample_and_scales_the_threshold(paper_path):
    result = measure(Task("paper", "E2", "80", paper_path, Fraction(1, 2), transactions_percent=80))

    assert result["n_transactions"] == 4
    assert result["min_support"] == 2  # ceil(0.5 * 4)


def test_measure_e3_uses_a_subset_of_items(paper_path):
    result = measure(Task("paper", "E3", "40", paper_path, Fraction(1, 5), items_percent=40))

    assert result["n_transactions"] == 5
    assert result["n_items"] == 6  # 40% of 17 items


def test_measure_is_repeatable(paper_path):
    sample = Task("paper", "E2", "60", paper_path, Fraction(2, 5), transactions_percent=60)

    first, second = measure(sample), measure(sample)

    assert {k: v for k, v in first.items() if k != "time_s"} == {k: v for k, v in second.items() if k != "time_s"}


# separate processes


def test_isolated_run_returns_the_result():
    assert run_isolated(returning, 5, timeout=60) == {"status": "ok", "value": 5}


def test_isolated_run_reports_an_exception():
    result = run_isolated(raising, 5, timeout=60)

    assert result["status"] == "error"
    assert result["error"] == "ValueError: wrong value"


def test_isolated_run_is_stopped_after_the_timeout():
    start = time.perf_counter()

    result = run_isolated(sleeping, 5, timeout=1)

    assert result["status"] == "timeout"
    assert time.perf_counter() - start < 30


def test_isolated_run_reports_a_crashed_process():
    result = run_isolated(crashing, 5, timeout=60)

    assert result["status"] == "error"
    assert "exit code 3" in result["error"]


# results file


def test_results_are_saved_row_by_row(tmp_path):
    path = tmp_path / "out" / "results.csv"

    run_plan([task("1"), task("2")], path, repeats=2, timeout=60, target=fake_measure)

    rows = read_rows(path)
    assert [(row["dataset"], row["experiment"], row["parameter"], row["repeat"]) for row in rows] == [
        ("a", "E1", "1", "1"),
        ("a", "E1", "1", "2"),
        ("a", "E1", "2", "1"),
        ("a", "E1", "2", "2"),
    ]
    assert all(row["status"] == "ok" and row["n_patterns"] == "42" and row["time_s"] == "1.5" for row in rows)
    assert list(rows[0]) == FIELDS


def test_interrupted_run_continues_from_the_saved_rows(tmp_path):
    path = tmp_path / "results.csv"
    saved = {"dataset": "a", "experiment": "E1", "parameter": "1", "repeat": "1", "n_patterns": "7", "status": "ok"}
    write_rows(path, [saved])

    run_plan([task("1"), task("2")], path, repeats=2, timeout=60, target=fake_measure)

    rows = read_rows(path)
    assert len(rows) == 4
    assert rows[0] == {**dict.fromkeys(FIELDS, ""), **saved}  # the saved row is not measured again
    assert [row["n_patterns"] for row in rows] == ["7", "42", "42", "42"]


def test_finished_run_does_nothing_when_repeated(tmp_path):
    path = tmp_path / "results.csv"
    run_plan([task("1")], path, repeats=2, timeout=60, target=fake_measure)
    before = path.read_text()

    run_plan([task("1")], path, repeats=2, timeout=60, target=failing_measure)

    assert path.read_text() == before


def test_incomplete_last_line_is_dropped(tmp_path):
    path = tmp_path / "results.csv"
    write_rows(path, [{"dataset": "a", "experiment": "E1", "parameter": "1", "repeat": "1", "status": "ok"}])
    with open(path, "a") as file:
        file.write("a,E1,2,1,0.5,1")  # interrupted in the middle of a row

    run_plan([task("1"), task("2")], path, repeats=1, timeout=60, target=fake_measure)

    rows = read_rows(path)
    assert [(row["parameter"], row["repeat"]) for row in rows] == [("1", "1"), ("2", "1")]
    assert all(None not in row and None not in row.values() for row in rows)
    assert rows[1]["n_patterns"] == "42"


def test_failed_run_is_saved_and_ends_the_repeats_of_its_configuration(tmp_path):
    path = tmp_path / "results.csv"

    run_plan([task("1"), task("2"), task("3")], path, repeats=3, timeout=60, target=failing_measure)

    rows = read_rows(path)
    failed = [row for row in rows if row["parameter"] == "2"]
    assert len(failed) == 1
    assert failed[0]["status"] == "error"
    assert failed[0]["error"] == "RuntimeError: boom"
    assert failed[0]["time_s"] == ""
    assert len([row for row in rows if row["parameter"] == "3"]) == 3  # the next configuration is run


def test_timeout_is_saved_as_a_status(tmp_path):
    path = tmp_path / "results.csv"

    run_plan([task("1")], path, repeats=3, timeout=1, target=sleeping)  # ty: ignore[invalid-argument-type]

    rows = read_rows(path)
    assert [(row["status"], row["repeat"]) for row in rows] == [("timeout", "1")]
    assert read_results(path) == {(("a", "E1", "1"), 1): "timeout"}


def test_results_file_with_other_columns_is_rejected(tmp_path):
    path = tmp_path / "results.csv"
    write_rows(path, [], header=["a", "b"])

    with pytest.raises(ValueError, match="unexpected columns"):
        run_plan([task("1")], path, repeats=1, timeout=60, target=fake_measure)


def test_read_results_of_missing_file(tmp_path):
    assert read_results(tmp_path / "missing.csv") == {}


# machine


def test_machine_info():
    info = machine_info()

    assert info["python"] == platform.python_version()
    assert info["python_implementation"] == platform.python_implementation()
    assert info["system"] == platform.platform()
    assert info["cpu_count"] == os.cpu_count()
    assert set(info) == {"processor", "cpu_count", "ram_bytes", "python", "python_implementation", "system", "machine"}
    assert info["ram_bytes"] is None or info["ram_bytes"] > 0


def test_machine_info_is_saved_once(tmp_path, capsys):
    path = tmp_path / "out" / "machine.json"

    save_machine_info(path)
    assert json.loads(path.read_text()) == machine_info()

    path.write_text('{"processor": "other"}')
    save_machine_info(path)
    assert json.loads(path.read_text()) == {"processor": "other"}  # not overwritten
    assert "warning" in capsys.readouterr().err


# command line


def test_main_runs_the_experiments_and_saves_the_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)  # DatasetConfig.path is DATA_DIR / "<name>.txt"
    (tmp_path / "mushrooms.txt").write_text(PAPER_FILE)
    output = tmp_path / "results"

    main(["-o", str(output), "-e", "E1", "-d", "mushrooms", "-r", "1"])

    rows = read_rows(output / "results.csv")
    assert [row["parameter"] for row in rows] == ["50", "40", "30", "25", "20"]
    assert all(row["dataset"] == "mushrooms" and row["status"] == "ok" for row in rows)
    assert (output / "machine.json").is_file()
    assert experiments.DATASETS["mushrooms"].path == tmp_path / "mushrooms.txt"


@pytest.mark.parametrize("arguments", [["-r", "0"], ["-t", "0"], ["-t", "-5"], ["-e", "E4"], ["-d", "unknown"]])
def test_main_rejects_invalid_arguments(arguments):
    with pytest.raises(SystemExit) as exit_info:
        main(arguments)

    assert exit_info.value.code == 2
