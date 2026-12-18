"""Experiments E1-E3 of the project plan (chapter 6.1).

E1: minimum support, E2: number of transactions, E3: number of items.

Every run is executed in a separate process with a time limit, because a running generator cannot be
interrupted safely in the same process. The time of a run is the total time of building the FP-tree and mining
the patterns (the patterns are only counted). Loading and sampling of the data, the conversion of the transactions to
(transaction, 1) pairs and the statistics of the tree are not included in it. The time limit of 10 minutes
applies to the whole process, including loading the data.

Results are appended to a CSV file row by row, so an interrupted script continues from the last saved row.
"""

import argparse
import csv
import json
import multiprocessing
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from fpgrowth_project.config import (
    DATASETS,
    E2_DATASETS,
    E3_DATASETS,
    REPEATS,
    RESULTS_DIR,
    SAMPLE_PERCENTS,
    SEED,
    TIMEOUT_SECONDS,
    DatasetConfig,
)
from fpgrowth_project.data import absolute_min_support, load_transactions
from fpgrowth_project.fpgrowth import fp_growth
from fpgrowth_project.fptree import FPTree

EXPERIMENTS = ("E1", "E2", "E3")

# parameter: E1 - minimum support in percent, E2 - percent of the transactions, E3 - percent of the items.
FIELDS = [
    "dataset",
    "experiment",
    "parameter",
    "repeat",
    "time_s",
    "n_transactions",
    "n_items",
    "min_support",
    "n_patterns",
    "pattern_lengths",  # "length:number of patterns" pairs joined by ";"
    "n_nodes",
    "frequent_occurrences",
    "compression",
    "status",  # ok, timeout or error
    "error",
]

Key = tuple[str, str, str]  # dataset, experiment, parameter


@dataclass(frozen=True)
class Task:
    """One configuration of an experiment (repeated REPEATS times)."""

    dataset: str
    experiment: str
    parameter: str
    path: Path
    min_support_rel: Fraction
    transactions_percent: int = 100
    items_percent: int = 100
    seed: int = SEED

    @property
    def key(self) -> Key:
        """Identifier of the configuration: (dataset, experiment, parameter). Repeats share it."""
        return self.dataset, self.experiment, self.parameter


def percent_label(relative: Fraction) -> str:
    """Label of a threshold for the CSV file.

    Args:
        relative: relative minimum support, e.g. Fraction(3, 1000).

    Returns:
        The same value in percent without a trailing ".0": "0.3", "95".
    """
    return format(float(relative * 100), "g")


def build_plan(
    datasets: dict[str, DatasetConfig] = DATASETS,
    experiments: Iterable[str] = EXPERIMENTS,
    names: Iterable[str] | None = None,
) -> list[Task]:
    """Plan of the experiments: one Task for every dataset, experiment and parameter value.

    Args:
        datasets: configuration of the datasets, by name.
        experiments: which of E1, E2, E3 to plan.
        names: only these datasets; None means all of them.

    Returns:
        The tasks in a fixed order (E1, then E2, then E3), without the repeats. E1 uses the thresholds of the
        dataset, E2 and E3 use its fixed threshold and the sample sizes of SAMPLE_PERCENTS. Datasets without a fixed
        threshold (chess) are only in E1.
    """
    selected = set(experiments)
    allowed = set(datasets) if names is None else set(names)
    tasks = []
    if "E1" in selected:
        for name, dataset in datasets.items():
            for threshold in dataset.e1_thresholds if name in allowed else ():
                tasks.append(Task(name, "E1", percent_label(threshold), dataset.path, threshold))
    for experiment, names_of_experiment in (("E2", E2_DATASETS), ("E3", E3_DATASETS)):
        if experiment not in selected:
            continue
        for name in names_of_experiment:
            dataset = datasets[name]
            if name not in allowed or dataset.fixed_threshold is None:
                continue
            for percent in SAMPLE_PERCENTS:
                sizes = {"transactions_percent": percent} if experiment == "E2" else {"items_percent": percent}
                tasks.append(Task(name, experiment, str(percent), dataset.path, dataset.fixed_threshold, **sizes))
    return tasks


def _check_percent(percent: int) -> None:
    """Raise ValueError unless 0 < percent <= 100 (a sample size in percent)."""
    if not 0 < percent <= 100:
        raise ValueError(f"sample size must be in (0, 100] percent, got {percent}")


def sample_transactions(transactions: list[list[int]], percent: int, seed: int) -> list[list[int]]:
    """Random sample of the transactions (E2).

    Args:
        transactions: the database.
        percent: size of the sample in percent of the transactions, in (0, 100]; 100 gives the whole database.
        seed: seed of the random generator, the same seed gives the same sample.

    Returns:
        The sampled transactions in their original order, at least one (or none for an empty database).

    Raises:
        ValueError: percent is not in (0, 100].
    """
    _check_percent(percent)
    if percent == 100:
        return transactions
    size = min(len(transactions), max(1, len(transactions) * percent // 100))
    indexes = sorted(random.Random(seed).sample(range(len(transactions)), size))
    return [transactions[index] for index in indexes]


def project_items(transactions: list[list[int]], percent: int, seed: int) -> list[list[int]]:
    """Transactions projected onto a random subset of the items (E3).

    Args:
        transactions: the database.
        percent: size k of the subset in percent of the distinct items, in (0, 100]; 100 gives the whole database.
        seed: seed of the random generator, the same seed gives the same subset.

    Returns:
        All the transactions, with only the chosen items left in each of them (their order is kept). Transactions
        that lose all items stay as empty ones, so the number of transactions does not change.

    Raises:
        ValueError: percent is not in (0, 100].
    """
    _check_percent(percent)
    if percent == 100:
        return transactions
    items = sorted({item for trans in transactions for item in trans})
    k = min(len(items), max(1, len(items) * percent // 100))
    chosen = set(random.Random(seed).sample(items, k))
    return [[item for item in trans if item in chosen] for trans in transactions]


def measure(task: Task) -> dict[str, Any]:
    """One run of a task: load the data, build the FP-tree and mine the patterns (patterns are only counted).

    Args:
        task: the configuration to measure.

    Returns:
        The values of the CSV columns: time_s (building the tree and mining, in seconds), n_transactions, n_items,
        min_support (absolute), n_patterns, pattern_lengths (e.g. "1:6;2:7"), n_nodes, frequent_occurrences and
        compression (frequent_occurrences / n_nodes, empty when the tree has no nodes). Loading, sampling and the
        statistics of the tree are not in the time.
    """
    transactions = load_transactions(task.path)
    transactions = sample_transactions(transactions, task.transactions_percent, task.seed)
    transactions = project_items(transactions, task.items_percent, task.seed)
    min_support = absolute_min_support(task.min_support_rel, len(transactions))
    db = [(trans, 1) for trans in transactions]
    lengths: Counter[int] = Counter()

    start = time.perf_counter()
    tree = FPTree(db, min_support)
    for pattern, _ in fp_growth(tree, min_support):
        lengths[len(pattern)] += 1
    elapsed = time.perf_counter() - start

    n_nodes = tree.node_count()
    occurrences = sum(tree.item_support(item) for item in tree.header_table)
    return {
        "time_s": elapsed,
        "n_transactions": len(transactions),
        "n_items": len({item for trans in transactions for item in trans}),
        "min_support": min_support,
        "n_patterns": sum(lengths.values()),
        "pattern_lengths": ";".join(f"{length}:{lengths[length]}" for length in sorted(lengths)),
        "n_nodes": n_nodes,
        "frequent_occurrences": occurrences,
        "compression": occurrences / n_nodes if n_nodes else "",
    }


def _child(target: Callable[[Any], dict[str, Any]], argument: Any, sender: Any) -> None:
    """Body of the child process: run target(argument) and send the outcome to the parent.

    Args:
        target: function to run.
        argument: its only argument.
        sender: the sending end of the pipe.

    Returns:
        Nothing. The message sent is {"status": "ok", ...result of target} or {"status": "error", "error": ...}.
    """
    try:
        message = {"status": "ok", **target(argument)}
    except Exception as error:  # noqa: BLE001 - any failure of a run is saved as status "error"
        message = {"status": "error", "error": f"{type(error).__name__}: {error}"}
    sender.send(message)
    sender.close()


def run_isolated(target: Callable[[Any], dict[str, Any]], argument: Any, timeout: float) -> dict[str, Any]:
    """Run target(argument) in a new process and wait for it at most timeout seconds.

    A running generator cannot be interrupted safely in the same process, so after the limit the whole process
    is killed.

    Args:
        target: function to run, it has to be importable (defined at the module level).
        argument: its only argument.
        timeout: time limit in seconds, including the start of the process.

    Returns:
        {"status": "ok", ...} with the result of target; {"status": "timeout", "error": ...} when the limit was
        exceeded; {"status": "error", "error": ...} when target raised an exception or the process died
        (e.g. killed for lack of memory).
    """
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(target, argument, sender))
    process.start()
    sender.close()
    message: dict[str, Any] | None = None
    timed_out = False
    try:
        if receiver.poll(timeout):
            with suppress(EOFError):  # the process died without sending a result
                message = receiver.recv()
        else:
            timed_out = True
    finally:
        if process.is_alive():
            process.kill()
        process.join()
        receiver.close()
    if timed_out:
        return {"status": "timeout", "error": f"no result after {timeout} s"}
    if message is None:
        return {"status": "error", "error": f"process ended without a result, exit code {process.exitcode}"}
    return message


def _repair(path: Path) -> None:
    """Drop an incomplete last line left by an interrupted write.

    Args:
        path: an existing file.

    Returns:
        Nothing. The file is cut after its last newline, if it does not end with one.
    """
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        path.write_bytes(content[: content.rfind(b"\n") + 1])


def read_results(path: Path) -> dict[tuple[Key, int], str]:
    """Read the results saved so far, to continue an interrupted run.

    Args:
        path: the CSV file; it does not have to exist.

    Returns:
        {(key, repeat): status} for every saved row, empty if there is no file. An incomplete last line is
        dropped from the file first.

    Raises:
        ValueError: the file has other columns than FIELDS.
    """
    if not path.is_file():
        return {}
    _repair(path)
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames and list(reader.fieldnames) != FIELDS:
            raise ValueError(f"{path}: unexpected columns {reader.fieldnames}")
        return {
            ((row["dataset"], row["experiment"], row["parameter"]), int(row["repeat"])): row["status"] for row in reader
        }


def run_plan(
    tasks: Sequence[Task],
    csv_path: Path,
    repeats: int = REPEATS,
    timeout: float = TIMEOUT_SECONDS,
    target: Callable[[Task], dict[str, Any]] = measure,
) -> None:
    """Run the missing repeats of the tasks and append every result to the CSV file at once.

    Repeats already saved in the file are skipped, so an interrupted run continues where it stopped. A run that is
    not ok (timeout, error) is saved and ends the repeats of its configuration, also in later runs of the script.

    Args:
        tasks: configurations to measure, from build_plan.
        csv_path: the results file; it and its directory are created if missing.
        repeats: how many times every configuration is measured.
        timeout: time limit of one run in seconds.
        target: function measuring a task in a separate process (only replaced in tests).

    Returns:
        Nothing. A progress line of every run is printed to stderr.
    """
    done = read_results(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.is_file() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, restval="")
        if is_new:
            writer.writeheader()
            file.flush()
        for number, task in enumerate(tasks, start=1):
            for repeat in range(1, repeats + 1):
                if (task.key, repeat) in done:
                    if done[task.key, repeat] != "ok":
                        break
                    continue
                result = run_isolated(target, task, timeout)
                dataset, experiment, parameter = task.key
                writer.writerow(
                    {"dataset": dataset, "experiment": experiment, "parameter": parameter, "repeat": repeat, **result}
                )
                file.flush()
                time_s = result.get("time_s")
                took = "" if time_s is None else f" {time_s:.3f} s"
                print(
                    f"[{number}/{len(tasks)}] {dataset} {experiment} {parameter} #{repeat}: {result['status']}{took}",
                    file=sys.stderr,
                    flush=True,
                )
                if result["status"] != "ok":
                    break


def _command(*arguments: str) -> str | None:
    """Run a system command.

    Args:
        arguments: the command and its arguments.

    Returns:
        Its output without surrounding whitespace, or None if the command is missing, fails or prints nothing.
    """
    try:
        output = subprocess.run(arguments, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return output or None


def _processor() -> str | None:
    """Name of the processor (sysctl on macOS, /proc/cpuinfo on Linux), or None if it cannot be found."""
    if sys.platform == "darwin":
        return _command("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor() or None
    if sys.platform.startswith("linux"):
        with suppress(OSError), open("/proc/cpuinfo") as file:
            for line in file:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _ram_bytes() -> int | None:
    """Size of the physical memory in bytes (sysctl on macOS, sysconf elsewhere), or None if unknown."""
    if sys.platform == "darwin":
        memory = _command("sysctl", "-n", "hw.memsize")
        return int(memory) if memory else None
    with suppress(ValueError, OSError, AttributeError):
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return None


def machine_info() -> dict[str, Any]:
    """Parameters of the machine the experiments run on.

    Returns:
        processor, cpu_count, ram_bytes, python (version), python_implementation, system and machine.
        processor and ram_bytes are None when they cannot be found.
    """
    return {
        "processor": _processor(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": _ram_bytes(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.platform(),
        "machine": platform.machine(),
    }


def save_machine_info(path: Path) -> None:
    """Save the parameters of the machine to a JSON file, once.

    Args:
        path: the file; its directory is created if missing.

    Returns:
        Nothing. An existing file is never overwritten; if it differs from this machine, a warning goes to stderr
        (the results then come from different machines).
    """
    info = machine_info()
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved != info:
            print(f"warning: {path} differs from this machine, the old file is kept: {saved}", file=sys.stderr)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    """Command line entry point: plan the experiments, save the machine parameters and run them.

    Args:
        argv: command line arguments; None means sys.argv. See --help.

    Returns:
        Nothing. The results are in results.csv and machine.json of the output directory. Invalid arguments
        end the program with exit code 2.
    """
    parser = argparse.ArgumentParser(description="Experiments E1-E3 of the FP-growth project.")
    parser.add_argument("-o", "--output-dir", type=Path, default=RESULTS_DIR, help="directory of results.csv")
    parser.add_argument("-e", "--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("-d", "--datasets", nargs="+", choices=list(DATASETS), help="only these datasets")
    parser.add_argument("-r", "--repeats", type=int, default=REPEATS, help="repeats of every measurement")
    parser.add_argument("-t", "--timeout", type=float, default=TIMEOUT_SECONDS, help="time limit of one run in seconds")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("--repeats must be at least 1 and --timeout positive")

    tasks = build_plan(DATASETS, args.experiments, args.datasets)
    save_machine_info(args.output_dir / "machine.json")
    run_plan(tasks, args.output_dir / "results.csv", args.repeats, args.timeout)


if __name__ == "__main__":
    main()
