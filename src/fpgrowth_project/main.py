"""Command line demo: mine frequent patterns of a FIMI/SPMF file with FP-growth."""

import argparse
import sys
from collections.abc import Hashable, Iterable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import TextIO, cast

from fpgrowth_project.data import absolute_min_support, load_transactions
from fpgrowth_project.fpgrowth import fp_growth
from fpgrowth_project.fptree import FPTree


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mine frequent patterns with FP-growth (Han, Pei, Yin, SIGMOD 2000).",
        epilog="Patterns are written in the SPMF format: 'item item ... #SUP: support'.",
    )
    parser.add_argument("input", type=Path, help="FIMI/SPMF file: one transaction per line, items separated by spaces")
    threshold = parser.add_mutually_exclusive_group(required=True)
    threshold.add_argument(
        "-s",
        "--min-support",
        type=int,
        metavar="N",
        help="absolute minimum support: number of transactions (at least 1)",
    )
    threshold.add_argument(
        "-p",
        "--min-support-percent",
        type=Fraction,
        metavar="P",
        help="relative minimum support in percent of transactions, in (0, 100], e.g. 2.5",
    )
    parser.add_argument("-o", "--output", type=Path, help="write the patterns to this file instead of stdout")
    return parser


def format_pattern(pattern: frozenset[Hashable], support: int) -> str:
    items = sorted(cast(frozenset[int], pattern))  # items of a FIMI/SPMF file are integers
    return f"{' '.join(map(str, items))} #SUP: {support}"


def write_patterns(patterns: Iterable[tuple[frozenset[Hashable], int]], file: TextIO) -> int:
    """Write the patterns one per line as they are generated. Return their number."""
    count = 0
    for pattern, support in patterns:
        file.write(format_pattern(pattern, support) + "\n")
        count += 1
    return count


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")
    try:
        transactions = load_transactions(args.input)
    except ValueError as error:
        parser.error(f"{args.input}: {error}")

    if args.min_support is not None:
        if args.min_support < 1:
            parser.error("--min-support must be at least 1")
        min_support = args.min_support
    else:
        if not 0 < args.min_support_percent <= 100:
            parser.error("--min-support-percent must be in (0, 100]")
        min_support = absolute_min_support(args.min_support_percent / 100, len(transactions))

    tree = FPTree([(trans, 1) for trans in transactions], min_support)
    patterns = fp_growth(tree, min_support)
    if args.output is None:
        count = write_patterns(patterns, sys.stdout)
    else:
        with open(args.output, "w") as file:
            count = write_patterns(patterns, file)

    print(f"transactions: {len(transactions)}, min support: {min_support}, patterns: {count}", file=sys.stderr)


if __name__ == "__main__":
    main()
