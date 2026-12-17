"""Transaction databases: the running example of Han, Pei, Yin (SIGMOD 2000) and FIMI/SPMF files."""

import math
from fractions import Fraction
from pathlib import Path

# Column "Items Bought" of Table 1, rows TID 100-500.
DB: list[list[str]] = [
    ["f", "a", "c", "d", "g", "i", "m", "p"],  # 100
    ["a", "b", "c", "f", "l", "m", "o"],  # 200
    ["b", "f", "h", "j", "o"],  # 300
    ["b", "c", "k", "s", "p"],  # 400
    ["a", "f", "c", "e", "l", "p", "m", "n"],  # 500
]

# Minimum support threshold of Example 1 (number of transactions).
MIN_SUPPORT = 3


def load_transactions(path: str | Path) -> list[list[int]]:
    """Read a FIMI/SPMF file: one transaction per line, items are integers separated by spaces.

    Empty lines and SPMF comment lines (starting with #, % or @) are skipped.
    """
    transactions = []
    with open(path) as file:
        for line in file:
            line = line.strip()
            if line and line[0] not in "#%@":
                transactions.append([int(item) for item in line.split()])
    return transactions


def absolute_min_support(min_support_rel: float | Fraction, n_transactions: int) -> int:
    """Absolute threshold from the relative one: ceil(min_support_rel * n_transactions)."""
    if not 0 < min_support_rel <= 1:
        raise ValueError(f"relative minimum support must be in (0, 1], got {min_support_rel}")
    # Fraction(str(x)) is the exact decimal value, so 0.07 * 100 is 7 and not 7.000000000000001.
    return math.ceil(Fraction(str(min_support_rel)) * n_transactions)
