"""Running example of Han, Pei, Yin (SIGMOD 2000): Table 1 and Example 1."""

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
