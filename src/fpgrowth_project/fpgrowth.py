"""FP-growth (Han, Pei, Yin, "Mining Frequent Patterns without Candidate Generation", SIGMOD 2000)."""

from collections.abc import Hashable, Iterator
from itertools import combinations

from fpgrowth_project.fptree import FPTree


def fp_growth(
    tree: FPTree, min_support: int, alpha: frozenset[Hashable] = frozenset()
) -> Iterator[tuple[frozenset[Hashable], int]]:
    """Algorithm 2. Generate every frequent pattern as (pattern, support).

    The first call is FP-growth(FP-tree, null): fp_growth(tree, min_support).
    """
    if tree.is_single_path():  # line 1
        path = tree.single_path()
        for length in range(1, len(path) + 1):
            for beta in combinations(path, length):  # line 2
                pattern = alpha.union(node.item_name for node in beta)
                yield pattern, min(node.count for node in beta)  # line 3
    else:
        # line 4: from the bottom of the header table, as in Example 2
        for item in reversed(tree.header_table):
            beta = alpha | {item}
            yield beta, tree.item_support(item)  # line 5
            conditional_tree = FPTree(tree.prefix_paths(item), min_support)  # line 6
            if conditional_tree.root.children:  # line 7
                yield from fp_growth(conditional_tree, min_support, beta)  # line 8
