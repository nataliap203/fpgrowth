"""FP-tree (Han, Pei, Yin, "Mining Frequent Patterns without Candidate Generation", SIGMOD 2000)."""

from collections import Counter
from collections.abc import Hashable, Iterator, Sequence


class FPNode:
    """Node of an item prefix subtree (Definition 1)."""

    def __init__(self, item_name: Hashable, parent: "FPNode | None", count: int = 1) -> None:
        self.item_name = item_name
        self.count = count
        self.node_link: FPNode | None = None
        self.parent = parent
        self.children: dict[Hashable, FPNode] = {}


class FPTree:
    def __init__(self, db: Sequence[tuple[Sequence[Hashable], int]], min_support: int) -> None:
        """Algorithm 1. db holds (transaction, count) pairs and is scanned twice."""
        # Step 1: scan DB once, collect the set of frequent items F and their supports.
        # Sort F in support descending order as L.
        supports: Counter[Hashable] = Counter()
        for trans, count in db:
            # dict.fromkeys drops duplicates and, unlike set, keeps the order (deterministic ties).
            for item in dict.fromkeys(trans):
                supports[item] += count
        frequent = [item for item, support in supports.items() if support >= min_support]
        frequent.sort(key=lambda item: supports[item], reverse=True)  # L
        order = {item: position for position, item in enumerate(frequent)}

        # Step 2: create the root labeled "null".
        self.root = FPNode(None, None)
        # Header table: item-name -> head of node-link.
        self.header_table: dict[Hashable, FPNode | None] = dict.fromkeys(frequent)

        # Select and sort the frequent items of each transaction according to the order of L.
        for trans, count in db:
            sorted_items = sorted({item for item in trans if item in order}, key=order.__getitem__)
            if sorted_items:
                self._insert_tree(sorted_items, count)

    def _insert_tree(self, items: list[Hashable], count: int) -> None:
        """insert_tree([p|P], T) from the root, with the tail recursion written as a loop."""
        node = self.root
        for p in items:
            child = node.children.get(p)
            if child is None:
                child = FPNode(p, node, 0)
                node.children[p] = child
                # Insert at the front of the node-link chain, in constant time.
                child.node_link = self.header_table[p]
                self.header_table[p] = child
            child.count += count
            node = child

    def _nodes(self, item: Hashable) -> Iterator[FPNode]:
        """Follow the node-links of item, starting from its head (Property 3.1)."""
        node = self.header_table[item]
        while node is not None:
            yield node
            node = node.node_link

    def item_support(self, item: Hashable) -> int:
        """Support of item in the tree (Algorithm 2, line 5)."""
        return sum(node.count for node in self._nodes(item))

    def is_single_path(self) -> bool:
        """Algorithm 2, line 1."""
        node = self.root
        while node.children:
            if len(node.children) > 1:
                return False
            node = next(iter(node.children.values()))
        return True

    def single_path(self) -> list[FPNode]:
        """Nodes of the single path P, without the root (Algorithm 2, line 2)."""
        path = []
        node = self.root
        while node.children:
            node = next(iter(node.children.values()))
            path.append(node)
        return path

    def prefix_paths(self, item: Hashable) -> list[tuple[list[Hashable], int]]:
        """Conditional pattern base of item (Property 3.2).

        Each transformed prefix path carries the count of the item's node,
        so FPTree(result, min_support) is the conditional FP-tree.
        """
        pattern_base = []
        for node in self._nodes(item):
            path = []
            parent = node.parent
            while parent is not None and parent is not self.root:
                path.append(parent.item_name)
                parent = parent.parent
            if path:
                path.reverse()
                pattern_base.append((path, node.count))
        return pattern_base

    def node_count(self) -> int:
        """Number of nodes, without the root (Lemma 2.2)."""
        return sum(1 for item in self.header_table for _ in self._nodes(item))
