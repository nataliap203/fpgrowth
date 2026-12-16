"""FP-tree (Han, Pei, Yin, "Mining Frequent Patterns without Candidate Generation", SIGMOD 2000)."""

from collections import Counter
from collections.abc import Hashable, Iterator, Sequence


class FPNode:
    """Node of an item prefix subtree (Definition 1)."""

    def __init__(self, item_name: Hashable, parent: "FPNode | None") -> None:
        self.item_name = item_name
        self.count = 1
        self.node_link: FPNode | None = None
        self.parent = parent
        self.children: dict[Hashable, FPNode] = {}


class FPTree:
    def __init__(self, db: Sequence[Sequence[Hashable]], min_support: int) -> None:
        """Algorithm 1. Each transaction of db is a set of items."""
        # Step 1: scan DB once, collect the set of frequent items F and their supports.
        # Sort F in support descending order as L.
        supports = Counter(item for trans in db for item in trans)
        frequent = [item for item, support in supports.items() if support >= min_support]
        frequent.sort(key=lambda item: supports[item], reverse=True) # L
        order = {item: position for position, item in enumerate(frequent)}

        # Step 2: create the root labeled "null".
        self.root = FPNode(None, None)
        # Header table: item-name -> head of node-link.
        self.header_table: dict[Hashable, FPNode | None] = dict.fromkeys(frequent)

        # Select and sort the frequent items of each transaction according to the order of L.
        for trans in db:
            sorted_items = sorted((item for item in trans if item in order), key=order.__getitem__)
            if sorted_items:
                self._insert_tree(sorted_items, self.root)

    def _insert_tree(self, items: list[Hashable], node: FPNode) -> None:
        """insert_tree([p|P], T)."""
        p, rest = items[0], items[1:]
        child = node.children.get(p)
        if child is not None:
            child.count += 1
        else:
            child = FPNode(p, node)
            node.children[p] = child
            self._add_node_link(child)
        if rest:
            self._insert_tree(rest, child)

    def _add_node_link(self, new_node: FPNode) -> None:
        current = self.header_table[new_node.item_name]
        if current is None:
            self.header_table[new_node.item_name] = new_node
            return
        while current.node_link is not None:
            current = current.node_link
        current.node_link = new_node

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

    def prefix_paths(self, item: Hashable) -> list[list[Hashable]]:
        """Conditional pattern base of item (Property 3.2).

        Each transformed prefix path is repeated as many times as the count of the item's node,
        so the result is a transaction database and FPTree(result, min_support) is the conditional FP-tree.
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
                pattern_base.extend([path] * node.count)
        return pattern_base

    def node_count(self) -> int:
        """Number of nodes, without the root (Lemma 2.2)."""
        return sum(1 for item in self.header_table for _ in self._nodes(item))
