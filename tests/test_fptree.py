"""Unit tests of FPTree, based on the running example of Han, Pei, Yin (SIGMOD 2000)."""

import sys

import pytest

from fpgrowth_project.fptree import FPNode, FPTree

MIN_SUPPORT = 3

# Table 1. Transactions are sets, so the order of rows and items does not change their meaning.
# It is chosen so that items of equal support are first seen in the order used by the paper: f, c, a, b, m, p.
DB = [
    list("fcabmlo"),  # TID 200
    list("facdgimp"),  # TID 100
    list("bfhjo"),  # TID 300
    list("bcksp"),  # TID 400
    list("afcelpmn"),  # TID 500
]


def weighted(db: list[list[str]]) -> list[tuple[list[str], int]]:
    return [(trans, 1) for trans in db]


@pytest.fixture
def tree() -> FPTree:
    return FPTree(weighted(DB), MIN_SUPPORT)


def as_dict(node: FPNode) -> dict:
    """Subtree below node as {(item-name, count): {...}}."""
    return {(child.item_name, child.count): as_dict(child) for child in node.children.values()}


def all_nodes(node: FPNode) -> list[FPNode]:
    return [found for child in node.children.values() for found in (child, *all_nodes(child))]


def node_link_chain(tree: FPTree, item: str) -> list[FPNode]:
    chain = []
    node = tree.header_table[item]
    while node is not None:
        chain.append(node)
        node = node.node_link
    return chain


def test_header_table_follows_the_list_of_frequent_items(tree):
    assert list(tree.header_table) == list("fcabmp")


def test_tree_matches_figure_1(tree):
    assert as_dict(tree.root) == {
        ("f", 4): {
            ("c", 3): {
                ("a", 3): {
                    ("m", 2): {("p", 2): {}},
                    ("b", 1): {("m", 1): {}},
                },
            },
            ("b", 1): {},
        },
        ("c", 1): {("b", 1): {("p", 1): {}}},
    }


def test_root_is_null(tree):
    assert tree.root.item_name is None
    assert tree.root.parent is None


def test_parent_links(tree):
    for node in [tree.root, *all_nodes(tree.root)]:
        for child in node.children.values():
            assert child.parent is node


def test_node_links_connect_all_nodes_of_an_item(tree):
    nodes = all_nodes(tree.root)
    for item in tree.header_table:
        chain = node_link_chain(tree, item)
        assert len(chain) == len(set(chain))
        assert set(chain) == {node for node in nodes if node.item_name == item}


@pytest.mark.parametrize(("item", "support"), [("f", 4), ("c", 4), ("a", 3), ("b", 3), ("m", 3), ("p", 3)])
def test_item_support(tree, item, support):
    assert tree.item_support(item) == support


@pytest.mark.parametrize(
    ("item", "pattern_base"),
    [
        ("p", {"fcam": 2, "cb": 1}),
        ("m", {"fca": 2, "fcab": 1}),
        ("b", {"fca": 1, "f": 1, "c": 1}),
        ("a", {"fc": 3}),
        ("c", {"f": 3}),
        ("f", {}),
    ],
)
def test_prefix_paths_match_table_2(tree, item, pattern_base):
    assert {"".join(path): count for path, count in tree.prefix_paths(item)} == pattern_base


def test_prefix_paths_do_not_change_the_tree(tree):
    before = as_dict(tree.root)
    for item in tree.header_table:
        tree.prefix_paths(item)
    assert as_dict(tree.root) == before


@pytest.mark.parametrize(
    ("item", "conditional_tree"),
    [
        ("p", {("c", 3): {}}),
        ("m", {("f", 3): {("c", 3): {("a", 3): {}}}}),
        ("b", {}),
        ("a", {("f", 3): {("c", 3): {}}}),
        ("c", {("f", 3): {}}),
        ("f", {}),
    ],
)
def test_conditional_trees_match_table_2(tree, item, conditional_tree):
    assert as_dict(FPTree(tree.prefix_paths(item), MIN_SUPPORT).root) == conditional_tree


def test_node_count(tree):
    assert tree.node_count() == 11
    assert tree.node_count() == len(all_nodes(tree.root))


def test_global_tree_is_not_a_single_path(tree):
    assert not tree.is_single_path()


def test_conditional_tree_of_m_is_a_single_path(tree):
    conditional = FPTree(tree.prefix_paths("m"), MIN_SUPPORT)

    assert conditional.is_single_path()
    assert [(node.item_name, node.count) for node in conditional.single_path()] == [("f", 3), ("c", 3), ("a", 3)]


def test_branch_below_the_root_child_is_not_a_single_path():
    assert not FPTree(weighted([["a", "b"], ["a", "c"]]), 1).is_single_path()


def test_duplicated_item_in_a_transaction_is_counted_once():
    tree = FPTree(weighted([["a", "a", "b"], ["a"]]), 2)

    assert list(tree.header_table) == ["a"]
    assert as_dict(tree.root) == {("a", 2): {}}


def test_transaction_count_is_added_to_the_nodes():
    tree = FPTree([(["a", "b"], 3), (["a"], 2)], 3)

    assert as_dict(tree.root) == {("a", 5): {("b", 3): {}}}


def test_item_with_support_equal_to_threshold_is_frequent():
    tree = FPTree(weighted([["a", "b"], ["a", "b"], ["a"]]), 2)

    assert list(tree.header_table) == ["a", "b"]


def test_infrequent_items_are_not_in_the_tree():
    tree = FPTree(weighted([["a", "x"], ["a", "y"]]), 2)

    assert list(tree.header_table) == ["a"]
    assert as_dict(tree.root) == {("a", 2): {}}


def test_items_are_inserted_in_descending_support_order():
    tree = FPTree(weighted([["b", "a"], ["a"]]), 1)

    assert as_dict(tree.root) == {("a", 2): {("b", 1): {}}}


def test_transaction_longer_than_the_recursion_limit():
    length = sys.getrecursionlimit() + 1000
    transaction = [str(number) for number in range(length)]

    tree = FPTree(weighted([transaction, transaction]), 2)

    assert tree.node_count() == length
    assert [node.count for node in tree.single_path()] == [2] * length


@pytest.mark.parametrize("db", [[], [[]], [["a"], ["b"]]])
def test_tree_without_frequent_items_is_empty(db):
    tree = FPTree(weighted(db), 2)

    assert tree.header_table == {}
    assert tree.root.children == {}
    assert tree.node_count() == 0
    assert tree.is_single_path()
    assert tree.single_path() == []
