from fpgrowth_project.data import DB, MIN_SUPPORT
from fpgrowth_project.fpgrowth import fp_growth
from fpgrowth_project.fptree import FPTree


def main():
    tree = FPTree([(trans, 1) for trans in DB], MIN_SUPPORT)
    for pattern, support in fp_growth(tree, MIN_SUPPORT):
        print(set(pattern), support)


if __name__ == "__main__":
    main()
