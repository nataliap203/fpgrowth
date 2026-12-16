from fpgrowth_project.data import DB, MIN_SUPPORT
from fpgrowth_project.fptree import FPTree


def main():
    tree = FPTree(DB, MIN_SUPPORT)
    print(tree)


if __name__ == "__main__":
    main()
