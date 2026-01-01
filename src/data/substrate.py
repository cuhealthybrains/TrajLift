"""Build the standard 2-4-16 hierarchical test graph.

Structure:
    Level 2 (Domain):     D1                    D2
                         /  \                  /  \
    Level 1 (Category): C1   C2              C3   C4
                       /|\   /|\            /|\   /|\
    Level 0 (Item):  h1-h4 i1-i4          j1-j4 k1-k4

- 2 Domains, 4 Categories, 16 Items
- Intra-category edges: fully connected within each category
- Inter-category edges: connect items across categories in the same domain
"""

from typing import List, Tuple
from .structures import HierarchicalGraph


def build_test_substrate(sparse_graph: bool = False) -> HierarchicalGraph:
    """Build the standard 2-4-16 hierarchical graph for synthetic experiments.

    Args:
        sparse_graph: If True, remove intra-category edges (items within same
            category are not connected). Default False for backward compatibility.
    """

    # Define nodes at each level
    nodes = {
        "level_0": [
            # Domain 1
            "h1", "h2", "h3", "h4",  # Category C1
            "i1", "i2", "i3", "i4",  # Category C2
            # Domain 2
            "j1", "j2", "j3", "j4",  # Category C3
            "k1", "k2", "k3", "k4",  # Category C4
        ],
        "level_1": ["C1", "C2", "C3", "C4"],
        "level_2": ["D1", "D2"],
    }

    # Define hierarchy (child -> parent)
    hierarchy = {
        # Items -> Categories
        "h1": "C1", "h2": "C1", "h3": "C1", "h4": "C1",
        "i1": "C2", "i2": "C2", "i3": "C2", "i4": "C2",
        "j1": "C3", "j2": "C3", "j3": "C3", "j4": "C3",
        "k1": "C4", "k2": "C4", "k3": "C4", "k4": "C4",
        # Categories -> Domains
        "C1": "D1", "C2": "D1",
        "C3": "D2", "C4": "D2",
    }

    # Build edges
    edges = {
        "level_0": _build_item_edges(nodes["level_0"], hierarchy, sparse_graph=sparse_graph),
        "level_1": _build_category_edges(),
        "level_2": [["D1", "D2"]],  # Single edge between domains
    }

    return HierarchicalGraph(nodes=nodes, hierarchy=hierarchy, edges=edges)


def _build_item_edges(
    items: List[str], hierarchy: dict, sparse_graph: bool = False
) -> List[List[str]]:
    """Build item-level edges.

    Rules:
    - Intra-category: fully connected (all pairs within category), unless sparse_graph=True
    - Inter-category (same domain): sparse connections between categories, unless sparse_graph=True

    Args:
        sparse_graph: If True, skip all item-level edges (both intra and inter category).
    """
    # If sparse_graph, return empty edges
    if sparse_graph:
        return []

    edges = []

    # Group items by category
    categories = {}
    for item in items:
        cat = hierarchy[item]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(item)

    # Intra-category edges (fully connected)
    for cat, cat_items in categories.items():
        for i, item1 in enumerate(cat_items):
            for item2 in cat_items[i + 1:]:
                edges.append([item1, item2])

    # Inter-category edges (within same domain)
    # Connect first item of each category to first item of sibling category
    domain_categories = {
        "D1": ["C1", "C2"],
        "D2": ["C3", "C4"],
    }

    for domain, cats in domain_categories.items():
        for i, cat1 in enumerate(cats):
            for cat2 in cats[i + 1:]:
                # Connect corresponding items across categories
                items1 = categories[cat1]
                items2 = categories[cat2]
                for idx in range(min(len(items1), len(items2))):
                    edges.append([items1[idx], items2[idx]])

    return edges


def _build_category_edges() -> List[List[str]]:
    """Build category-level edges.

    Categories in the same domain are connected.
    """
    return [
        ["C1", "C2"],  # Within D1
        ["C3", "C4"],  # Within D2
    ]


def build_dense_substrate(sparse_graph: bool = False) -> HierarchicalGraph:
    """Build a dense 4-16-64 hierarchical graph for synthetic experiments.

    Structure:
        Level 2 (Domain):     D1          D2          D3          D4
                             /|\\|       /|\\|       /|\\|       /|\\|
        Level 1 (Category): C1-C4      C5-C8      C9-C12     C13-C16
                            /|\\|       /|\\|       /|\\|       /|\\|
        Level 0 (Item):    a1-a4...   e1-e4...   i1-i4...   m1-m4...

    - 4 Domains, 16 Categories, 64 Items
    - 4 categories per domain
    - 4 items per category

    Args:
        sparse_graph: If True, remove intra-category edges (items within same
            category are not connected). Default False for backward compatibility.
    """
    # Item prefixes: a-p (16 letters for 16 categories)
    item_prefixes = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
                     'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p']

    # Build items for each category
    items_by_category = {}
    all_items = []
    for cat_idx, prefix in enumerate(item_prefixes):
        cat_name = f"C{cat_idx + 1}"
        cat_items = [f"{prefix}{i}" for i in range(1, 5)]  # 4 items per category
        items_by_category[cat_name] = cat_items
        all_items.extend(cat_items)

    # Define nodes at each level
    nodes = {
        "level_0": all_items,
        "level_1": [f"C{i}" for i in range(1, 17)],  # C1-C16
        "level_2": ["D1", "D2", "D3", "D4"],
    }

    # Define hierarchy (child -> parent)
    hierarchy = {}

    # Items -> Categories
    for cat_name, cat_items in items_by_category.items():
        for item in cat_items:
            hierarchy[item] = cat_name

    # Categories -> Domains (4 categories per domain)
    domain_categories = {
        "D1": ["C1", "C2", "C3", "C4"],
        "D2": ["C5", "C6", "C7", "C8"],
        "D3": ["C9", "C10", "C11", "C12"],
        "D4": ["C13", "C14", "C15", "C16"],
    }
    for domain, cats in domain_categories.items():
        for cat in cats:
            hierarchy[cat] = domain

    # Build edges
    edges = {
        "level_0": _build_dense_item_edges(items_by_category, domain_categories, sparse_graph=sparse_graph),
        "level_1": _build_dense_category_edges(domain_categories),
        "level_2": [["D1", "D2"], ["D2", "D3"], ["D3", "D4"]],  # Chain between domains
    }

    return HierarchicalGraph(nodes=nodes, hierarchy=hierarchy, edges=edges)


def _build_dense_item_edges(
    items_by_category: dict, domain_categories: dict, sparse_graph: bool = False
) -> List[List[str]]:
    """Build item-level edges for dense substrate.

    Rules:
    - Intra-category: fully connected (all pairs within category), unless sparse_graph=True
    - Inter-category (same domain): connect corresponding items across categories, unless sparse_graph=True

    Args:
        sparse_graph: If True, skip all item-level edges (both intra and inter category).
    """
    # If sparse_graph, return empty edges
    if sparse_graph:
        return []

    edges = []

    # Intra-category edges (fully connected)
    for cat_items in items_by_category.values():
        for i, item1 in enumerate(cat_items):
            for item2 in cat_items[i + 1:]:
                edges.append([item1, item2])

    # Inter-category edges (within same domain)
    for domain, cats in domain_categories.items():
        for i, cat1 in enumerate(cats):
            for cat2 in cats[i + 1:]:
                items1 = items_by_category[cat1]
                items2 = items_by_category[cat2]
                for idx in range(min(len(items1), len(items2))):
                    edges.append([items1[idx], items2[idx]])

    return edges


def _build_dense_category_edges(domain_categories: dict) -> List[List[str]]:
    """Build category-level edges for dense substrate.

    Categories in the same domain are connected in a chain.
    """
    edges = []
    for domain, cats in domain_categories.items():
        for i in range(len(cats) - 1):
            edges.append([cats[i], cats[i + 1]])
    return edges


def build_denser_substrate(sparse_graph: bool = False) -> HierarchicalGraph:
    """Build a denser 4-32-256 hierarchical graph for synthetic experiments.

    Structure:
        Level 2 (Domain):     D1          D2          D3          D4
                             /|\\|       /|\\|       /|\\|       /|\\|
        Level 1 (Category): C1-C8      C9-C16     C17-C24    C25-C32
                            /|\\|       /|\\|       /|\\|       /|\\|
        Level 0 (Item):    aa1-aa8... ai1-ai8... aq1-aq8... ay1-ay8...

    - 4 Domains, 32 Categories, 256 Items
    - 8 categories per domain
    - 8 items per category

    Args:
        sparse_graph: If True, remove intra-category edges (items within same
            category are not connected). Default False for backward compatibility.
    """
    # Item prefixes: two-letter combinations to avoid collision
    # Using aa, ab, ac, ... for 32 categories (a-z gives 26, so we use aa-az, ba-bf)
    item_prefixes = [
        'aa', 'ab', 'ac', 'ad', 'ae', 'af', 'ag', 'ah',  # D1: C1-C8
        'ai', 'aj', 'ak', 'al', 'am', 'an', 'ao', 'ap',  # D2: C9-C16
        'aq', 'ar', 'as', 'at', 'au', 'av', 'aw', 'ax',  # D3: C17-C24
        'ay', 'az', 'ba', 'bb', 'bc', 'bd', 'be', 'bf',  # D4: C25-C32
    ]

    # Build items for each category
    items_by_category = {}
    all_items = []
    for cat_idx, prefix in enumerate(item_prefixes):
        cat_name = f"C{cat_idx + 1}"
        cat_items = [f"{prefix}{i}" for i in range(1, 9)]  # 8 items per category
        items_by_category[cat_name] = cat_items
        all_items.extend(cat_items)

    # Define nodes at each level
    nodes = {
        "level_0": all_items,
        "level_1": [f"C{i}" for i in range(1, 33)],  # C1-C32
        "level_2": ["D1", "D2", "D3", "D4"],
    }

    # Define hierarchy (child -> parent)
    hierarchy = {}

    # Items -> Categories
    for cat_name, cat_items in items_by_category.items():
        for item in cat_items:
            hierarchy[item] = cat_name

    # Categories -> Domains (8 categories per domain)
    domain_categories = {
        "D1": [f"C{i}" for i in range(1, 9)],      # C1-C8
        "D2": [f"C{i}" for i in range(9, 17)],     # C9-C16
        "D3": [f"C{i}" for i in range(17, 25)],    # C17-C24
        "D4": [f"C{i}" for i in range(25, 33)],    # C25-C32
    }
    for domain, cats in domain_categories.items():
        for cat in cats:
            hierarchy[cat] = domain

    # Build edges
    edges = {
        "level_0": _build_dense_item_edges(items_by_category, domain_categories, sparse_graph=sparse_graph),
        "level_1": _build_dense_category_edges(domain_categories),
        "level_2": [["D1", "D2"], ["D2", "D3"], ["D3", "D4"]],  # Chain between domains
    }

    return HierarchicalGraph(nodes=nodes, hierarchy=hierarchy, edges=edges)


def get_category_items() -> dict:
    """Return mapping of category -> list of items."""
    return {
        "C1": ["h1", "h2", "h3", "h4"],
        "C2": ["i1", "i2", "i3", "i4"],
        "C3": ["j1", "j2", "j3", "j4"],
        "C4": ["k1", "k2", "k3", "k4"],
    }


def get_domain_categories() -> dict:
    """Return mapping of domain -> list of categories."""
    return {
        "D1": ["C1", "C2"],
        "D2": ["C3", "C4"],
    }


def get_all_items() -> List[str]:
    """Return list of all item IDs."""
    return [
        "h1", "h2", "h3", "h4",
        "i1", "i2", "i3", "i4",
        "j1", "j2", "j3", "j4",
        "k1", "k2", "k3", "k4",
    ]


def get_all_categories() -> List[str]:
    """Return list of all category IDs."""
    return ["C1", "C2", "C3", "C4"]


if __name__ == "__main__":
    # Quick test
    graph = build_test_substrate()
    print(f"Nodes: {graph.num_nodes} total, {graph.num_items} items")
    print(f"Item edges: {len(graph.edges['level_0'])}")
    print(f"Category edges: {len(graph.edges['level_1'])}")
    print(f"Domain edges: {len(graph.edges['level_2'])}")

    # Test hierarchy
    print(f"\nh1 -> {graph.get_category('h1')} -> {graph.get_domain('h1')}")
    print(f"k4 -> {graph.get_category('k4')} -> {graph.get_domain('k4')}")

    # Test neighbors
    print(f"\nNeighbors of h1: {graph.get_item_neighbors('h1')}")
    print(f"Siblings of h1: {graph.get_siblings('h1')}")
