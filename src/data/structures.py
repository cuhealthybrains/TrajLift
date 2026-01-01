"""Core data structures for trajectory-on-graph modeling."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import json


@dataclass
class Trajectory:
    """A trajectory on the hierarchical graph.

    Attributes:
        id: Unique trajectory identifier
        items: List of node IDs (strings), length K
        deltas: List of time intervals (floats), length K-1
        label: Class label (int)
        split: Data split (train/val/test)
    """
    id: str
    items: List[str]
    deltas: List[float]
    label: int
    split: str = "train"

    def __post_init__(self):
        if len(self.deltas) != len(self.items) - 1:
            raise ValueError(
                f"deltas length ({len(self.deltas)}) must be items length - 1 "
                f"({len(self.items) - 1})"
            )

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "items": self.items,
            "deltas": self.deltas,
            "label": self.label,
            "split": self.split,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Trajectory":
        """Create from dictionary."""
        return cls(
            id=d["id"],
            items=d["items"],
            deltas=d["deltas"],
            label=d["label"],
            split=d.get("split", "train"),
        )

    def __len__(self) -> int:
        return len(self.items)


@dataclass
class HierarchicalGraph:
    """A hierarchical graph with multiple levels.

    Structure:
        Level 0 (Items): h1, h2, ..., k4 (leaf nodes)
        Level 1 (Categories): C1, C2, C3, C4
        Level 2 (Domains): D1, D2

    Attributes:
        nodes: Dict mapping level -> list of node IDs
        hierarchy: Dict mapping child -> parent
        edges: Dict mapping level -> list of [src, dst] pairs
    """
    nodes: Dict[str, List[str]]  # level_name -> [node_ids]
    hierarchy: Dict[str, str]     # child_id -> parent_id
    edges: Dict[str, List[List[str]]]  # level_name -> [[src, dst], ...]

    # Cached mappings (built on first access)
    _node_to_idx: Dict[str, int] = field(default_factory=dict, repr=False)
    _idx_to_node: Dict[int, str] = field(default_factory=dict, repr=False)
    _node_to_level: Dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._build_indices()

    def _build_indices(self):
        """Build node-to-index mappings."""
        idx = 0
        for level_idx, level_name in enumerate(["level_0", "level_1", "level_2"]):
            if level_name not in self.nodes:
                continue
            for node_id in self.nodes[level_name]:
                self._node_to_idx[node_id] = idx
                self._idx_to_node[idx] = node_id
                self._node_to_level[node_id] = level_idx
                idx += 1

    @property
    def num_nodes(self) -> int:
        """Total number of nodes across all levels."""
        return sum(len(nodes) for nodes in self.nodes.values())

    @property
    def num_items(self) -> int:
        """Number of item-level (level 0) nodes."""
        return len(self.nodes.get("level_0", []))

    @property
    def item_nodes(self) -> List[str]:
        """List of item-level node IDs."""
        return self.nodes.get("level_0", [])

    def get_level(self, node_id: str) -> int:
        """Get the level of a node (0=item, 1=category, 2=domain)."""
        return self._node_to_level.get(node_id, -1)

    def get_parent(self, node_id: str) -> Optional[str]:
        """Get the parent of a node in the hierarchy."""
        return self.hierarchy.get(node_id)

    def get_category(self, item_id: str) -> Optional[str]:
        """Get the category (level 1) of an item."""
        return self.hierarchy.get(item_id)

    def get_domain(self, node_id: str) -> Optional[str]:
        """Get the domain (level 2) of any node."""
        level = self.get_level(node_id)
        if level == 2:
            return node_id
        elif level == 1:
            return self.hierarchy.get(node_id)
        elif level == 0:
            category = self.get_category(node_id)
            return self.hierarchy.get(category) if category else None
        return None

    def get_children(self, parent_id: str) -> List[str]:
        """Get all children of a node."""
        return [child for child, parent in self.hierarchy.items()
                if parent == parent_id]

    def get_siblings(self, node_id: str) -> List[str]:
        """Get siblings of a node (same parent, excluding self)."""
        parent = self.get_parent(node_id)
        if parent is None:
            return []
        return [child for child in self.get_children(parent)
                if child != node_id]

    def get_category_items(self, category_id: str) -> List[str]:
        """Get all items belonging to a category."""
        return self.get_children(category_id)

    def are_same_category(self, item1: str, item2: str) -> bool:
        """Check if two items belong to the same category."""
        return self.get_category(item1) == self.get_category(item2)

    def are_same_domain(self, item1: str, item2: str) -> bool:
        """Check if two items belong to the same domain."""
        return self.get_domain(item1) == self.get_domain(item2)

    def encode_node(self, node_id: str) -> int:
        """Convert node ID to integer index."""
        return self._node_to_idx[node_id]

    def decode_node(self, idx: int) -> str:
        """Convert integer index to node ID."""
        return self._idx_to_node[idx]

    def encode_nodes(self, node_ids: List[str]) -> List[int]:
        """Convert list of node IDs to integer indices."""
        return [self.encode_node(n) for n in node_ids]

    def get_item_edges(self) -> List[Tuple[str, str]]:
        """Get edges at item level as list of (src, dst) tuples."""
        return [(e[0], e[1]) for e in self.edges.get("level_0", [])]

    def get_item_neighbors(self, item_id: str) -> Set[str]:
        """Get neighbors of an item in the item-level graph."""
        neighbors = set()
        for src, dst in self.get_item_edges():
            if src == item_id:
                neighbors.add(dst)
            elif dst == item_id:
                neighbors.add(src)
        return neighbors

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "nodes": self.nodes,
            "hierarchy": self.hierarchy,
            "edges": self.edges,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "HierarchicalGraph":
        """Create from dictionary."""
        return cls(
            nodes=d["nodes"],
            hierarchy=d["hierarchy"],
            edges=d["edges"],
        )

    def save(self, path: str):
        """Save to JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "HierarchicalGraph":
        """Load from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


def load_trajectories(jsonl_path: str) -> List[Trajectory]:
    """Load trajectories from JSONL file."""
    trajectories = []
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                trajectories.append(Trajectory.from_dict(json.loads(line)))
    return trajectories


def save_trajectories(trajectories: List[Trajectory], jsonl_path: str):
    """Save trajectories to JSONL file."""
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for traj in trajectories:
            f.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
