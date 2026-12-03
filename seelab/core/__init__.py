"""Core layer: flow graph, nodes, statistics. No Qt dependency, so it can be tested on its own without a window."""
from . import nodes  # noqa: F401  triggers node registration
from .graph import Graph
from .node import NODE_TYPES

__all__ = ["Graph", "NODE_TYPES"]
