"""Default example flow: source -> gray -> Canny edges.

Loaded at start-up when no project file is given, so the user has something to look at and tune right away;
afterwards they search or drag the techniques they want from the library on the left.
"""
from .graph import Graph


def default_graph(source_path: str = "") -> Graph:
    """With a non-empty source_path use a file source (for tests and demos), otherwise the camera."""
    g = Graph()
    if source_path:
        g.add_node("file", "src", {"path": source_path}, (20, 40))
    else:
        g.add_node("camera", "src", pos=(20, 40))
    g.add_node("cvtcolor", "gray", {"to": "gray"}, (260, 40))
    g.add_node("canny", "edge", pos=(500, 40))
    g.connect("src", "gray")
    g.connect("gray", "edge")
    return g
