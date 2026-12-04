"""Import all node modules so that @register adds the nodes to NODE_TYPES. Add a line here after adding a new node file.

Nodes that need extra packages (mediapipe, readers, tracking, skimage_nodes, hf_nodes) import those packages inside process,
so the modules can be imported even when the packages are not installed and an error appears only when that node is used.
"""
from . import (source, color, colorfilters, filters, edges, geometry, shapes, features, detect, motion, dnn, ops, output,  # noqa: F401
               mediapipe_nodes, readers, tracking, skimage_nodes, hf_nodes, collect)
from ..names_en import NAMES_EN            # noqa: E402
from ..node import NODE_TYPES              # noqa: E402

for _t, _cls in NODE_TYPES.items():        # English names of the built-in nodes are kept together in names_en.py
    if not _cls.TITLE_EN:
        _cls.TITLE_EN = NAMES_EN.get(_t, "")
