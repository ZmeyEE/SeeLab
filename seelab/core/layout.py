"""One-click arrange: automatic layout of the flow graph (layered, left to right). No Qt dependency, so it can be tested on its own.

Method (a simplified Sugiyama layered layout):
    1. Layering: a node's column = the length of the longest path from a source to it, so data always flows left to right and no line goes backwards
    2. Ordering: nodes in a column are first ordered by their old vertical position (keeps the user's intent), then swept back and forth with the
       "barycenter method", moving each node near the average position of its neighbors to reduce crossings
    3. Positioning: x = column * (node width + column gap); each column is stacked top to bottom (real node heights plus a gap) and centered vertically against the tallest column
    4. Groups of unconnected nodes are laid out separately and stacked top to bottom with a gap between them
    After arranging, the top-left corner stays at the old top-left of those nodes, so the graph does not jump far away.
When only the nodes in `ids` are arranged (two or more selected on the canvas), only connections between those nodes are considered.
shortcut: the barycenter method is a heuristic and does not guarantee the fewest crossings; for hundreds of nodes or an optimal result use a graph layout package (for example Graphviz dot).
"""

NODE_W, HEAD_H, ROW_H, FOOT_H = 250, 38, 28, 22       # Same as the node size in ui/canvas.py (a test compares them); the canvas rescales both with the text size
X_GAP, Y_GAP, GROUP_GAP = 80, 40, 80


def set_metrics(node_w: int, head_h: int, row_h: int, foot_h: int, scale: float = 1.0) -> None:
    """Change the node size the layout assumes (the UI calls this when the user picks another text size, so arranged nodes still do not overlap)."""
    global NODE_W, HEAD_H, ROW_H, FOOT_H, X_GAP, Y_GAP, GROUP_GAP
    NODE_W, HEAD_H, ROW_H, FOOT_H = node_w, head_h, row_h, foot_h
    X_GAP, Y_GAP, GROUP_GAP = round(80 * scale), round(40 * scale), round(80 * scale)


def node_height(node) -> float:
    rows = max(len(node.INPUTS), len(node.OUTPUTS), 1)
    return HEAD_H + rows * ROW_H + FOOT_H


def _components(ids, edges):
    """Undirected connected components, ordered by their topmost node position (so the vertical order of the groups stays roughly as it was)."""
    adj = {i: set() for i in ids}
    for s, d in edges:
        adj[s].add(d)
        adj[d].add(s)
    seen, comps = set(), []
    for i in ids:
        if i in seen:
            continue
        stack, comp = [i], []
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - seen)
        comps.append(comp)
    return comps


def _layout_component(comp, edges, order_hint, height):
    """Lay out one connected group; returns {id: (relative x, relative y)} (top-left is 0,0) and the total height of the group."""
    preds = {i: [] for i in comp}
    succs = {i: [] for i in comp}
    for s, d in edges:
        if s in preds and d in preds:
            preds[d].append(s)
            succs[s].append(d)
    # 1. Layering: longest path (edges have no cycle, guaranteed by Graph.connect)
    layer: dict[str, int] = {}

    def depth(n):
        if n not in layer:
            layer[n] = 0 if not preds[n] else 1 + max(depth(p) for p in preds[n])
        return layer[n]
    for n in comp:
        depth(n)
    cols: dict[int, list[str]] = {}
    for n in sorted(comp, key=lambda i: order_hint[i]):
        cols.setdefault(layer[n], []).append(n)
    # 2. Barycenter method: sweep right (look at the previous column) then left (look at the next column), 4 rounds each
    for _ in range(4):
        for direction in (1, -1):
            keys = sorted(cols) if direction == 1 else sorted(cols, reverse=True)
            for c in keys:
                nb = preds if direction == 1 else succs
                pos = {n: i for k in cols for i, n in enumerate(cols[k])}
                def bary(n, nb=nb, pos=pos):
                    ns = nb[n]
                    return sum(pos[m] for m in ns) / len(ns) if ns else pos[n]
                cols[c] = sorted(cols[c], key=lambda n: (bary(n), pos[n]))
    # 3. Positioning
    heights = {c: sum(height[n] for n in cols[c]) + Y_GAP * (len(cols[c]) - 1) for c in cols}
    total = max(heights.values())
    out = {}
    for c in cols:
        y = (total - heights[c]) / 2
        for n in cols[c]:
            out[n] = (c * (NODE_W + X_GAP), y)
            y += height[n] + Y_GAP
    return out, total


def auto_layout(graph, ids=None) -> dict[str, tuple[float, float]]:
    """Return {node id: (x, y)} without modifying the graph. ids=None means the whole graph."""
    ids = [i for i in (ids if ids is not None else list(graph.nodes)) if i in graph.nodes]
    if not ids:
        return {}
    idset = set(ids)
    edges = [(s, d) for s, _sp, d, _dp in graph.edges if s in idset and d in idset]
    hint = {i: (graph.nodes[i].pos[1], graph.nodes[i].pos[0]) for i in ids}      # Look at the original vertical position first, then the horizontal one
    height = {i: node_height(graph.nodes[i]) for i in ids}
    ox = min(graph.nodes[i].pos[0] for i in ids)
    oy = min(graph.nodes[i].pos[1] for i in ids)
    comps = sorted(_components(ids, edges), key=lambda comp: min(hint[i] for i in comp))
    result, y0 = {}, 0.0
    for comp in comps:
        rel, total = _layout_component(comp, edges, hint, height)
        for n, (x, y) in rel.items():
            result[n] = (ox + x, oy + y0 + y)
        y0 += total + GROUP_GAP
    return result


def overlaps(graph) -> bool:
    """Whether any two nodes cover each other at the current node size. Flows saved when nodes were narrower (or examples written for them) can overlap
    after the node size grew; the window then arranges them once on loading."""
    boxes = [(n.pos[0], n.pos[1], n.pos[0] + NODE_W, n.pos[1] + node_height(n)) for n in graph.nodes.values()]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[0] < b[2] - 2 and b[0] < a[2] - 2 and a[1] < b[3] - 2 and b[1] < a[3] - 2:
                return True
    return False


def apply_layout(graph, ids=None) -> int:
    """Write the arranged positions back to the nodes; returns the number of nodes that moved."""
    new = auto_layout(graph, ids)
    moved = 0
    for nid, pos in new.items():
        if tuple(graph.nodes[nid].pos) != pos:
            moved += 1
        graph.nodes[nid].pos = pos
    return moved


# ---------- Align and distribute the selected nodes without covering any node ----------
def _box(n):
    return (n.pos[0], n.pos[1], n.pos[0] + NODE_W, n.pos[1] + node_height(n))


def _hit(a, b) -> bool:
    """Two boxes cover each other (2 px of touching is allowed)."""
    return a[0] < b[2] - 2 and b[0] < a[2] - 2 and a[1] < b[3] - 2 and b[1] < a[3] - 2


def clear_overlaps(graph, ids, axis: str) -> None:
    """Move the nodes in ids along axis ("x" = to the right, "y" = down) until none of them covers another node, selected or not.
    Nodes are placed in order along the axis and jump just past whatever blocks them, so their order stays and nodes that are not in ids never move.
    shortcut: a node only moves forward along the axis, so a crowded flow can push nodes far away; use arrange when that is not what you want."""
    k = 0 if axis == "x" else 1
    placed = [_box(n) for i, n in graph.nodes.items() if i not in ids]
    for i in sorted(ids, key=lambda i: graph.nodes[i].pos[k]):
        n = graph.nodes[i]
        for _ in range(1000):
            me = _box(n)
            hit = next((b for b in placed if _hit(me, b)), None)
            if hit is None:
                break
            n.pos = (hit[2] + X_GAP / 2, n.pos[1]) if k == 0 else (n.pos[0], hit[3] + Y_GAP)
        placed.append(_box(n))


def align_nodes(graph, ids, edge: str) -> None:
    """Line the nodes up on the top edge ("top") or the left edge ("left") of the highest / leftmost one, then slide them apart along the line
    (sideways for top, downwards for left) so they do not cover each other or a node that is not selected."""
    nodes = [graph.nodes[i] for i in ids]
    if edge == "top":
        y = min(n.pos[1] for n in nodes)
        for n in nodes:
            n.pos = (n.pos[0], y)
        clear_overlaps(graph, set(ids), "x")
    else:
        x = min(n.pos[0] for n in nodes)
        for n in nodes:
            n.pos = (x, n.pos[1])
        clear_overlaps(graph, set(ids), "y")


def distribute_nodes(graph, ids, axis: str) -> None:
    """Make the gaps between neighbouring nodes equal (the gap between their edges, not between their corners), between the leftmost / topmost
    edge and the rightmost / bottom-most edge of the selection. Where that span is too short for the nodes, the gap grows to a minimum of half a column
    gap (so nothing overlaps). Afterwards nodes are slid clear of any node that is not selected."""
    k = 0 if axis == "h" else 1
    nodes = sorted((graph.nodes[i] for i in ids), key=lambda n: n.pos[k])
    size = (lambda n: NODE_W) if k == 0 else node_height
    lo = nodes[0].pos[k]
    hi = max(n.pos[k] + size(n) for n in nodes)
    total = sum(size(n) for n in nodes)
    gap = max((hi - lo - total) / (len(nodes) - 1), (X_GAP if k == 0 else Y_GAP) / 2)
    cur = lo
    for n in nodes:
        n.pos = (cur, n.pos[1]) if k == 0 else (n.pos[0], cur)
        cur += size(n) + gap
    clear_overlaps(graph, set(ids), "x" if k == 0 else "y")

