"""Flow graph data model (Graph).

Purpose: the single source of truth. Nodes, connections, execution order and saving all live here; the canvas (ui/canvas.py) is only a view of it.

Overall flow:
    add_node / connect  ->  change the structure (lock-protected, thread-safe)
    run()               ->  run every node once in topological order (that is, process one frame) and return {node id: [values of each output port]}
    to_dict / from_dict ->  save and load the project JSON

A connection = (source node, source output port, destination node, destination input port). Rules (checked by connect):
    no self-connection, no cycle, the port indexes must exist, the two types must be compatible (see node.compatible);
    an input port accepts only one connection and a new one replaces the old one.
"""
import json
import threading
import time

from .node import NODE_TYPES, Node, compatible
from .i18n import T

SCHEMA_VERSION = 2


class Graph:
    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.edges: list[tuple[str, int, str, int]] = []   # (source id, source output port, destination id, destination input port)
        self.lock = threading.RLock()
        self.last_inputs: dict[str, list] = {}   # The inputs every node received in the latest run, used by the preview and by sampling
        self.timings: dict[str, float] = {}      # Time each node took in the latest run (milliseconds)
        self.freeze_sources = False              # True: source nodes (those without input ports) stop reading new frames and reuse the last one, so a person can tune on the same image
        self._source_cache: dict[str, list] = {}  # The latest output of each source node, used while frozen

    # ---------- Structure editing ----------
    def new_id(self) -> str:
        """Produce an unused node id (node_1, node_2...)."""
        n = 1
        while f"node_{n}" in self.nodes:
            n += 1
        return f"node_{n}"

    def add_node(self, type_: str, node_id: str | None = None, params: dict | None = None,
                 pos: tuple = (0.0, 0.0)) -> Node:
        if type_ not in NODE_TYPES:
            raise KeyError(T("未知的節點類型：{0}", type_))
        with self.lock:
            nid = node_id or self.new_id()
            if nid in self.nodes:
                raise ValueError(T("節點 id 重複：{0}", nid))
            node = NODE_TYPES[type_](nid, params)
            node.pos = (float(pos[0]), float(pos[1]))
            self.nodes[nid] = node
            return node

    def remove_node(self, node_id: str):
        with self.lock:
            node = self.nodes.pop(node_id, None)
            if node:
                node.close()
            self.edges = [e for e in self.edges if node_id not in (e[0], e[2])]

    def connect(self, src: str, dst: str, port: int = 0, src_port: int = 0) -> bool:
        """Connect; returns True on success and False when a rule is violated (no exception, because users often drag a wrong connection by accident)."""
        with self.lock:
            if src == dst or src not in self.nodes or dst not in self.nodes:
                return False
            s, d = self.nodes[src], self.nodes[dst]
            if not (0 <= src_port < len(s.OUTPUTS) and 0 <= port < len(d.INPUTS)):
                return False
            if not compatible(s.OUTPUTS[src_port][1], d.INPUTS[port][1]):
                return False
            if self._reaches(dst, src):          # dst can already reach src, so connecting would create a cycle
                return False
            self.edges = [e for e in self.edges if not (e[2] == dst and e[3] == port)]
            self.edges.append((src, src_port, dst, port))
            return True

    def disconnect(self, src: str, src_port: int, dst: str, port: int):
        with self.lock:
            self.edges = [e for e in self.edges if e != (src, src_port, dst, port)]

    def _reaches(self, start: str, target: str) -> bool:
        """Whether target can be reached from start following the connection direction (depth-first)."""
        seen, stack = set(), [start]
        while stack:
            cur = stack.pop()
            if cur == target:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(e[2] for e in self.edges if e[0] == cur)
        return False

    # ---------- Execution ----------
    def topo_order(self) -> list[str]:
        """Kahn's algorithm gives the execution order; connect already rejects cycles, so the sort always completes."""
        indeg = {n: 0 for n in self.nodes}
        for e in self.edges:
            indeg[e[2]] += 1
        queue = [n for n, v in indeg.items() if v == 0]
        order = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for e in self.edges:
                if e[0] == cur:
                    indeg[e[2]] -= 1
                    if indeg[e[2]] == 0:
                        queue.append(e[2])
        return order

    def run(self) -> dict[str, list]:
        """Process one frame: run every node in topological order and return {node id: [value of each output port, None when absent]}.

        An error in one node does not stop the whole graph: it is written to node.error, all outputs of that node are None and downstream nodes are skipped for lack of input.
        So a half-tuned parameter (for example a temporarily invalid kernel size) never crashes the whole display.
        """
        with self.lock:
            incoming: dict[str, dict[int, tuple[str, int]]] = {n: {} for n in self.nodes}
            for s, sp, d, dp in self.edges:
                incoming[d][dp] = (s, sp)
            outputs: dict[str, list] = {}
            self.last_inputs, self.timings = {}, {}
            for nid in self.topo_order():
                node = self.nodes[nid]
                ins = []
                for i in range(len(node.INPUTS)):
                    src = incoming[nid].get(i)
                    ins.append(outputs[src[0]][src[1]] if src else None)
                self.last_inputs[nid] = ins
                none_out = [None] * len(node.OUTPUTS)
                is_source = not node.INPUTS
                if is_source and self.freeze_sources and nid in self._source_cache:
                    outputs[nid] = self._source_cache[nid]
                    continue
                if node.bypass:
                    outputs[nid] = self._passthrough(node, ins)
                    node.error = ""
                    continue
                if any(ins[i] is None for i in range(node.REQUIRED)):
                    outputs[nid] = none_out
                    node.error = ""          # A missing input is the upstream node's problem, not this node's error
                    continue
                t0 = time.perf_counter()
                try:
                    res = node.process(ins)
                    outs = [res] if len(node.OUTPUTS) == 1 else list(res)
                    if len(outs) != len(node.OUTPUTS):
                        raise RuntimeError(T("輸出數量應為 {0}，實際 {1}", len(node.OUTPUTS), len(outs)))
                    outputs[nid] = outs
                    node.error = ""
                    if is_source:
                        self._source_cache[nid] = outs
                except Exception as e:       # noqa: BLE001  a node may raise anything; show it to the user in one uniform way
                    outputs[nid] = none_out
                    node.error = f"{type(e).__name__}: {e}" + self._missing_pack_hint(e)
                self.timings[nid] = (time.perf_counter() - t0) * 1000
            return outputs

    @staticmethod
    def _missing_pack_hint(e: Exception) -> str:
        """Append a hint to a missing-package error saying which pack to install in the Extension Center, so the user knows what to do."""
        if isinstance(e, ModuleNotFoundError) and e.name:
            from ..plugins.catalog import hint_for_module
            h = hint_for_module(e.name)
            return T("（{0}）", h) if h else ""
        return ""

    @staticmethod
    def _passthrough(node, ins: list) -> list:
        """Output of a disabled node: every "image" output port gets the first input image (None if there is none), other types get None.
        shortcut: a node whose output type is not image (for example detection boxes) gives downstream nodes nothing when disabled; let the user choose a replacement value if that is ever needed.
        """
        img = next((v for (_, tp), v in zip(node.INPUTS, ins) if tp == "image" and v is not None), None)
        return [img if tp == "image" else None for _, tp in node.OUTPUTS]

    def close_all(self):
        """Release the resources and state of all nodes (called when running stops, so the camera light goes off and background models start over)."""
        with self.lock:
            self._source_cache.clear()
            for n in self.nodes.values():
                try:
                    n.close()
                except Exception:  # noqa: BLE001  one node failing to release its resource must not leave the camera or models of the others open
                    pass

    # ---------- Fragments (copy / paste, custom modules) ----------
    def fragment(self, ids) -> dict:
        """Take a set of nodes and the connections between them as a fragment that can be saved and pasted into any flow.
        Connections to nodes outside the fragment are not taken along (those sources do not exist where it is pasted).
        """
        ids = [i for i in ids if i in self.nodes]
        with self.lock:
            return {"nodes": [self.nodes[i].to_dict() for i in ids],
                    "edges": [{"src": s, "sport": sp, "dst": d, "dport": dp}
                              for s, sp, d, dp in self.edges if s in ids and d in ids]}

    def insert_fragment(self, frag: dict, dx: float = 0.0, dy: float = 0.0) -> list[str]:
        """Add a fragment to the flow: nodes get new ids (no clash with existing ones), positions are shifted by (dx, dy), parameters and the disabled state are copied, connections are rebuilt.
        Returns the list of new node ids; raises KeyError for an unknown node type in the fragment (for example the .py of a custom module has been deleted).
        """
        mapping: dict[str, str] = {}
        with self.lock:
            for n in frag["nodes"]:
                pos = n.get("pos", (0, 0))
                new = self.add_node(n["type"], None, json.loads(json.dumps(n.get("params") or {})),
                                    (pos[0] + dx, pos[1] + dy))
                new.bypass = bool(n.get("bypass", False))
                mapping[n["id"]] = new.id
            for e in frag.get("edges", []):
                if e["src"] in mapping and e["dst"] in mapping:
                    self.connect(mapping[e["src"]], mapping[e["dst"]], e["dport"], e["sport"])
        return list(mapping.values())

    # ---------- Save and load ----------
    def to_dict(self) -> dict:
        with self.lock:
            return {
                "version": SCHEMA_VERSION,
                "nodes": [n.to_dict() for n in self.nodes.values()],
                "edges": [{"src": s, "sport": sp, "dst": d, "dport": dp} for s, sp, d, dp in self.edges],
            }

    @classmethod
    def from_dict(cls, data: dict) -> "Graph":
        if data.get("version") != SCHEMA_VERSION:
            raise ValueError(T("不支援的專案版本：{0}", data.get('version')))
        g = cls()
        for n in data["nodes"]:
            g.add_node(n["type"], n["id"], n.get("params"), tuple(n.get("pos", (0, 0)))).bypass = bool(n.get("bypass", False))
        for e in data["edges"]:
            if not g.connect(e["src"], e["dst"], e["dport"], e["sport"]):
                raise ValueError(T("專案檔的連線不合法：{0}", e))
        return g

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Graph":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
