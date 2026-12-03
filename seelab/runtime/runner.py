"""Thread: runs the flow graph repeatedly in the background and sends the results back to the UI through a signal.

Why: reading the camera and processing images can take tens of milliseconds each, and doing that on the UI thread would freeze the window (the old process had no execution mechanism at all).
Flow:
    start_run()  ->  thread loop: graph.run() -> pack a RunResult -> emit finished_frame -> sleep until the next 33 ms
    stop_run()   ->  ask the loop to end, wait, graph.close_all() to release the camera
    step()       ->  run once only (single-step debugging)
Speed: target_fps is an upper limit (default 30, 0 = unlimited, as fast as it can go); a video source reads one frame per run, so the playback speed of a video = the actual FPS.
    shortcut: playback is not synchronized to the video's own FPS; set target_fps to the video's FPS to play at normal speed.
"""
import time
from dataclasses import dataclass, field

from PyQt6.QtCore import QThread, pyqtSignal

from ..core.graph import Graph

DEFAULT_FPS = 30


@dataclass
class RunResult:
    outputs: dict            # {node id: [value of each output port]}
    infos: dict              # {node id: shallow copy of node.info}
    errors: dict             # {node id: error message}
    fps: float = 0.0
    ms: dict = field(default_factory=dict)       # {node id: time spent in this frame (milliseconds)}
    inputs: dict = field(default_factory=dict)   # {node id: [value received by each input port]}, used by the preview input and by box sampling


class GraphRunner(QThread):
    finished_frame = pyqtSignal(object)   # RunResult

    def __init__(self, graph: Graph, parent=None):
        super().__init__(parent)
        self.graph = graph
        self._keep_running = False
        self._once = False
        self.target_fps = DEFAULT_FPS      # 0 = unlimited; changing it while running takes effect at once

    def set_graph(self, graph: Graph):
        """Used when switching projects; must be called after the thread has stopped."""
        assert not self.isRunning()
        self.graph = graph

    def start_run(self, once: bool = False):
        if self.isRunning():
            return
        self._once, self._keep_running = once, True
        self.start()

    def step(self):
        self.start_run(once=True)

    def stop_run(self):
        """Stop and release resources. Called from the UI thread; it waits until the thread has really ended."""
        self._keep_running = False
        self.wait()
        self.graph.close_all()

    def run(self):
        last = None          # The first frame has no "previous" one to compare with, so FPS is recorded as 0
        while self._keep_running:
            t0 = time.perf_counter()
            outputs = self.graph.run()
            with self.graph.lock:
                infos = {nid: dict(n.info) for nid, n in self.graph.nodes.items()}
                errors = {nid: n.error for nid, n in self.graph.nodes.items()}
                ms, inputs = dict(self.graph.timings), dict(self.graph.last_inputs)
            # FPS is measured from the interval between frame start times; measuring completion time would be distorted by the load time of the first frame
            fps = 0.0 if last is None else 1 / max(t0 - last, 1e-6)
            self.finished_frame.emit(RunResult(outputs, infos, errors, fps, ms, inputs))
            last = t0
            if self._once:
                break
            fps_cap = self.target_fps
            if fps_cap > 0:
                time.sleep(max(0.0, 1 / fps_cap - (time.perf_counter() - t0)))
            else:
                time.sleep(0.001)          # Even when unlimited, yield briefly so the UI thread gets time to repaint
        self._keep_running = False
