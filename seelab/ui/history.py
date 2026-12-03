"""History for undo / redo.

How: every time a "user action is finished", a JSON snapshot of the whole flow (parameters, positions, disabled state) is stored;
undo = go back to the previous snapshot. Snapshots are simpler and more reliable than recording the inverse of every action, and with a small node count the JSON is tiny.

    History(initial snapshot)
    commit(snapshot)   ignored when equal to the current snapshot (returns False); otherwise appended, and the redo branch is cleared
    undo() / redo()    return the snapshot to restore; None when there is nothing to go back to
Merging of continuous actions (dragging a slider changes a parameter dozens of times) is done by the caller with a timer: commit once after 0.5 s without input.
shortcut: whole snapshots, no diffs; switch to diffs only when the flow contains very large template images (blob parameters) and there are hundreds of snapshots.
"""


class History:
    def __init__(self, state: str, limit: int = 100):
        self._states = [state]
        self._i = 0
        self._limit = limit

    @property
    def current(self) -> str:
        return self._states[self._i]

    def commit(self, state: str) -> bool:
        if state == self.current:
            return False
        del self._states[self._i + 1:]            # A new action in the middle of the history: the undone branch is discarded
        self._states.append(state)
        if len(self._states) > self._limit:
            del self._states[0]
        self._i = len(self._states) - 1
        return True

    def can_undo(self) -> bool:
        return self._i > 0

    def can_redo(self) -> bool:
        return self._i < len(self._states) - 1

    def undo(self) -> str | None:
        if not self.can_undo():
            return None
        self._i -= 1
        return self.current

    def redo(self) -> str | None:
        if not self.can_redo():
            return None
        self._i += 1
        return self.current
