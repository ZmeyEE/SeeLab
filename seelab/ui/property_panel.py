"""Right-hand parameter panel: builds the controls automatically from the PARAMS declaration of the node.

The old version had a hand-written UI for every node; now nodes only declare parameters and this panel generates everything:
    int / camera -> QSpinBox (camera is a drop-down)  float -> QDoubleSpinBox  bool -> checkbox
    choice -> drop-down  range -> RangeSlider  path -> text box plus "Browse"  text -> text box  blob -> summary plus "Clear"
A control change -> node.set_param (which normalizes the value) -> if the normalized value differs from the input (for example an even kernel size), the control is set back to the normalized value.
The panel also shows the node's error message and analysis text (counts, hit rate) and feeds info["hist"] to the slider so it can draw a histogram.
"""
import os

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..core import appdata
from ..core.node import Node, title_of
from ..core.nodes.util import decode_blob
from ..core.params import is_enabled
from . import theme
from .range_slider import RangeSlider
from ..core.i18n import T


def list_cameras() -> list[tuple[int, str]]:
    """List cameras as (index, name). The name comes from Qt; the index is assumed to follow the same order as OpenCV.

    shortcut: the two orders agree on most Windows computers but this is not guaranteed; if the wrong camera is chosen, open each camera with OpenCV and compare.
    When no camera is found, indexes 0..2 are returned so the user can try them.
    """
    try:
        from PyQt6.QtMultimedia import QMediaDevices
        cams = [(i, c.description()) for i, c in enumerate(QMediaDevices.videoInputs())]
    except Exception:  # noqa: BLE001
        cams = []
    return cams or [(i, T("相機 {0}", i)) for i in range(3)]


def file_filter(node: Node, spec) -> str:
    """File type filter of the file dialog: a model parameter uses model extensions; a file source uses images and videos; anything else lists all files."""
    if spec.key == "model":
        return T("模型檔 (*.pt *.onnx *.task *.tflite *.safetensors *.pth *.bin);;所有檔案 (*)")
    if node.TYPE == "file":
        return (T("圖片與影片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.mp4 *.avi *.mov *.mkv *.webm *.m4v);;圖片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;影片 (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;所有檔案 (*)"))
    return T("所有檔案 (*)")


class PropertyPanel(QWidget):
    param_changed = pyqtSignal(object)   # Emitted when the user changes a parameter (node); the main window can update the preview from it
    bypass_changed = pyqtSignal(object)  # Emitted when the disable / enable checkbox changes (node); the canvas must redraw the node's look

    def __init__(self, parent=None):
        super().__init__(parent)
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._box: QWidget | None = None   # All controls of the current node live in this one container, which is replaced as a whole when the node changes
        self._lay = QVBoxLayout()
        self._node: Node | None = None
        self._sliders: dict[str, RangeSlider] = {}
        self.browse_buttons: dict[str, QPushButton] = {}      # The "Choose..." buttons of the current node (for tests and programmatic triggering)
        self._status = None
        self.show_node(None)

    def _clear(self):
        """Replace the whole container at once. Calling deleteLater on controls one by one leaves the old controls on screen until the event loop processes them."""
        if self._box is not None:
            self._box.hide()
            self._box.setParent(None)
            self._box.deleteLater()
        self._box = QWidget()
        self._lay = QVBoxLayout(self._box)
        self._outer.addWidget(self._box)
        self._sliders, self._status, self.browse_buttons = {}, None, {}
        self._ctrls: dict[str, list[QWidget]] = {}          # key -> widgets to grey out together (label + control)

    def show_node(self, node: Node | None):
        self._clear()
        self._node = node
        if node is None:
            hint = QLabel(T("在流程圖中點選一個節點，\n這裡就會出現它的參數。"))
            hint.setWordWrap(True)
            hint.setStyleSheet(f"color: {theme.MUTED};")
            self._lay.addWidget(hint)
            self._lay.addStretch()
            return
        title = QLabel(title_of(type(node)))
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 15px;")
        self._lay.addWidget(title)
        desc = QLabel(T(node.DESC) + (T("\n取樣：{0}", T(node.SAMPLE_HINT)) if node.SAMPLE else ""))
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {theme.MUTED}; font-weight: normal;")
        self._lay.addWidget(desc)
        off = QCheckBox(T("停用此節點（快捷鍵 B）"))
        off.setToolTip(T("略過這個節點，影像原樣傳給下游；用來比較有沒有這一步的差別"))
        off.setChecked(node.bypass)
        off.toggled.connect(lambda v: self._set_bypass(node, v))
        self._lay.addWidget(off)
        for spec in node.PARAMS:
            self._add_control(node, spec)
        self._apply_enabled(node)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._lay.addWidget(self._status)
        self._lay.addStretch()
        if node.PARAMS:
            reset = QPushButton(T("還原預設參數"))
            reset.setToolTip(T("把這個節點的所有參數改回預設值"))
            reset.clicked.connect(lambda: self._reset(node))
            self._lay.addWidget(reset)
        self.update_status(node.info, node.error)

    def _set_bypass(self, node: Node, value: bool):
        node.bypass = value
        self.bypass_changed.emit(node)

    def _reset(self, node: Node):
        for spec in node.PARAMS:
            node.set_param(spec.key, spec.default)
        self.refresh_params()
        self.param_changed.emit(node)

    # ---------- Building the controls ----------
    def _add_control(self, node: Node, spec):
        val = node.params[spec.key]
        k = spec.kind

        def commit(v, widget_setter=None):
            node.set_param(spec.key, v)
            fixed = node.params[spec.key]
            if widget_setter and fixed != v:      # The value was normalized (for example even -> odd); make the control show the value that actually applies
                widget_setter(fixed)
            self._apply_enabled(node)
            self.param_changed.emit(node)

        if k == "range":
            s = RangeSlider(T(spec.label), int(spec.max), wrap=spec.wrap, min_val=int(spec.min))
            s.set_range(*val)
            s.changed.connect(lambda lo, hi: commit([lo, hi]))
            self._sliders[spec.key] = s
            self._lay.addWidget(s)
            self._ctrls[spec.key] = [s]
            return

        if k == "bool":
            w = QCheckBox(T(spec.label))
            w.setChecked(val)
            w.toggled.connect(lambda v: commit(v))
            self._lay.addWidget(w)
            self._ctrls[spec.key] = [w]
            return

        if k == "blob":
            img = decode_blob(val)
            row = QHBoxLayout()
            row.addWidget(QLabel(T("{0}：", T(spec.label)) + (f"{img.shape[1]}x{img.shape[0]}" if img is not None else T("尚未儲存"))))
            btn = QPushButton(T("清除"))
            btn.clicked.connect(lambda: (commit(""), self.refresh_params()))
            row.addWidget(btn)
            self._lay.addLayout(row)
            return
        lbl = QLabel(T(spec.label))
        lbl.setWordWrap(True)
        self._lay.addWidget(lbl)
        if k == "int":
            w = QSpinBox(); w.setRange(int(spec.min), int(spec.max)); w.setSingleStep(int(spec.step))
            w.setValue(val)

            def setter(v, w=w):
                w.blockSignals(True); w.setValue(v); w.blockSignals(False)
            w.valueChanged.connect(lambda v: commit(v, setter))
        elif k == "float":
            w = QDoubleSpinBox(); w.setRange(spec.min, spec.max); w.setSingleStep(spec.step)
            w.setValue(val)
            w.valueChanged.connect(lambda v: commit(v))
        elif k == "choice":
            w = QComboBox()
            for c in spec.choices:                       # show the translated text but keep the raw value, which is what gets saved
                w.addItem(T(c), c)
            w.setCurrentIndex(max(w.findData(val), 0))
            w.currentIndexChanged.connect(lambda i, w=w: commit(w.itemData(i)))
        elif k == "camera":
            w = QComboBox()
            for idx, name in list_cameras():
                w.addItem(f"[{idx}] {name}", idx)
            i = w.findData(val)
            w.setCurrentIndex(max(i, 0))
            w.currentIndexChanged.connect(lambda i, w=w: commit(w.itemData(i)))
        elif k == "text":
            w = QLineEdit(val)
            w.editingFinished.connect(lambda w=w: commit(w.text()))
        elif k in ("path", "folder"):
            self._lay.addLayout(self._path_row(node, spec, val, commit))
            return
        else:
            raise ValueError(T("未支援的參數種類：{0}", k))
        self._lay.addWidget(w)
        self._ctrls[spec.key] = [lbl, w]

    def _apply_enabled(self, node: Node):
        """Grey out the controls whose enabled_if condition is false (for example manual exposure while auto exposure is on)."""
        for spec in node.PARAMS:
            on = is_enabled(spec, node.params)
            for w in self._ctrls.get(spec.key, ()):
                w.setEnabled(on)

    def _path_row(self, node: Node, spec, val: str, commit) -> QHBoxLayout:
        """File / folder field: shows the file name read-only (hover for the full path) plus a "Choose..." button that opens the native Windows dialog.
        No typed paths: people should not have to remember paths, and it avoids pasting a wrong one. A file can also be changed by dropping it onto the window (see drag and drop in the main window).
        """
        box = QHBoxLayout()
        edit = QLineEdit()
        edit.setReadOnly(True)
        edit.setPlaceholderText(T("尚未選擇"))
        btn = QPushButton(T("選擇資料夾…") if spec.kind == "folder" else T("選擇檔案…"))

        def show(path: str):
            edit.setText(os.path.basename(path.rstrip("/\\")) or path)
            edit.setToolTip(path)
            edit.setCursorPosition(0)

        def start_dir() -> str:
            cur = edit.toolTip()
            if cur:
                d = cur if spec.kind == "folder" else os.path.dirname(cur)
                if os.path.isdir(d):
                    return d
            if spec.key == "model" and os.path.isdir(appdata.model_dir()):
                return appdata.model_dir()
            last = appdata.get("last_dir")
            return last if last and os.path.isdir(last) else ""

        def browse():
            if spec.kind == "folder":
                f = QFileDialog.getExistingDirectory(self, T(spec.label), start_dir())
            else:
                f, _ = QFileDialog.getOpenFileName(self, T(spec.label), start_dir(), file_filter(node, spec))
            if f:
                f = os.path.normpath(f)
                appdata.set("last_dir", f if spec.kind == "folder" else os.path.dirname(f))
                show(f)
                commit(f)
        if val:
            show(val)
        btn.clicked.connect(browse)
        box.addWidget(edit, 1)
        box.addWidget(btn)
        self.browse_buttons[spec.key] = btn
        return box

    # ---------- Updates while running ----------
    def refresh_params(self):
        """After a node parameter is changed by the program (for example box sampling), bring the controls in sync."""
        if self._node is None:
            return
        n = self._node
        self.show_node(n)

    def update_status(self, info: dict, error: str, ms: float | None = None):
        """Updated every frame: error message (red), analysis text, time, histogram."""
        if self._status is None:
            return
        if error:
            self._status.setStyleSheet(f"color: {theme.ERROR};")
            self._status.setText(error)
        else:
            self._status.setStyleSheet(f"color: {theme.TEXT};")
            self._status.setText(info.get("text", "") + (T("\n耗時 {0:.1f} ms", ms) if ms is not None else ""))
        hist = info.get("hist")
        if hist:
            for key, s in self._sliders.items():
                s.set_histogram(hist.get(key))
