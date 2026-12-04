"""Sampling toolbar: the tools for marking the target in the preview. Shown above the preview while the "Sample" button is on.

    Box               drag a rectangle; applied at once (the original quick way)
    Brush / Eraser    paint the target (right button erases); brush size slider
    Lasso / Polygon   draw the outline of the target freehand / corner by corner (double-click closes)
    Magic wand        click: everything of similar color around the click (tolerance slider); right click removes
    Auto segment      drag a box around the object: GrabCut finds its outline (paint a few strokes first to keep parts)
    Undo / Clear      take back the last stroke / start over
    Confirm           take the painted target (Enter); "Analyze" asks the advisor (core/advisor.py) which technique suits it

The bar holds no logic: it sets the tool on the PreviewView and relays its buttons (the painting itself is in ui/preview.py and core/sampling.py).
"""
from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QSlider, QToolButton, QVBoxLayout, QWidget

from ..core.i18n import T
from . import node_icons, theme


# Icons of the tools, in the glyph language of node_icons.py (24 x 24 grid)
TOOL_GLYPHS = {
    "box": [("r", 4, 5, 16, 14), ("R", 3, 4, 3, 3), ("R", 18, 4, 3, 3), ("R", 3, 17, 3, 3), ("R", 18, 17, 3, 3)],
    "brush": [("p", 4, 20, 5, 15, 17, 3, 21, 7, 9, 19, 4, 20), ("l", 14, 6, 18, 10)],
    "eraser": [("p", 3, 15, 12, 6, 20, 14, 14, 20, 8, 20, 3, 15), ("l", 8, 11, 16, 19)],
    "lasso": [("p", 6, 15, 4, 11, 7, 6, 13, 4, 19, 7, 20, 12, 16, 16, 10, 16), ("p", 10, 16, 8, 19, 9, 21)],
    "polygon": [("p", 5, 17, 6, 7, 14, 4, 20, 11, 15, 19, 5, 17), ("C", 5, 17, 1.8), ("C", 6, 7, 1.8), ("C", 14, 4, 1.8), ("C", 20, 11, 1.8), ("C", 15, 19, 1.8)],
    "wand": [("l", 4, 20, 15, 9), ("l", 16, 3, 16, 7), ("l", 14, 5, 18, 5), ("l", 20, 9, 20, 11), ("l", 19, 10, 21, 10), ("l", 10, 4, 10, 6), ("l", 9, 5, 11, 5)],
    "autoseg": [("r", 3, 4, 18, 16), ("p", 7, 16, 9, 9, 13, 12, 16, 7, 18, 16, 7, 16)],
}


class SampleBar(QWidget):
    analyze_requested = pyqtSignal()          # the "Analyze" button: the main window opens the advisor for the painted mask

    def __init__(self, preview, parent=None):
        super().__init__(parent)
        self.preview = preview
        outer = QVBoxLayout(self)                          # two rows, so the bar fits a narrow preview panel instead of forcing the window wider
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(4)
        lay = QHBoxLayout()                                # row 1: the tools
        lay.setSpacing(4)
        outer.addLayout(lay)
        self.group = QButtonGroup(self)
        self.tool_buttons = {}
        labels = {"box": (T("框選"), T("拖曳一個方框，放開立刻套用（舊的快速方式）")),
                  "brush": (T("畫筆"), T("用畫筆塗出目標；右鍵擦掉。按 Enter 或「確定」才套用")),
                  "eraser": (T("橡皮擦"), T("擦掉塗過的地方")),
                  "lasso": (T("套索"), T("按住拖曳，畫出目標的外框，放開就填滿")),
                  "polygon": (T("多邊形"), T("一個角一個角點出外框，連點兩下（或 Enter）封閉填滿")),
                  "wand": (T("魔術棒"), T("點一下，選取附近顏色相近的區域；右鍵從選取中扣掉")),
                  "autoseg": (T("自動分割"), T("框住目標，用 GrabCut 自動找出輪廓（可以先用畫筆標出一定是目標的地方）"))}
        for i, (key, (text, tip)) in enumerate(labels.items()):
            b = QToolButton()
            b.setText(text)
            b.setIcon(node_icons.glyph_icon(TOOL_GLYPHS[key], 18))
            b.setIconSize(QSize(18, 18))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setChecked(key == "box")
            b.clicked.connect(lambda _c=False, k=key: self._set_tool(k))
            self.group.addButton(b, i)
            self.tool_buttons[key] = b
            lay.addWidget(b)
        lay.addStretch()
        lay = QHBoxLayout()                                # row 2: sliders on the left, the actions on the right
        lay.setSpacing(6)
        outer.addLayout(lay)
        lay.addWidget(QLabel(T("大小")))
        self.size = QSlider(Qt.Orientation.Horizontal)
        self.size.setRange(1, 120)
        self.size.setValue(preview.brush_px)
        self.size.setFixedWidth(90)
        self.size.setToolTip(T("畫筆／橡皮擦的半徑（影像像素）"))
        self.size.valueChanged.connect(lambda v: setattr(preview, "brush_px", v))
        lay.addWidget(self.size)
        lay.addWidget(QLabel(T("容許")))
        self.tol = QSlider(Qt.Orientation.Horizontal)
        self.tol.setRange(1, 80)
        self.tol.setValue(preview.tolerance)
        self.tol.setFixedWidth(90)
        self.tol.setToolTip(T("魔術棒的顏色容許值：愈大選得愈多"))
        self.tol.valueChanged.connect(lambda v: setattr(preview, "tolerance", v))
        lay.addWidget(self.tol)
        lay.addStretch()
        self.btn_undo = QPushButton(T("復原"))
        self.btn_undo.clicked.connect(preview.undo_mask)
        self.btn_clear = QPushButton(T("清除"))
        self.btn_clear.clicked.connect(preview.clear_mask)
        self.btn_analyze = QPushButton(T("分析建議"))
        self.btn_analyze.setToolTip(T("分析塗出的目標，建議適合的辨識技術，並可直接生成流程"))
        self.btn_analyze.clicked.connect(self.analyze_requested.emit)
        self.btn_ok = QPushButton(T("確定"))
        self.btn_ok.setToolTip(T("把塗出的目標套用到選取的節點（Enter）"))
        self.btn_ok.clicked.connect(preview.confirm_mask)
        for b in (self.btn_undo, self.btn_clear, self.btn_analyze, self.btn_ok):
            b.setObjectName("primary" if b is self.btn_ok else "compact")
            lay.addWidget(b)
        preview.mask_changed.connect(self._update)
        self._update()

    def _set_tool(self, key: str):
        self.preview.set_paint_tool(key)

    def _update(self):
        has = self.preview.has_mask()
        for b in (self.btn_clear, self.btn_analyze, self.btn_ok):
            b.setEnabled(has)
        self.btn_undo.setEnabled(bool(self.preview._mask_undo))

    def reset(self):
        """Back to the box tool (when sampling is switched on again)."""
        self.tool_buttons["box"].setChecked(True)
        self.preview.set_paint_tool("box")
        self._update()
