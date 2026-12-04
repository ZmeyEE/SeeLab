"""Main window: connects the toolbox, preview, parameter panel, canvas, runner thread, menus and status bar.

Layout (every area is a dock: drag its title bar to move it anywhere, stack it as a tab, or float it into its own window):
    default: left = toolbox (search)   middle: top = live preview, bottom = node canvas   right: node parameters over the trend
    The arrangement is saved when the window closes and restored next time (View -> Panels -> Reset layout brings back the default).
    The canvas and preview are the main work area, so the middle column gets the most space; the toolbox and parameters take narrow columns.
    Status bar: on the left the pixel value under the cursor (read numbers directly when tuning HSV ranges); on the right FPS, total time and failing nodes.

Data flow:
    GraphRunner (background thread) --finished_frame(RunResult)--> MainWindow._on_result
        +- preview: shows an image port of the selected node (a drop-down switches between outputs and inputs; with no selection the last node is shown)
        +- parameter panel: updates error message, text, time, histogram
        +- canvas: failing nodes turn red, every node shows its time
    User actions:
        search or drag from the toolbox -> add a node on the canvas (a double-click with a selected node connects it automatically) -> change the Graph
        edit the parameter panel -> node.set_param (affects the next frame at once)
        sampling: box in the preview -> node.apply_sample(source image, box) (HSV range, template, crop region, tracking target and so on are handled by each node)

Undo / redo: records a "snapshot of the whole flow" (add, delete, connect, copy, disable, parameters and node moves all count), see history.py.
    Structural actions store a snapshot at once; continuous actions such as parameters and moves store one only after 0.5 s without input (dragging a slider does not store dozens).
Autosave: with unsaved changes the flow is written to AUTOSAVE_DIR every 30 seconds; after a crash or an accidental close find it again via "File -> Open autosave";
    it is deleted on a normal save or normal close.
Unsaved warning: compares "the JSON of the current flow" with "the JSON at the last save / load"; no separate dirty flag is kept, so a node move cannot be missed.

Sampling mode: only available when a node with SAMPLE=True is selected; the preview then shows the "first input image" of that node,
because masks, boxes and similar outputs no longer carry the original colors and content.
"""
import atexit
import json
import os

import cv2
import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QByteArray, QEvent, QObject, QPointF, QRect, QSize, Qt, QTimer
from PyQt6.QtGui import QAction, QCursor, QGuiApplication, QKeySequence
from PyQt6.QtWidgets import (QAbstractSpinBox, QApplication, QComboBox, QDockWidget, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
                             QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from ..core import appdata
from ..core.export import boxes_csv, node_results
from ..core.report import write_report
from ..core import i18n
from ..core.i18n import T
from ..core.graph import Graph
from ..core import layout as layout_mod
from ..core import node as node_mod
from ..core.catalog import missing_requirements
from ..core.nodes.source import IMAGE_EXTS
from ..core.templates import TEMPLATES, take_missing
from ..plugins import catalog as plugin_catalog
from ..plugins import modules
from ..runtime.runner import GraphRunner, RunResult
from . import icons, theme
from .canvas import GraphCanvas
from .history import History
from .plugin_center import PluginCenter
from .quickadd import FRAG_PREFIX, QuickAddPopup
from .icon_editor import ModuleInfoDialog
from .sample_bar import SampleBar
from .selection_bar import SelectionBar
from . import node_icons
from ..plugins import icons as icon_store
from .preview import PreviewView
from .property_panel import PropertyPanel
from .toolbox import Toolbox
from .trend import TrendView

FILE_FILTER = "SeeLab 專案 (*.seelab.json *.tdkv.json);;JSON (*.json)"      # Files with the old .tdkv.json name can still be opened
COMMIT_DELAY_MS = 500          # How long without input counts as "one action" for parameters and moves
AUTOSAVE_MS = 30_000           # With unsaved changes, write an autosave every 30 seconds
AUTOSAVE_DIR = os.environ.get("SEELAB_AUTOSAVE_DIR") or appdata.sub("autosave")
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MODEL_EXTS = {".pt", ".onnx", ".task", ".tflite", ".pth", ".safetensors"}
LANG_MENU = "語言 / Language"                 # Both languages side by side, so it can be found whichever language is active
LANG_NAMES = {"zh": "中文", "en": "English"}      # A language name is always written in that language itself
class _UndoKeyRouter(QObject):
    """Ctrl+Z / Ctrl+Y undo and redo the FLOW even while the keyboard focus is in an input box.

    Why: a text box (the library search, a parameter's number box, the FPS box) claims Ctrl+Z for its own text undo before the menu shortcut gets a
    chance, even when it has nothing to undo, so the flow could not be undone after editing a parameter. The box now keeps the key only when it has
    typing of its own to undo (or redo); otherwise the key goes to the Edit menu as usual. Installed once on the application."""

    @staticmethod
    def _text_edit_of(w):
        if isinstance(w, QAbstractSpinBox):
            return w.lineEdit()
        if isinstance(w, QComboBox):
            return w.lineEdit()
        return w

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.ShortcutOverride and ev.modifiers() == Qt.KeyboardModifier.ControlModifier and ev.key() in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            w = self._text_edit_of(QApplication.focusWidget())
            redo = ev.key() == Qt.Key.Key_Y
            own = False
            if isinstance(w, QLineEdit):
                own = not w.isReadOnly() and (w.isRedoAvailable() if redo else w.isUndoAvailable())
            elif isinstance(w, (QTextEdit, QPlainTextEdit)):
                d = w.document()
                own = not w.isReadOnly() and d is not None and (d.isRedoAvailable() if redo else d.isUndoAvailable())
            if isinstance(w, (QLineEdit, QTextEdit, QPlainTextEdit)) and not own:
                ev.ignore()                                   # the box must not claim the key: the shortcut of the Edit menu runs
                return True
        return False


_UNDO_ROUTER: list = []                          # one router for the whole program (a list so that the module keeps a reference to it)


def _install_undo_router():
    app = QApplication.instance()
    if app is not None and not _UNDO_ROUTER:
        router = _UndoKeyRouter()                      # no parent: if the application owned it, both would delete it when the program exits (random crash at exit)
        app.installEventFilter(router)
        def _uninstall():                              # before Python tears everything down: a filter still installed on a dying application crashed at exit
            try:
                app.removeEventFilter(router)
            except RuntimeError:                       # the application object is already gone
                pass
        app.aboutToQuit.connect(_uninstall)
        atexit.register(_uninstall)
        _UNDO_ROUTER.append(router)


_KEEP: list = []                                # Someone must hold a reference to the new window when switching language, otherwise it is garbage collected
_GRAVE: list = []                               # Old windows that must not be destroyed (see MainWindow._rebuild_window); they stay hidden here
HELP_TEXT = """流程畫布
  Ctrl+L / 整理按鈕         一鍵整理：自動排版（由左到右、減少交叉）；選兩個以上節點就只整理它們
  按兩下模組庫的節點        新增節點；若畫布上選著一個節點，會自動接在它後面
  雙擊畫布空白處            快速新增：輸入中文或 English 搜尋，Enter 新增（按 S 或 Ctrl+Space 也可以）
  從輸出埠拖到輸入埠        連線（顏色代表資料型別，型別不合不會接上）
  左鍵在空白處拖曳          框選多個節點；Ctrl+A 全選
  中鍵按住拖曳              平移畫布
  Ctrl+滾輪                 以游標為中心縮放；滾輪上下捲動、Shift+滾輪左右捲動；Ctrl+0 縮放到全部可見
  右鍵                      節點、連線、空白處各有選單
  Delete                    刪除選取的節點或連線
  Ctrl+C / Ctrl+V           複製、貼上節點（含彼此的連線，可貼到別的視窗）；Ctrl+D 就地複製
  Ctrl+Z / Ctrl+Y           復原／取消復原
  右鍵 → 存成自訂模組       把選取的一組節點存起來，之後從模組庫整段插入

預覽
  滾輪                      以游標為中心縮放；雙擊回到填滿
  左鍵拖曳                  平移（取樣模式下改為框選，平移用中鍵）
  游標移到影像上            狀態列顯示座標與 BGR／HSV／灰階值

執行
  F5                        執行／停止（同一顆按鈕：沒在跑就執行，在跑就停止）
  Shift+F5                  停止
  F6                        凍結／解除凍結畫面
  F10                       單步除錯（只跑一張影格）
  凍結畫面                  來源不再讀新畫面，沿用上一張；在同一張圖（或影片的某一幀）上調參用

節點
  B                         停用／啟用選取的節點（停用＝略過，影像原樣傳給下游）
  節點耗時標紅              這個節點占了整張影格一半以上的時間，是瓶頸

節點多選（Ctrl+點選，或拖曳框選；選兩個以上會浮出圖示快速操作列，滑鼠移上去看說明，拖它的點點可貼到上下左右任一邊）
  C                         串接：依選取的先後順序一個接一個
  Shift+C                   星形連接：第一個選取的節點接到其他所有選取的節點
  U                         斷開選取節點之間的連線
  Ctrl+L / Ctrl+Shift+L     整理選取的節點 / 整理全部
  Alt+T / Alt+L             對齊上緣 / 對齊左緣
  Alt+H / Alt+V             水平等距 / 垂直等距

其他
  拖放檔案到視窗            圖片或影片→設為檔案來源；模型檔→填進選取節點的模型參數；.seelab.json→開啟專案
  前後對照                  預覽左邊放這個節點的輸入、右邊放輸出
  拖曳面板標題列            模組庫、預覽、流程、參數、趨勢都能移動、疊成分頁或拉成獨立視窗（檢視 → 面板 可重設）
"""


def image_ports(node, res: RunResult) -> list[tuple[str, np.ndarray]]:
    """Images the selected node can show: output ports first, then input ports. Returns [(drop-down text, image)]; ports without data are not listed."""
    cands = []
    for i, (name, tp) in enumerate(node.OUTPUTS):
        v = res.outputs.get(node.id, [None] * len(node.OUTPUTS))[i]
        if tp == "image" and isinstance(v, np.ndarray):
            cands.append((T("輸出：{0}", T(name)), v))
    for i, (name, tp) in enumerate(node.INPUTS):
        ins = res.inputs.get(node.id, [])
        v = ins[i] if i < len(ins) else None
        if tp == "image" and isinstance(v, np.ndarray):
            cands.append((T("輸入：{0}", T(name)), v))
    return cands


def side_by_side(left: np.ndarray, right: np.ndarray, gap: int = 6) -> np.ndarray:
    """Two images side by side (heights aligned to right, with a gap in the middle), for "before / after" comparison."""
    def bgr3(a):
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a
    l, r = bgr3(left), bgr3(right)
    h = r.shape[0]
    l = cv2.resize(l, (max(1, round(l.shape[1] * h / l.shape[0])), h), interpolation=cv2.INTER_AREA)
    return np.hstack([l, np.full((h, gap, 3), 255, np.uint8), r])


def _scrolled(widget):
    """Put a tall panel in a scroll area (no horizontal bar: long labels wrap instead) whose background shows the card color."""
    sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(widget)
    sa.setFrameShape(QScrollArea.Shape.NoFrame)
    sa.viewport().setAutoFillBackground(False)
    widget.setAutoFillBackground(False)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return sa


class MainWindow(QMainWindow):
    def __init__(self, graph: Graph):
        super().__init__()
        scr = QGuiApplication.primaryScreen()
        avail = scr.availableGeometry() if scr is not None else None
        # 1440x900 would run off a 1366x768 laptop screen; leave room for the title bar and taskbar
        self.resize(min(1440, avail.width() - 20) if avail else 1440, min(900, avail.height() - 40) if avail else 900)
        _install_undo_router()
        self._restore_window_geometry()
        self.setWindowIcon(icons.app_icon())
        if layout_mod.overlaps(graph):                # the flow was laid out for narrower nodes (see _swap_graph)
            layout_mod.apply_layout(graph)
        hints = QGuiApplication.styleHints()
        if hints is not None and hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._on_scheme_changed)
        self.graph = graph
        self.path: str | None = None
        self.selected = None                  # The currently selected Node
        self.last: RunResult | None = None
        self.prompt_for_files = False         # True (set by main.py): adding a file source or loading an example without a source opens a file dialog automatically
        self.ask_to_save = True               # Whether to ask before closing / opening a new project (turned off in tests so a dialog cannot block them)
        self._saved = self._fingerprint()
        self.history = History(self._saved)
        self._commit_timer = QTimer(self)
        self._commit_timer.setSingleShot(True)
        self._commit_timer.setInterval(COMMIT_DELAY_MS)
        self._commit_timer.timeout.connect(self._commit)
        self.runner = GraphRunner(graph)
        self.runner.finished_frame.connect(self._on_result)
        self.runner.finished.connect(self._on_runner_finished)

        # ----- Toolbar -----
        self.btn_run = QPushButton(T("執行（F5）"))              # one button for both: it becomes "Stop" while the flow runs (see _update_buttons)
        self.btn_run.setObjectName("primary")
        self.btn_run.setToolTip(T("連續執行流程（F5）"))
        self.btn_step = QPushButton(T("單步（F10）"))
        self.btn_step.setToolTip(T("只跑一張影格（F10）"))
        self.btn_freeze = QPushButton(T("凍結畫面（F6）"))
        self.btn_freeze.setCheckable(True)
        self.btn_freeze.setToolTip(T("來源不再讀新畫面，沿用上一張，方便在同一張圖上調參；解除後才能換來源檔案"))
        self.btn_freeze.toggled.connect(self._on_freeze_toggled)
        self.btn_arrange = QPushButton(T("整理（Ctrl+L）"))
        self.btn_arrange.setToolTip(T("自動排版：資料由左流向右、減少連線交叉；選了兩個以上節點就只整理它們（Ctrl+L）"))
        self.btn_arrange.clicked.connect(lambda: self.arrange())          # not connected directly: clicked() passes a bool that would be taken for arrange(only)
        self.btn_sample = QPushButton(T("取樣（框選目標）"))
        self.btn_sample.setCheckable(True)
        self.btn_sample.setEnabled(False)
        self.btn_run.clicked.connect(self.toggle_run)
        self.btn_step.clicked.connect(self.step)
        self.btn_sample.toggled.connect(self._on_sample_toggled)
        isz = theme.px(20)
        self._icon_play = icons.icon("play", theme.ON_ACCENT, theme.MUTED, isz)       # the run button shows one of these two
        self._icon_stop = icons.icon("stop", theme.TEXT, theme.MUTED, isz)
        for b, name in ((self.btn_run, "play"), (self.btn_step, "step"), (self.btn_freeze, "freeze"),
                        (self.btn_arrange, "arrange"), (self.btn_sample, "sample")):
            primary = b is self.btn_run
            b.setIcon(icons.icon(name, theme.ON_ACCENT if primary else theme.TEXT, theme.MUTED, isz))
            b.setIconSize(QSize(isz, isz))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(0, 240)
        self.spin_fps.setValue(self.runner.target_fps)
        self.spin_fps.setSpecialValueText(T("不限"))
        self.spin_fps.setSuffix(" FPS")
        self.spin_fps.setToolTip(T("連續執行的速度上限。影片每張影格讀一幀，所以這也是影片的播放速度；0＝不限"))
        self.spin_fps.valueChanged.connect(lambda v: setattr(self.runner, "target_fps", v))
        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.setContentsMargins(6, 8, 6, 4)
        for b in (self.btn_run, self.btn_step, self.btn_freeze, self.btn_arrange, self.btn_sample):
            bar.addWidget(b)
        lbl_fps = QLabel(T("速度上限："))
        lbl_fps.setStyleSheet(f"color: {theme.MUTED};")
        bar.addSpacing(8)
        bar.addWidget(lbl_fps)
        bar.addWidget(self.spin_fps)
        bar.addStretch()
        self.btn_panels = QPushButton()                                       # always visible: bring back a closed panel without hunting through menus
        self.btn_panels.setToolTip(T("顯示或關閉各個面板；關掉的面板在這裡單獨找回"))
        bar.addWidget(self.btn_panels)

        # ----- Left: toolbox | middle: preview + canvas | right: parameters -----
        self.toolbox = Toolbox()
        self.preview = PreviewView()
        self.preview.caption = T("按「單步除錯」或「執行流程」開始")
        self.panel = PropertyPanel()
        self.view_combo = QComboBox()
        self.view_combo.currentIndexChanged.connect(lambda _i: self._refresh_preview())
        self.toolbox.add_requested.connect(self._add_from_toolbox)
        self.toolbox.icons_changed.connect(lambda: self.canvas.rebuild())      # nodes on the canvas show the new icon
        self.preview.roi_selected.connect(self._on_roi)
        self.preview.mask_confirmed.connect(self._on_mask)
        self.preview.hover_info.connect(lambda s: self.lbl_hover.setText(s))
        self.panel.param_changed.connect(self._on_param_changed)
        self.panel.bypass_changed.connect(self._on_bypass_changed)
        self.setAcceptDrops(True)

        view_row = QHBoxLayout()
        view_row.addWidget(QLabel(T("顯示：")))
        view_row.addWidget(self.view_combo, 1)
        self.btn_compare = QPushButton(T("前後對照"))
        self.btn_compare.setCheckable(True)
        self.btn_compare.setToolTip(T("左邊放這個節點的輸入、右邊放輸出，看這一步到底改了什麼"))
        self.btn_compare.toggled.connect(lambda _on: self._refresh_preview())
        view_row.addWidget(self.btn_compare)
        preview_box = QWidget()
        pl = QVBoxLayout(preview_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addLayout(view_row)
        self.sample_bar = SampleBar(self.preview)            # the sampling tools, shown only while "Sample" is on
        self.sample_bar.analyze_requested.connect(self._open_advisor)
        self.sample_bar.hide()
        pl.addWidget(self.sample_bar)
        pl.addWidget(self.preview, 1)

        self.canvas = GraphCanvas(graph)
        self.canvas.node_selected.connect(self._on_node_selected)
        self.canvas.graph_edited.connect(self._on_graph_edited)
        self.canvas.nodes_moved.connect(self._commit_soon)

        self.trend = TrendView()
        # Every area is a dock: drag its title bar to move it next to another area, tab it, or pull it out into its own window (second monitor)
        self.editor = QMainWindow()
        self.editor.setWindowFlags(Qt.WindowType.Widget)          # a child of the "flow editor" tab, not a separate window
        self.editor.setDockNestingEnabled(True)
        # Tabs and nesting on, and dragging a tab group's title moves the whole group: panels can be bound together and carried as one
        self.editor.setDockOptions(QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowNestedDocks
                                   | QMainWindow.DockOption.AllowTabbedDocks | QMainWindow.DockOption.GroupedDragging)
        # QMainWindow insists on a central widget. It stays hidden (so the docks get the whole area) and shows up only when every panel is closed,
        # with a button to bring the layout back: without it a window of closed panels is just a blank screen.
        self.empty_hint = QWidget()
        eh = QVBoxLayout(self.empty_hint)
        eh.addStretch()
        eh_label = QLabel(T("所有面板都關閉了。按下面的按鈕找回，或從「檢視 → 面板」一個一個打開。"))
        eh_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        eh_label.setWordWrap(True)
        eh_btn = QPushButton(T("重設版面"))
        eh_btn.clicked.connect(self.reset_layout)
        eh.addWidget(eh_label)
        eh.addWidget(eh_btn, 0, Qt.AlignmentFlag.AlignCenter)
        eh.addStretch()
        self.editor.setCentralWidget(self.empty_hint)
        self.empty_hint.hide()
        self.docks = {
            "toolbox": self._make_dock("toolbox", T("模組庫"), self.toolbox, T("模組庫（搜尋、按兩下新增）")),
            "preview": self._make_dock("preview", T("即時預覽（滾輪縮放、拖曳平移、雙擊還原）"), preview_box),
            "canvas": self._make_dock("canvas", T("流程（Delete 刪除，Ctrl+D 複製，Ctrl+滾輪縮放，F 全部可見）"), self.canvas),
            "params": self._make_dock("params", T("節點參數"), _scrolled(self.panel)),
            "trend": self._make_dock("trend", T("趨勢（最近 150 張：耗時、數量）"), self.trend),
        }
        self._build_default_layout()
        self._default_state = self.editor.saveState()              # what "reset layout" goes back to
        snap = self._saved_snapshot()
        if not (snap and self._apply_snapshot(snap)):
            self.reset_layout()
        for dock in self.docks.values():
            dock.visibilityChanged.connect(lambda _v: self._update_empty_hint())
        self._build_panels_button()
        self._update_empty_hint()
        self._group_timer = QTimer(self)
        self._group_timer.timeout.connect(self._normalize_group_windows)
        self._group_timer.start(400)

        root = QWidget()
        lay = QVBoxLayout(root)
        lay.addLayout(bar)
        lay.addWidget(self.editor, 1)
        self.center_plugins = PluginCenter()
        self.center_plugins.changed.connect(self._on_plugins_changed)
        self.tabs = QTabWidget()                       # Tabs at the very top of the window: Flow editor | Extension Center
        self.tabs.addTab(root, T("流程編輯"))
        self.tabs.addTab(self.center_plugins, T("擴充中心（功能包・模型・自訂模組）"))
        self.setCentralWidget(self.tabs)
        self.tabs.currentChanged.connect(lambda _i: self._update_empty_hint())     # the panels' visibility signals are not sent while the other tab shows
        self._add_language_switch()
        self.canvas.quick_add_requested.connect(self._quick_add)
        self.canvas.notice.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.selection_bar = SelectionBar(self.canvas, [
            ("arrange_sel", T("整理選取"), "Ctrl+L", T("只整理選取的節點（自動排版）"), 2, lambda: self.arrange(True)),
            ("arrange_all", T("整理全部"), "Ctrl+Shift+L", T("整理整張流程（自動排版）"), 1, lambda: self.arrange(False)),
            ("module", T("存成自訂模組"), "Ctrl+Shift+M", T("把選取的節點存成可重複使用的自訂模組"), 1, self.save_selection_as_module),
        ])
        self.canvas.save_module_requested.connect(self.save_selection_as_module)
        self.canvas.fragment_drop_requested.connect(self.insert_module)

        # ----- Status bar -----
        self.lbl_hover = QLabel("")
        self.lbl_run = QLabel("")
        self.lbl_err = QLabel("")
        self.lbl_err.setStyleSheet(f"color: {theme.ERROR};")
        self.statusBar().addWidget(self.lbl_hover, 1)
        self.statusBar().addPermanentWidget(self.lbl_err)
        self.statusBar().addPermanentWidget(self.lbl_run)

        self._build_menus()
        self.autosave_dir = AUTOSAVE_DIR
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self.autosave)
        self._autosave_timer.start(AUTOSAVE_MS)
        self._dirty_timer = QTimer(self)          # Check once per second whether the title needs an asterisk (the flow JSON can be large, so do not compare it on every frame)
        self._dirty_timer.timeout.connect(self._update_title)
        self._dirty_timer.start(1000)
        self._update_title()
        self._update_buttons()
        QTimer.singleShot(0, self.canvas.fit_all)     # Zoom after the window layout is done, so the canvas size is measured correctly

    # ---------- Dock areas (drag to rearrange, float, close and reopen from View -> Panels) ----------
    def _make_dock(self, name: str, title: str, widget, tip: str = "") -> QDockWidget:
        d = QDockWidget(title, self.editor)
        d.setToolTip(tip or title)                     # a narrow dock cuts a long title short; the tooltip keeps the full text
        d.setObjectName(name)                          # saveState() needs a stable name per dock
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable
                      | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        d.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        d.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)   # a floating panel must not keep the program alive after the main window is closed
        d.topLevelChanged.connect(lambda floating, dock=d: self._on_dock_floating(dock, floating))
        return d

    def _build_panels_button(self):
        """The "Panels" button: a menu with one checkable entry per panel plus "Reset layout". It turns into the accent color and counts
        the closed panels as soon as one is closed, so a panel closed by accident is easy to notice and to bring back on its own."""
        menu = QMenu(self.btn_panels)
        for dock in self.docks.values():
            menu.addAction(dock.toggleViewAction())
        menu.addSeparator()
        menu.addAction(T("重設版面"), self.reset_layout)
        self.btn_panels.setMenu(menu)
        self._update_panels_button()

    def _update_panels_button(self):
        closed = sum(1 for d in self.docks.values() if d.isHidden())
        self.btn_panels.setText(T("＋ 面板（{0} 個已關閉）", closed) if closed else T("面板"))
        self.btn_panels.setObjectName("primary" if closed else "")
        self.btn_panels.style().unpolish(self.btn_panels)
        self.btn_panels.style().polish(self.btn_panels)

    def _update_empty_hint(self):
        """Show the "all panels closed" page only when every panel is closed (isHidden is False for a panel that is merely on a tab that is not showing)."""
        self.empty_hint.setVisible(all(d.isHidden() for d in self.docks.values()))
        self._update_panels_button()

    def _on_dock_floating(self, dock: QDockWidget, floating: bool):
        if floating:
            self._after_mouse_release(lambda: self._as_normal_window(dock))

    def _after_mouse_release(self, fn):
        """Run fn once the left mouse button is up: a panel that has just been pulled out is still being dragged, and changing its window then would drop the drag."""
        if sip.isdeleted(self):                                   # the window was replaced meanwhile (language switch): nothing to do
            return
        if QGuiApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            QTimer.singleShot(80, lambda: self._after_mouse_release(fn))
        else:
            fn()

    @staticmethod
    def _as_normal_window(dock: QDockWidget):
        """A floating panel is a Windows "tool window" by default: no maximize button, so Windows does not maximize it when it is dragged to the top edge
        (and does not snap it to the sides either). Making it a normal window with minimize / maximize gives the usual window behaviour.
        Docking it again still works: drag its title bar back over the main window."""
        if sip.isdeleted(dock):
            return
        flags = dock.windowFlags()
        if not dock.isFloating() or (flags & Qt.WindowType.WindowType_Mask) != Qt.WindowType.Tool:      # Tool is made of several bits, so compare the whole type
            return                                                # not floating, or already a normal window
        was_shown = not dock.isHidden()                            # a closed panel must stay closed
        geo = dock.geometry()
        dock.setWindowFlags((flags & ~Qt.WindowType.WindowType_Mask) | Qt.WindowType.Window | Qt.WindowType.WindowMinimizeButtonHint
                            | Qt.WindowType.WindowMaximizeButtonHint | Qt.WindowType.WindowCloseButtonHint)
        dock.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        dock.setGeometry(geo)
        if was_shown:
            dock.show()

    def _normalize_group_windows(self):
        """Panels dropped onto each other while floating share one Qt window (a "dock widget group window"), which is a tool window too: no maximize box,
        so Windows would not maximize it at the top edge either. Qt gives no signal when such a window appears, so a timer looks for them every 400 ms
        (a cheap scan of the top-level windows) and gives them the normal-window style, once the mouse button is up."""
        for win in self._group_windows():
            win.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
            if ((win.windowFlags() & Qt.WindowType.WindowType_Mask) == Qt.WindowType.Tool
                    and not (QGuiApplication.mouseButtons() & Qt.MouseButton.LeftButton)):
                geo = win.geometry()
                win.setWindowFlags((win.windowFlags() & ~Qt.WindowType.WindowType_Mask) | Qt.WindowType.Window | Qt.WindowType.WindowMinimizeButtonHint
                                   | Qt.WindowType.WindowMaximizeButtonHint | Qt.WindowType.WindowCloseButtonHint)
                win.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
                win.setGeometry(geo)
                win.show()

    def reset_layout(self):
        """The "reset layout" button and menu item: go back to the default arrangement (see _build_default_layout).
        It restores a state saved right after the default was built instead of taking the panels apart one by one: removing a panel that sits in a floating
        group window (panels dropped onto each other) makes Qt abort the whole program."""
        if self._group_windows():
            self._reset_by_new_window()
            return
        for dock in self.docks.values():
            dock.hide()
        QApplication.processEvents()
        state = getattr(self, "_default_state", None)
        if state is not None and self.editor.restoreState(state):
            for dock in self.docks.values():
                dock.show()
        else:
            self._build_default_layout()
        if hasattr(self, "btn_panels"):
            self._update_empty_hint()

    def _build_default_layout(self):
        """Default arrangement: toolbox | (preview over canvas) | (parameters over trend)."""
        e, d = self.editor, self.docks
        for dock in d.values():
            dock.setFloating(False)
            e.removeDockWidget(dock)
        e.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d["toolbox"])
        e.splitDockWidget(d["toolbox"], d["preview"], Qt.Orientation.Horizontal)
        e.splitDockWidget(d["preview"], d["params"], Qt.Orientation.Horizontal)
        e.splitDockWidget(d["preview"], d["canvas"], Qt.Orientation.Vertical)
        e.splitDockWidget(d["params"], d["trend"], Qt.Orientation.Vertical)
        for dock in d.values():
            dock.show()
        e.resizeDocks([d["toolbox"], d["preview"], d["params"]], [270, 860, 310], Qt.Orientation.Horizontal)
        e.resizeDocks([d["preview"], d["canvas"]], [470, 430], Qt.Orientation.Vertical)   # the canvas needs room too: bigger text makes its nodes bigger
        e.resizeDocks([d["params"], d["trend"]], [620, 200], Qt.Orientation.Vertical)

    # ---------- Remembering the window and the panels (size, position, floating and bound windows) ----------
    @staticmethod
    def _memory_on() -> bool:
        """The tests switch the memory off (SEELAB_NO_LAYOUT_MEMORY) so that windows they close do not leave their layout to the next test."""
        return not os.environ.get("SEELAB_NO_LAYOUT_MEMORY")

    def _restore_window_geometry(self):
        """Put the main window back where it was (size, position, maximized). restoreGeometry itself moves a window that would be off every screen."""
        raw = appdata.get("window_geometry")
        if raw and self._memory_on():
            self.restoreGeometry(QByteArray.fromBase64(raw.encode("ascii")))

    def _saved_snapshot(self) -> dict | None:
        """The panel arrangement saved when the program was closed last time, or None when there is none. It is ignored without a saved window
        size: the panel sizes in it belong to the window they were saved in, and in a window of another size the panels come out squashed flat."""
        state = appdata.get("dock_layout")
        if not state or not appdata.get("window_geometry") or not self._memory_on():
            return None
        extra = appdata.get("panel_windows")
        extra = extra if isinstance(extra, dict) else {}
        return {"state": state, "floats": extra.get("floats", {}), "groups": extra.get("groups", [])}

    def _snapshot(self) -> dict:
        """The panel arrangement as plain data: Qt's layout state (docked panels, tab order, sizes and the windows of bound panels) plus what Qt does not
        bring back well on its own, the position and size of each panel that floats alone. Used when the program closes and when the window is rebuilt
        for a language switch."""
        floats = {}
        for name, dock in self.docks.items():
            if dock.isFloating() and dock.window() is dock:                    # floating alone (a panel inside a group window reports not floating)
                g = dock.normalGeometry() if dock.isVisible() else dock.geometry()
                floats[name] = {"geo": [g.x(), g.y(), g.width(), g.height()], "max": dock.isMaximized(), "shown": not dock.isHidden()}
        groups = [{"members": sorted(n for n, d in self.docks.items() if d.window() is win), "max": win.isMaximized()}
                  for win in self._group_windows()]
        return {"state": bytes(self.editor.saveState().toBase64()).decode("ascii"), "floats": floats, "groups": groups}

    def _remember_layout(self):
        """Write the window size and the panel arrangement to the settings file (called when the program closes)."""
        if not self._memory_on():
            return
        snap = self._snapshot()
        appdata.set("dock_layout", snap["state"])
        appdata.set("panel_windows", {"floats": snap["floats"], "groups": snap["groups"]})
        appdata.set("window_geometry", bytes(self.saveGeometry().toBase64()).decode("ascii"))

    @staticmethod
    def _on_screen(r: QRect) -> QRect:
        """r moved onto a screen when its title bar would not be reachable (a monitor that is gone, or a smaller resolution)."""
        strip = QRect(r.x(), r.y(), r.width(), 30)
        screens = QGuiApplication.screens()
        if any(sc.availableGeometry().intersected(strip).width() >= 80 for sc in screens):
            return r
        prim = QGuiApplication.primaryScreen()
        avail = prim.availableGeometry() if prim is not None else QRect(0, 0, 1280, 720)
        w, h = min(r.width(), avail.width() - 80), min(r.height(), avail.height() - 80)
        return QRect(avail.x() + 40, avail.y() + 40, max(w, 200), max(h, 150))

    def _apply_snapshot(self, snap: dict) -> bool:
        """Bring the saved arrangement back. False = nothing usable, use the default layout.
        Panels that floated alone are docked first (Qt restores them with a broken size) and then floated again at their saved place. Bound panels
        come back in their group window from Qt's own state: Qt can restore those into a fresh window safely (it only aborts when a layout is restored
        into a window that already has live group windows, which is why reset_layout opens a new window then)."""
        raw = snap.get("state")
        if not raw or not self.editor.restoreState(QByteArray.fromBase64(raw.encode("ascii"))):
            return False
        for dock in self.docks.values():
            if dock.isFloating():
                dock.setFloating(False)
        for name, rec in (snap.get("floats") or {}).items():
            dock = self.docks.get(name)
            try:
                x, y, w, h = (int(v) for v in rec["geo"])
            except (KeyError, TypeError, ValueError):
                continue
            if dock is None or w < 80 or h < 60:
                continue
            dock.setFloating(True)
            dock.setGeometry(self._on_screen(QRect(x, y, w, h)))
            self._as_normal_window(dock)
            if rec.get("max"):
                dock.showMaximized()
            if not rec.get("shown", True):
                dock.hide()
        self._pending_groups = snap.get("groups") or []
        QTimer.singleShot(150, self._finish_groups)
        return True

    def _finish_groups(self):
        """Once the window is up: give the restored group windows the normal-window style, put them on a screen, and maximize those that were maximized."""
        if sip.isdeleted(self):
            return
        self._normalize_group_windows()
        for win in self._group_windows():
            win.setGeometry(self._on_screen(win.geometry()))
            members = sorted(n for n, d in self.docks.items() if d.window() is win)
            if any(g.get("max") and sorted(g.get("members", [])) == members for g in getattr(self, "_pending_groups", [])):
                win.showMaximized()
        self._pending_groups = []

    def _group_windows(self) -> list:
        """The floating windows Qt makes when panels of THIS window are dropped onto each other (a "dock widget group window"); those of another
        main window (the old one while the language is being switched) do not count."""
        panels = list(self.docks.values()) if hasattr(self, "docks") else []
        return [w for w in QApplication.topLevelWidgets()
                if w.isVisible() and w.metaObject().className() == "QDockWidgetGroupWindow" and any(d.window() is w for d in panels)]

    def _hide_plain_panels(self):
        """Hide the panels that are docked or floating on their own when their window goes away. A panel inside a group window is left alone:
        hiding it makes Qt abort later. Group windows and floating panels never keep the program running (WA_QuitOnClose off), so the program
        still ends when the main window is closed."""
        for dock in self.docks.values():
            if dock.window().metaObject().className() != "QDockWidgetGroupWindow":
                dock.hide()

    def _reset_by_new_window(self):
        """Reset the layout while panels are bound in a group window: do not touch the layout with Qt (it aborts), open a fresh window instead."""
        appdata.set("dock_layout", "")
        appdata.set("panel_windows", {})
        self._rebuild_window(keep_layout=False)

    # ---------- Menus ----------
    def _build_menus(self):
        mb = self.menuBar()

        def act(menu, text, slot, shortcut=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
                a.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)    # a floating panel is its own window; the shortcut must still work there
            a.triggered.connect(lambda _checked=False: slot())
            menu.addAction(a)
            return a

        m = mb.addMenu(T("檔案"))
        act(m, T("新增空白流程"), self.new_project, "Ctrl+N")
        act(m, T("開啟圖片或影片…（設為檔案來源）"), self.open_media, "Ctrl+I")
        act(m, T("開啟專案…"), self.open_project, "Ctrl+O")
        self.menu_recent = m.addMenu(T("最近開啟"))
        self.menu_recent.aboutToShow.connect(self._fill_recent)
        act(m, T("儲存專案"), self.save_project, "Ctrl+S")
        act(m, T("另存新檔…"), lambda: self.save_project(save_as=True), "Ctrl+Shift+S")
        act(m, T("開啟自動存檔…"), self.open_autosave)
        m.addSeparator()
        act(m, T("儲存預覽影像…"), self.save_preview_image, "Ctrl+Shift+P")
        act(m, T("匯出選取節點的結果（JSON／CSV）…"), self.export_results, "Ctrl+E")
        act(m, T("匯出流程參數與實驗報告（Markdown／CSV／JSON）…"), self.export_flow_report, "Ctrl+Shift+E")
        act(m, T("匯出成 Python 腳本…"), self.export_python, "Ctrl+Shift+X")
        m.addSeparator()
        act(m, T("離開"), self.close, "Ctrl+Q")

        m = mb.addMenu(T("編輯"))
        self.act_undo = act(m, T("復原"), self.undo, "Ctrl+Z")
        self.act_redo = act(m, T("取消復原"), self.redo, "Ctrl+Y")
        m.addSeparator()
        act(m, T("快速新增節點…（搜尋中文或 English）"), lambda: self.canvas.quick_add_requested.emit(
            self.canvas.mapToScene(self.canvas.viewport().rect().center()), True), "Ctrl+Space")
        act(m, T("複製選取的節點"), lambda: self.canvas.duplicate_selected(), "Ctrl+D")
        act(m, T("複製到剪貼簿"), lambda: self.canvas.copy_selected(), "Ctrl+C")
        act(m, T("貼上"), lambda: self.canvas.paste(), "Ctrl+V")
        act(m, T("全部選取"), lambda: self.canvas.select_all(), "Ctrl+A")
        act(m, T("整理流程（自動排版）"), self.arrange, "Ctrl+L")
        act(m, T("整理全部節點"), lambda: self.arrange(False), "Ctrl+Shift+L")
        act(m, T("停用／啟用選取的節點"), lambda: self.canvas.toggle_bypass_selected())
        act(m, T("存成自訂模組…"), self.save_selection_as_module, "Ctrl+Shift+M")

        m = mb.addMenu(T("範例"))
        for i, (title, tip, _fn) in enumerate(TEMPLATES):
            a = act(m, T(title), lambda i=i: self.load_template(i))
            a.setStatusTip(T(tip))
            a.setToolTip(T(tip))

        m = mb.addMenu(T("執行"))
        act(m, T("執行／停止"), self.toggle_run, "F5")
        act(m, T("停止"), self.stop, "Shift+F5")
        act(m, T("單步除錯"), self.step, "F10")
        self.act_freeze = act(m, T("凍結畫面"), self.btn_freeze.toggle, "F6")
        self.act_freeze.setCheckable(True)
        self.act_freeze.setChecked(self.btn_freeze.isChecked())
        self.btn_freeze.toggled.connect(self.act_freeze.setChecked)                  # menu check mark and button stay in step
        act(m, T("上一張圖片（資料夾來源）"), lambda: self.browse_folder(-1), "[")
        act(m, T("下一張圖片（資料夾來源）"), lambda: self.browse_folder(1), "]")

        m = mb.addMenu(T("工具"))
        act(m, T("蒐集與訓練…"), self.open_trainer)

        m = mb.addMenu(T("檢視"))
        act(m, T("流程縮放到全部可見"), self.canvas.fit_all_strict, "Ctrl+0")
        act(m, T("預覽還原填滿視窗"), self.preview.reset_view)
        pm = m.addMenu(T("面板（可拖曳分離）"))
        for dock in self.docks.values():
            pm.addAction(dock.toggleViewAction())
        pm.addSeparator()
        act(pm, T("重設版面"), self.reset_layout)
        m.addSeparator()
        self.lang_actions = {}
        lm = m.addMenu(LANG_MENU)
        for code, label in LANG_NAMES.items():
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(i18n.get_lang() == code)
            a.triggered.connect(lambda _c=False, c=code: self.switch_language(c))
            lm.addAction(a)
            self.lang_actions[code] = a
        self.theme_actions = {}
        tm = m.addMenu(T("主題"))
        for mode, label in (("system", T("跟隨系統")), ("light", T("淺色")), ("dark", T("深色"))):
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(self._theme_mode() == mode)
            a.triggered.connect(lambda _c=False, md=mode: self.switch_theme(md))
            tm.addAction(a)
            self.theme_actions[mode] = a
        self.size_actions = {}
        zm = m.addMenu(T("字體大小"))
        for key, label in (("small", T("小")), ("normal", T("標準")), ("large", T("大")), ("xlarge", T("特大"))):
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(theme.size_name() == key)
            a.triggered.connect(lambda _c=False, k=key: self.switch_size(k))
            zm.addAction(a)
            self.size_actions[key] = a
        self.name_actions = {}
        sub = m.addMenu(T("節點名稱顯示"))
        for mode, label in (("zh", T("中文")), ("en", "English"), ("both", T("中英對照"))):
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(node_mod.NAME_MODE == mode)
            a.triggered.connect(lambda _c=False, md=mode: self.set_name_mode(md))
            sub.addAction(a)
            self.name_actions[mode] = a

        m = mb.addMenu(T("說明"))
        act(m, T("操作與快捷鍵"), lambda: QMessageBox.information(self, T("操作與快捷鍵"), T(HELP_TEXT)))
        act(m, T("關於 SeeLab…"), self.show_about)

    # ---------- Run control ----------
    def run(self):
        self.runner.start_run()
        self._update_buttons()

    def step(self):
        self.runner.step()
        self._update_buttons()

    def stop(self):
        self.runner.stop_run()
        self._update_buttons()

    def toggle_run(self):
        """F5 and the run button: start the continuous run, or stop it when it is already running."""
        if self.runner.isRunning():
            self.stop()
        else:
            self.run()

    def about_text(self) -> str:
        """Version and folder facts a bug report needs; the dialog offers to copy them."""
        import platform
        from PyQt6.QtCore import PYQT_VERSION_STR
        from .. import __version__
        from ..core import node as nm
        return "\n".join([
            f"SeeLab {__version__}",
            T("節點數：{0}", len(nm.NODE_TYPES)),
            f"Python {platform.python_version()}　OpenCV {cv2.__version__}　PyQt {PYQT_VERSION_STR}",
            T("資料資料夾：{0}", appdata.app_home()),
            T("模型資料夾：{0}", appdata.model_dir()),
            T("授權：GPL-3.0-or-later，不提供任何擔保（見 LICENSE）"),         # the GPL asks interactive programs to say this
        ])

    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle(T("關於 SeeLab"))
        box.setText(self.about_text())
        copy = box.addButton(T("複製版本資訊"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if box.clickedButton() is copy:
            QGuiApplication.clipboard().setText(self.about_text())

    def arrange(self, only: bool | None = None):
        """Tidy the flow: only=None arranges the selected nodes when two or more are selected and everything otherwise, True the selected ones, False all."""
        n = self.canvas.auto_arrange(only)
        self.statusBar().showMessage(T("已整理 {0} 個節點的位置", n) if n else T("已經是整齊的了"), 4000)

    def browse_folder(self, delta: int):
        """Step to the previous / next image of a folder source (the selected one, else the first in the flow).
        Turns auto-advance off so the image stays put, wraps around at both ends, and shows the new image at once."""
        node = (self.selected if self.selected is not None and self.selected.TYPE == "folder"
                else next((n for n in self.graph.nodes.values() if n.TYPE == "folder"), None))
        if node is None:
            self.statusBar().showMessage(T("流程裡沒有「圖片資料夾」來源"), 4000)
            return
        total = node.count()
        if total == 0:                                    # never ran yet: run once so the folder is listed
            self.step()
            self.runner.wait()
            total = node.count()
            if total == 0:
                return
        current = node._idx + 1
        node.set_param("auto", False)
        node.set_param("index", (current - 1 + delta) % total + 1)
        self.panel.refresh_params()
        self._commit_soon()
        if not self.runner.isRunning():
            self.step()

    def toggle_run(self):
        self.stop() if self.runner.isRunning() else self.run()

    def auto_step(self):
        """After loading a flow, run one frame automatically so the result is visible at once; flows with hardware sources such as a camera do not run automatically (so opening a file does not grab the camera)."""
        if self.graph.nodes and not any(n.NEEDS_HARDWARE for n in self.graph.nodes.values()):
            QTimer.singleShot(0, self.step)

    def _on_runner_finished(self):
        self._update_buttons()

    def _update_buttons(self):
        running = self.runner.isRunning()
        self.btn_run.setText(T("停止（F5）") if running else T("執行（F5）"))
        self.btn_run.setToolTip(T("停止執行並關閉相機（F5，Shift+F5 也可以）") if running else T("連續執行流程（F5）"))
        self.btn_run.setIcon(self._icon_stop if running else self._icon_play)
        self.btn_run.setObjectName("" if running else "primary")                 # accent color only for "run"
        self.btn_run.style().unpolish(self.btn_run)
        self.btn_run.style().polish(self.btn_run)
        self.btn_step.setEnabled(not running)

    # ---------- Showing results ----------
    def _on_result(self, res: RunResult):
        self.last = res
        self.canvas.mark_errors(res.errors)
        self.canvas.set_timings(res.ms)
        self._refresh_preview()
        shown = self._display_node()
        if shown is not None:
            c = res.infos.get(shown.id, {}).get("count")
            self.trend.push(res.ms.get(shown.id, 0.0), c if isinstance(c, (int, float)) else None)
        total = sum(res.ms.values())
        self.lbl_run.setText(T("FPS {0:.0f}　全部節點 {1:.0f} ms", res.fps, total) if res.fps else T("全部節點 {0:.0f} ms", total))
        bad = [node_mod.title_of(type(self.graph.nodes[n])) for n, e in res.errors.items() if e and n in self.graph.nodes]
        self.lbl_err.setText(T("⚠ {0} 個節點出錯：{1}{2}　", len(bad), '、'.join(bad[:3]), '…' if len(bad) > 3 else '') if bad else "")
        if self.selected is not None and self.selected.id in res.infos:
            self.panel.update_status(res.infos[self.selected.id], res.errors.get(self.selected.id, ""), res.ms.get(self.selected.id))

    def _display_node(self):
        """Which node the preview shows: the selected one; with no selection, the last one in topological order."""
        if self.selected is not None and self.selected.id in self.graph.nodes:
            return self.selected
        order = self.graph.topo_order()
        return self.graph.nodes[order[-1]] if order else None

    def _no_image_reason(self, node, res: RunResult) -> str:
        """Why a node has nothing to show, in words a newcomer can act on; "" when none of the known reasons applies
        (for example a node whose outputs are numbers, which really has no picture).
        Order: own error -> unconnected required input -> an upstream node that failed."""
        name = node_mod.title_of(type(node))
        err = res.errors.get(node.id, "")
        if err:
            return T("{0}：出錯了　{1}", name, err.splitlines()[0][:120])
        connected = {dp for _s, _sp, d, dp in self.graph.edges if d == node.id}
        if any(i not in connected for i in range(node.REQUIRED)):
            return T("{0}：輸入埠還沒連線，從左邊節點的輸出埠拖一條線過來", name)
        seen, todo = set(), [node.id]
        while todo:                                    # walk upstream looking for the first failed node
            cur = todo.pop()
            for s, _sp, d, _dp in self.graph.edges:
                if d != cur or s in seen:
                    continue
                seen.add(s)
                if res.errors.get(s):
                    return T("{0}：上游節點「{1}」出錯了　{2}", name, node_mod.title_of(type(self.graph.nodes[s])),
                             res.errors[s].splitlines()[0][:120])
                todo.append(s)
        return ""

    def _refresh_preview(self):
        res, node = self.last, self._display_node()
        if res is None or node is None:
            return
        total = sum(res.ms.values())
        fps = T("　FPS {0:.0f}", res.fps) if res.fps else ""
        if self.btn_sample.isChecked() and node.SAMPLE:
            ins = res.inputs.get(node.id, [])
            src = next((v for v in ins if isinstance(v, np.ndarray)), None)
            self.preview.caption = T("{0}：輸入（取樣中，請框選目標）{1}", node_mod.title_of(type(node)), fps)
            self.preview.set_image(src)
            return
        cands = image_ports(node, res)
        labels = [c[0] for c in cands]
        old = [self.view_combo.itemText(i) for i in range(self.view_combo.count())]
        if labels != old:
            self.view_combo.blockSignals(True)
            keep = self.view_combo.currentText()
            self.view_combo.clear()
            self.view_combo.addItems(labels)
            out_prefix = T("輸出：")
            # An output that was missing (error, missing pack) and has just appeared must be shown, not hidden behind the "input" the user was stuck on
            appeared = any(l.startswith(out_prefix) for l in labels) and not any(l.startswith(out_prefix) for l in old)
            if keep in labels and not appeared:
                self.view_combo.setCurrentText(keep)
            self.view_combo.blockSignals(False)
        if not cands:
            self.preview.caption = self._no_image_reason(node, res) or T("{0}：沒有影像可顯示（看右側的文字結果）", node_mod.title_of(type(node)))
            self.preview.set_image(None)
            return
        idx = max(self.view_combo.currentIndex(), 0)
        label, img = cands[min(idx, len(cands) - 1)]
        compare = ""
        if self.btn_compare.isChecked() and label.startswith(T("輸出：")):
            before = next((im for lb, im in cands if lb.startswith(T("輸入："))), None)
            if before is not None:
                img, compare = side_by_side(before, img), T("（左：輸入　右：輸出）")
        self.preview.caption = T("{0}：{1}{2}　全部節點 {3:.0f} ms{4}", node_mod.title_of(type(node)), label, compare, total, fps)
        # The node should have an image output but produced none (it failed): say why instead of silently showing only its input
        if any(tp == "image" for _n, tp in node.OUTPUTS) and not any(lb.startswith(T("輸出：")) for lb in labels):
            reason = self._no_image_reason(node, res)
            if reason:
                self.preview.caption = T("{0}（目前先顯示輸入影像）", reason)
        self.preview.set_image(img)

    def _on_node_selected(self, node):
        self.selected = node
        self.trend.clear()                    # Node changed: the trend starts accumulating again
        self.panel.show_node(node)
        can_sample = node is not None and node.SAMPLE
        self.btn_sample.setEnabled(can_sample)
        self.btn_sample.setToolTip(T(node.SAMPLE_HINT) if can_sample else T("選取支援取樣的節點（例如 HSV 色彩篩選、樣板比對、目標追蹤）後可用"))
        if not can_sample and self.btn_sample.isChecked():
            self.btn_sample.setChecked(False)
        self._refresh_preview()
        if node is not None and self.last is not None:
            self.panel.update_status(self.last.infos.get(node.id, {}), self.last.errors.get(node.id, ""), self.last.ms.get(node.id))

    # ---------- Adding nodes and undo ----------
    def _add_from_toolbox(self, type_: str):
        """Add by double-click: with a selected node, put the new node to its right and connect it automatically, otherwise put it near the top-left of the canvas."""
        sel = self.selected if self.selected is not None and self.selected.id in self.graph.nodes else None
        pos = self.canvas.free_pos_right_of(sel) if sel else self.canvas.next_free_pos()
        if type_.startswith(FRAG_PREFIX):
            self.insert_module(type_[len(FRAG_PREFIX):], pos)
            return
        node = self.canvas.add_node_at(type_, pos, after=sel)
        self._hint_if_missing(type(node))
        self.prompt_missing_source()

    def _hint_if_missing(self, cls):
        """When a newly added node lacks a feature pack, say in the status bar where to install it."""
        miss = missing_requirements(cls)
        if miss:
            hint = plugin_catalog.hint_for_module(miss[0]) or T("缺少 Python 套件 {0}", miss[0])
            self.statusBar().showMessage(T("「{0}」需要額外功能：{1}", node_mod.title_of(cls), hint), 8000)

    # ---------- Quick add, custom modules, name display ----------
    def _fragments(self) -> dict[str, str]:
        return modules.list_fragments()

    def _pick_node(self, global_pos) -> str | None:
        """Pop up the quick-add window and return the chosen node type (tests can override this to return directly)."""
        return QuickAddPopup.pick(self, global_pos, self._fragments())

    def _quick_add(self, scene_pos, use_selection: bool):
        t = self._pick_node(QCursor.pos())
        if not t:
            return
        sel = self.selected if use_selection and self.selected is not None and self.selected.id in self.graph.nodes else None
        pos = self.canvas.free_pos_right_of(sel) if sel else QPointF(scene_pos)
        if t.startswith(FRAG_PREFIX):
            self.insert_module(t[len(FRAG_PREFIX):], pos)
            return
        node = self.canvas.add_node_at(t, pos, after=sel)
        self._hint_if_missing(type(node))
        self.prompt_missing_source()

    def insert_module(self, fname: str, pos=None):
        """Insert a whole custom module (flow fragment) into the current flow."""
        try:
            frag = modules.load_fragment(fname)
            ids = self.canvas.insert_fragment(frag, QPointF(pos) if pos is not None else self.canvas.next_free_pos())
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.warning(self, T("插入自訂模組失敗"), f"{type(e).__name__}: {e}")
            return []
        self.statusBar().showMessage(T("已插入自訂模組（{0} 個節點）", len(ids)), 4000)
        return ids

    def save_selection_as_module(self):
        """Save the selected nodes (with their connections and parameters) as a reusable custom module."""
        ids = self.canvas.selected_ids()
        if not ids:
            QMessageBox.information(self, T("存成自訂模組"), T("先在流程畫布選取要存的節點（框選或按住 Ctrl 點選）。"))
            return None
        name = self._ask_module_name()
        if not name:
            return None
        fname = modules.save_fragment(name, self.graph.fragment(ids))
        rows, self._pending_icon = getattr(self, "_pending_icon", None), None
        if rows:
            icon_store.save("fragment:" + fname, rows)                  # the icon painted in the dialog (none = the puzzle piece)
            node_icons.clear_cache()
        self.toolbox.refresh()
        self.center_plugins.refresh_custom()
        self.statusBar().showMessage(T("已存成自訂模組「{0}」，在模組庫的「自訂模組」分類裡", name), 6000)
        return fname

    def _ask_module_name(self) -> str:
        """The name (and, kept in self._pending_icon, the icon rows) from the "save as custom module" dialog; "" when cancelled."""
        dlg = ModuleInfoDialog(self)
        if not dlg.exec():
            return ""
        self._pending_icon = dlg.rows
        return dlg.edit.text().strip()

    def set_name_mode(self, mode: str):
        """Switch node name display (Chinese / English / bilingual); applied at once to the toolbox, canvas and parameter panel and saved to settings."""
        node_mod.NAME_MODE = mode
        appdata.set("name_mode", mode)
        for k, a in self.name_actions.items():
            a.setChecked(k == mode)
        self.toolbox.refresh()
        sel = self.selected.id if self.selected is not None else None
        self.canvas.rebuild()
        if sel in self.graph.nodes:
            self.canvas.select_node(sel)

    @staticmethod
    def _theme_mode() -> str:
        m = appdata.get("theme")
        return m if m in ("system", "light", "dark") else "system"

    def switch_theme(self, mode: str):
        """Light, dark, or follow Windows. The window is rebuilt (like a language switch) because some widgets copy colors when they are created."""
        if mode == self._theme_mode() and theme.name() == theme.resolve(mode):
            return
        appdata.set("theme", mode)
        from PyQt6.QtWidgets import QApplication
        theme.apply(QApplication.instance(), mode)
        self._rebuild_window()

    def switch_size(self, size: str):
        """Text size (small / normal / large / extra large). Everything that has a size follows it: menus, buttons, tables, node labels and node boxes."""
        if size == theme.size_name() or size not in theme.SIZES:
            return
        appdata.set("ui_size", size)
        from PyQt6.QtWidgets import QApplication
        theme.apply(QApplication.instance(), self._theme_mode(), size)
        self._rebuild_window()

    def _on_scheme_changed(self, *_):
        """Windows switched between light and dark while the program runs: follow it, unless the user picked a fixed theme."""
        if self._theme_mode() == "system" and theme.resolve("system") != theme.name():
            self.switch_theme("system")

    def _add_language_switch(self):
        """Two always-visible buttons "中文 | English" at the top-right corner of the tab bar (shown on every tab).
        The label of each button is written in its own language so it is readable whichever language is active."""
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 4, 10, 4)
        lay.setSpacing(6)
        self.lang_buttons = {}
        for code, label in LANG_NAMES.items():
            b = QPushButton(label)
            b.setCheckable(True)
            b.setChecked(i18n.get_lang() == code)
            b.setObjectName("lang")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip("Language")
            b.clicked.connect(lambda _c=False, c=code: self.switch_language(c) if c != i18n.get_lang() else None)
            lay.addWidget(b)
            self.lang_buttons[code] = b
        self.tabs.setCornerWidget(box, Qt.Corner.TopRightCorner)

    def switch_language(self, lang: str):
        """Switch the UI language: the whole window is rebuilt in the new language, and the flow, file name, undo history, selection and run settings are carried over unchanged.
        This guarantees that all text (menus, dialogs, node descriptions) switches and no old-language leftovers remain.
        """
        if lang == i18n.get_lang() or lang not in i18n.SUPPORTED:
            return
        if self.center_plugins.worker is not None and self.center_plugins.worker.isRunning():
            QMessageBox.information(self, T("切換語言"), T("擴充中心正在下載或安裝，完成後再切換語言。"))
            self.lang_actions[i18n.get_lang()].setChecked(True)
            return
        i18n.set_lang(lang)
        appdata.set("lang", lang)
        if node_mod.NAME_MODE != "both":                      # Node names follow the language; if the user chose the bilingual mode it is kept
            node_mod.NAME_MODE = lang
            appdata.set("name_mode", lang)
        self._rebuild_window()

    def _rebuild_window(self, keep_layout: bool = True):
        old_groups = self._group_windows()
        had_groups = bool(old_groups)
        # With bound panels (a live group window) the layout is not handed over: restoring it while the old group window still exists makes Qt crash
        # (access violation). The new window then opens with the default layout and the panels come out of their group. The next start still restores them.
        snap = self._snapshot() if keep_layout and not old_groups else None
        self.stop()
        self.runner.wait()
        new = MainWindow(self.graph)
        new.path, new._saved, new.history = self.path, self._saved, self.history
        new.ask_to_save, new.prompt_for_files, new.autosave_dir = self.ask_to_save, self.prompt_for_files, self.autosave_dir
        new.spin_fps.setValue(self.spin_fps.value())
        new.btn_freeze.setChecked(self.btn_freeze.isChecked())
        new.tabs.setCurrentIndex(self.tabs.currentIndex())
        new.restoreGeometry(self.saveGeometry())
        if snap:
            new._apply_snapshot(snap)
        new._update_title()
        new.show()
        self._hide_plain_panels()                                 # floating panels are windows of their own: take them away with the old window
        if self.selected is not None and self.selected.id in self.graph.nodes:
            new.canvas.select_node(self.selected.id)
        _KEEP.append(new)
        for t in (self._autosave_timer, self._dirty_timer, self._commit_timer):
            t.stop()
        self._switching = True                                  # When the old window closes, do not ask about unsaved changes and do not delete the autosave
        self.close()
        if had_groups:
            _GRAVE.append(self)                                     # Qt aborts when a window that owns a group window is destroyed: keep it, hidden, until the program ends
            for win in old_groups:                                  # the group window itself may be hidden (its panels must not be)
                win.hide()
        else:
            self.deleteLater()
        _KEEP[:] = [w for w in _KEEP if w is new or w is not self]
        return new

    def _on_plugins_changed(self):
        """After the Extension Center installs, removes or reloads something: redraw the toolbox (the missing-package hints change)."""
        self.toolbox.refresh()
        self.canvas.rebuild()                 # nodes of a pack that was just installed (or removed) lose (or get) their grey "not installed" cover

    def _fill_recent(self):
        self.menu_recent.clear()
        recent = [p for p in appdata.get("recent_files") if os.path.isfile(p)]
        for p in recent:
            a = QAction(os.path.basename(p), self)
            a.setToolTip(p)
            a.triggered.connect(lambda _c=False, p=p: self.open_path(p))
            self.menu_recent.addAction(a)
        if not recent:
            self.menu_recent.addAction(T("（沒有）")).setEnabled(False)

    def prompt_missing_source(self):
        """When the selected node is a source with no file or folder yet, open the Windows file dialog right away (people should not have to hunt for a "path" field)."""
        n = self.selected
        if self.prompt_for_files and n is not None and n.TYPE in ("file", "folder") and not n.params.get("path"):
            btn = self.panel.browse_buttons.get("path")
            if btn is not None:
                QTimer.singleShot(0, btn.click)

    def _commit(self):
        """Store the current flow as an undo snapshot (nothing is stored when it did not change)."""
        self._commit_timer.stop()
        self.history.commit(self._fingerprint())

    def _on_param_changed(self, node):
        self._commit_soon()
        if node.TYPE in ("file", "folder") and not self.runner.isRunning() and node.params.get("path"):
            self.step()                       # A file or folder was just chosen: run one frame right away so the picture shows without pressing run

    def _commit_soon(self):
        self._commit_timer.start()            # The timer restarts on every call: a continuous action stores only one snapshot after it stops

    def _on_graph_edited(self):
        """Structure changed (add, delete, connect, copy, disable): store a snapshot at once."""
        self._commit()
        self._refresh_preview()

    def _apply_state(self, state: str):
        """Replace the flow with the snapshot state (the selected node is kept, and if it was running it keeps running)."""
        sel = self.selected.id if self.selected is not None else None
        was_running, was_frozen = self.runner.isRunning(), self.btn_freeze.isChecked()
        self._swap_graph(Graph.from_dict(json.loads(state)), fit=False)
        self.btn_freeze.setChecked(was_frozen)          # Changing the flow clears the freeze, but undo must not touch it
        if sel in self.graph.nodes:
            self.canvas.select_node(sel)
        if was_running:
            self.run()
        else:
            self.auto_step()

    def undo(self):
        self._commit()                        # Put the pending continuous action into the history first, otherwise it would be skipped
        state = self.history.undo()
        if state is not None:
            self._apply_state(state)

    def redo(self):
        self._commit()
        state = self.history.redo()
        if state is not None:
            self._apply_state(state)

    # ---------- Freeze, disable, export, drag and drop ----------
    def _on_freeze_toggled(self, on: bool):
        self.graph.freeze_sources = on
        self.statusBar().showMessage(T("來源已凍結：沿用上一張畫面，可在這一張上調參") if on else T("已解除凍結"), 4000)

    def _on_bypass_changed(self, _node):
        self.canvas.rebuild()                 # rebuild keeps the selection
        self._on_graph_edited()

    def save_preview_image(self):
        """Save the image shown in the preview (for the before / after view, the whole side-by-side image) to a file."""
        img = self.preview._raw
        if img is None:
            QMessageBox.information(self, T("儲存預覽影像"), T("預覽裡還沒有影像，先按「單步除錯」。"))
            return
        path, _ = QFileDialog.getSaveFileName(self, T("儲存預覽影像"), T("預覽.png"), "PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        ext = os.path.splitext(path)[1].lower() or ".png"
        ok, buf = cv2.imencode(ext, img)          # Not imwrite: it cannot write paths that contain Chinese characters
        if not ok:
            QMessageBox.warning(self, T("儲存預覽影像"), T("無法編碼成 {0}", ext))
            return
        buf.tofile(path)
        self.statusBar().showMessage(T("已儲存 {0}", path), 5000)

    def export_results(self):
        """Export the result of the most recent frame of the node shown in the preview. JSON = all output ports; CSV = the first "boxes" output."""
        node, res = self._display_node(), self.last
        if node is None or res is None or node.id not in res.outputs:
            QMessageBox.information(self, T("匯出結果"), T("還沒有結果，先按「單步除錯」。"))
            return
        outs = res.outputs[node.id]
        path, _ = QFileDialog.getSaveFileName(self, T("匯出結果"), f"{node.id}.json", T("JSON (*.json);;CSV 框座標 (*.csv)"))
        if not path:
            return
        if path.lower().endswith(".csv"):
            boxes = next((v for (_, tp), v in zip(node.OUTPUTS, outs) if tp == "boxes" and v is not None), None)
            if boxes is None:
                QMessageBox.information(self, T("匯出結果"), T("{0} 沒有「框」輸出，請存成 JSON。", node_mod.title_of(type(node))))
                return
            with open(path, "w", encoding="utf-8-sig", newline="") as f:      # utf-8-sig: Excel opens Chinese text without garbling
                f.write(boxes_csv(boxes))
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(node_results(node, outs), f, ensure_ascii=False, indent=2)
        self.statusBar().showMessage(T("已匯出 {0}", path), 5000)

    def export_python(self):
        """File -> Export as Python script: the whole flow as a stand-alone script that needs only OpenCV and NumPy (core/pyexport.py).
        Nodes the exporter does not support are named in a message and left out of the script (their outputs are None)."""
        from ..core import pyexport
        if not self.graph.nodes:
            QMessageBox.information(self, T("匯出成 Python 腳本"), T("流程是空的，先加幾個節點。"))
            return
        res = pyexport.export(self.graph)
        base = os.path.splitext(os.path.basename(self.path))[0].replace(".seelab", "") if self.path else "flow"
        start = os.path.join(appdata.get("last_dir") or "", f"{base}_flow.py")
        path, _ = QFileDialog.getSaveFileName(self, T("匯出成 Python 腳本"), start, "Python (*.py)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(res.code)
        except OSError as e:
            QMessageBox.warning(self, T("匯出成 Python 腳本"), f"{type(e).__name__}: {e}")
            return
        appdata.set("last_dir", os.path.dirname(path))
        self.statusBar().showMessage(T("已匯出 {0}（{1} 個節點）", path, len(res.exported)), 8000)
        if res.skipped:
            names = "\n".join(f"- {node_mod.title_of(type(self.graph.nodes[nid]))} ({nid})" for nid, _t in res.skipped)
            QMessageBox.information(self, T("匯出成 Python 腳本"),
                                    T("已匯出，但下面 {0} 個節點不支援匯出（深度學習、追蹤等），腳本裡它們的輸出是 None，需要它們的節點不會執行：", len(res.skipped)) + "\n\n" + names)

    def export_flow_report(self):
        """Write an experiment report of the whole flow: every node, connection and parameter, the software versions,
        and the timings of the last run. For Markdown the preview image is saved next to it and referenced."""
        if not self.graph.nodes:
            QMessageBox.information(self, T("匯出流程參數"), T("流程是空的，先加幾個節點。"))
            return
        base = os.path.splitext(os.path.basename(self.path))[0].replace(".seelab", "") if self.path else "flow"
        path, _ = QFileDialog.getSaveFileName(self, T("匯出流程參數"), f"{base}_report.md", T("Markdown (*.md);;CSV (*.csv);;JSON (*.json)"))
        if not path:
            return
        last = {"ms": self.last.ms, "infos": self.last.infos, "errors": self.last.errors} if self.last is not None else None
        raw = self.preview._raw

        def save_preview(p):
            ok, buf = cv2.imencode(".png", raw)
            if ok:
                buf.tofile(p)                    # not imwrite: it cannot write paths with non-ASCII characters
        try:
            write_report(path, self.graph, last, save_preview if raw is not None else None,
                         os.path.basename(self.path) if self.path else "")
        except OSError as e:
            QMessageBox.warning(self, T("匯出流程參數"), f"{type(e).__name__}: {e}")
            return
        self.statusBar().showMessage(T("已匯出 {0}", path), 5000)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.handle_dropped_file(paths[0])
            e.acceptProposedAction()

    def open_media(self):
        """File menu twin of dragging an image or video onto the window; newcomers do not know they can drop files."""
        exts = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS | VIDEO_EXTS))
        start = appdata.get("last_dir") or ""
        f, _ = QFileDialog.getOpenFileName(self, T("開啟圖片或影片"), start, f"{T('圖片與影片')} ({exts})")
        if f:
            f = os.path.normpath(f)
            appdata.set("last_dir", os.path.dirname(f))
            self.handle_dropped_file(f)

    def handle_dropped_file(self, path: str):
        """A file dropped onto the window: project -> open; image or video -> set as the file source; model file -> fill the model parameter of the selected node."""
        ext = os.path.splitext(path)[1].lower()
        if path.lower().endswith(".json"):
            if self._confirm_discard():
                try:
                    g = Graph.load(path)
                except Exception as err:  # noqa: BLE001
                    QMessageBox.warning(self, T("開啟失敗"), f"{type(err).__name__}: {err}")
                    return
                self.set_graph(g, path)
                self.auto_step()
        elif ext in IMAGE_EXTS or ext in VIDEO_EXTS:
            if self.btn_freeze.isChecked():
                self.btn_freeze.setChecked(False)
            src = (self.selected if self.selected is not None and self.selected.TYPE == "file"
                   else next((n for n in self.graph.nodes.values() if n.TYPE == "file"), None))
            if src is None:
                src = self.canvas.add_node_at("file", self.canvas.next_free_pos())
            src.set_param("path", path)
            src.set_param("start", 0)
            self.panel.refresh_params()
            self._commit_soon()
            self.step()
        elif ext in MODEL_EXTS:
            n = self.selected
            if n is not None and any(p.key == "model" for p in n.PARAMS):
                n.set_param("model", path)
                self.panel.refresh_params()
                self._commit_soon()
                self.statusBar().showMessage(T("{0} 的模型已設為 {1}", node_mod.title_of(type(n)), os.path.basename(path)), 5000)
            else:
                self.statusBar().showMessage(T("先在流程圖選一個有「模型」參數的節點，再拖入模型檔"), 5000)
        else:
            self.statusBar().showMessage(T("不支援的檔案類型：{0}", ext or T("（無副檔名）")), 5000)

    # ---------- Sampling ----------
    def _on_sample_toggled(self, on: bool):
        self.sample_bar.setVisible(on)
        if on:
            self.sample_bar.reset()
        self.preview.set_sample_mode(on)
        self._refresh_preview()

    def _on_roi(self, x0: int, y0: int, x1: int, y1: int):
        self._apply_sample((x0, y0, x1, y1), None)

    def _on_mask(self, mask):
        """Confirm in the sampling toolbar: the painted target goes to the node, with its bounding box."""
        from ..core import sampling
        box = sampling.bbox(mask)
        if box is not None:
            self._apply_sample(box, mask)

    def open_trainer(self):
        """Tools -> Collect and train: datasets from video, training a HOG + SVM detector, and the nodes that use them."""
        from .trainer_dialog import TrainerDialog
        dlg = TrainerDialog(self)
        self._trainer_dialog = dlg
        dlg.exec()

    def _image_source_of_selected(self):
        """(node id, port) of the selected node's first image output, or None (nothing selected, or it makes no image)."""
        node = self.selected
        if node is None:
            return None
        for i, (_n, tp) in enumerate(node.OUTPUTS):
            if tp == "image":
                return node.id, i
        return None

    def add_collect_flow(self, dataset_name: str):
        """A tracker and a collector after the selected node: the tracker follows the target, the collector saves frames with its box (see core/nodes/collect.py)."""
        src = self._image_source_of_selected()
        frag = {"nodes": [{"id": "t", "type": "tracker", "params": {}, "pos": [0, 0]},
                          {"id": "c", "type": "collector", "params": {"dataset": dataset_name, "label": dataset_name}, "pos": [330, 0]}],
                "edges": [{"src": "t", "sport": 1, "dst": "c", "dport": 1}]}
        ids = self.canvas.insert_fragment(frag, self.canvas.next_free_pos())
        if src is not None:
            self.graph.connect(src[0], ids[0], 0, src[1])
            self.graph.connect(src[0], ids[1], 0, src[1])              # the collector saves the clean frame, not the tracker's annotated one
        self.canvas.rebuild()
        self._on_graph_edited()

    def add_trained_node(self, model: str):
        src = self._image_source_of_selected()
        frag = {"nodes": [{"id": "n", "type": "trained_target", "params": {"model": model}, "pos": [0, 0]}], "edges": []}
        ids = self.canvas.insert_fragment(frag, self.canvas.next_free_pos())
        if src is not None:
            self.graph.connect(src[0], ids[0], 0, src[1])
        self.canvas.rebuild()
        self._on_graph_edited()

    def _open_advisor(self):
        """"Analyze" in the sampling toolbar: the advisor tries recognition techniques on the painted target and offers the flows."""
        from ..core import advisor
        from .advisor_dialog import AdvisorDialog
        mask, img = self.preview.mask(), self.preview._raw
        if mask is None or img is None or not mask.any():
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            prof, sugg = advisor.suggest(img, mask)
        except ValueError as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.information(self, T("技術建議"), str(e))
            return
        finally:
            while QApplication.overrideCursor() is not None:
                QApplication.restoreOverrideCursor()
        self._advisor_source = self._source_of_selected()
        dlg = AdvisorDialog(self, prof, sugg)
        dlg.apply_requested.connect(self.apply_suggestion)
        self._advisor_dialog = dlg
        dlg.exec()

    def _source_of_selected(self):
        """(node id, output port) that feeds the first input of the selected node, or None."""
        node = self.selected
        if node is None:
            return None
        for s_, sp, d, dp in self.graph.edges:
            if d == node.id and dp == 0:
                return s_, sp
        return None

    def apply_suggestion(self, sug):
        """Add the advisor's flow next to the selected node and connect it to the same source."""
        from ..core import advisor
        src = getattr(self, "_advisor_source", None) or self._source_of_selected()
        ids = self.canvas.insert_fragment(sug.fragment, self.canvas.next_free_pos())
        advisor.connect_entries(self.graph, sug, ids, src[0] if src else None, src[1] if src else 0)
        self.canvas.rebuild()
        self._on_graph_edited()
        self.btn_sample.setChecked(False)
        self.statusBar().showMessage(T("已加入「{0}」流程（{1} 個節點）", sug.title, len(ids)), 6000)

    def _sample_source(self):
        """The first image the selected node received in the last run (what the preview shows while sampling), or None."""
        node = self.selected
        if node is None or self.last is None:
            return None
        return next((v for v in self.last.inputs.get(node.id, []) if isinstance(v, np.ndarray)), None)

    def _apply_sample(self, rect, mask):
        import inspect
        node = self.selected
        if node is None or not node.SAMPLE:
            return
        src = self._sample_source()
        if src is None:
            return
        try:
            if mask is not None and "mask" in inspect.signature(node.apply_sample).parameters:
                node.apply_sample(src, rect, mask)         # a custom node written for the old signature gets the box only
            else:
                node.apply_sample(src, rect)
        except Exception as e:  # noqa: BLE001  a failed sample (for example a box outside the picture) only shows a hint and must not crash the window
            QMessageBox.warning(self, T("取樣失敗"), f"{type(e).__name__}: {e}")
            return
        self.panel.refresh_params()
        self._commit_soon()
        self.btn_sample.setChecked(False)     # After one sample go back to the normal view and see the result at once

    # ---------- Saving and loading projects ----------
    def _fingerprint(self) -> str:
        return json.dumps(self.graph.to_dict(), sort_keys=True, ensure_ascii=False)

    def is_dirty(self) -> bool:
        return self._fingerprint() != self._saved

    def _update_title(self):
        name = os.path.basename(self.path) if self.path else T("未命名專案")
        title = f"SeeLab - {name}{' *' if self.is_dirty() else ''}"
        if self.windowTitle() != title:
            self.setWindowTitle(title)

    def _confirm_discard(self) -> bool:
        """Ask when there are unsaved changes; returns True when it is fine to continue (saved, or the user chose to discard)."""
        if not self.ask_to_save or not self.is_dirty():
            return True
        r = QMessageBox.question(self, T("尚未儲存"), T("目前的流程有未儲存的修改。要先儲存嗎？"),
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Save:
            self.save_project()
            return not self.is_dirty()
        return r == QMessageBox.StandardButton.Discard

    def save_project(self, save_as: bool = False):
        path = None if save_as else self.path
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, T("儲存專案"), self.path or "", FILE_FILTER)
            if not path:
                return
            if not path.endswith(".json"):
                path += ".seelab.json"
        self.graph.save(path)
        appdata.add_recent(path)
        self._remove_autosave()               # Delete using the old file name first (the name changes when an unnamed project is saved for the first time)
        self.path, self._saved = path, self._fingerprint()
        self._update_title()

    # ---------- Autosave ----------
    def _autosave_file(self) -> str:
        name = os.path.basename(self.path) if self.path else "untitled"      # The file name does not depend on the language, so the same autosave is found after a language switch
        return os.path.join(self.autosave_dir, f"{name}.autosave.seelab.json")

    def autosave(self) -> str | None:
        """Write an autosave when there are unsaved changes and return the file path; None when nothing changed. A write failure does not bother the user (it is retried next time)."""
        if not self.graph.nodes or not self.is_dirty():
            return None
        try:
            os.makedirs(self.autosave_dir, exist_ok=True)
            f = self._autosave_file()
            self.graph.save(f)
            return f
        except OSError:
            return None

    def _remove_autosave(self):
        try:
            os.remove(self._autosave_file())
        except OSError:
            pass

    def autosave_files(self) -> list[str]:
        try:
            return sorted(os.path.join(self.autosave_dir, f) for f in os.listdir(self.autosave_dir) if f.endswith(".autosave.seelab.json"))
        except OSError:
            return []

    def autosave_hint(self):
        n = len(self.autosave_files())
        if n:
            self.statusBar().showMessage(T("有 {0} 份自動存檔（上次可能沒正常關閉）：檔案 → 開啟自動存檔 可找回", n), 10000)

    def open_autosave(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, T("開啟自動存檔"), self.autosave_dir, FILE_FILTER)
        if path:
            self.load_autosave(path)

    def load_autosave(self, path: str):
        """Load an autosave; it is treated as unnamed and unsaved, so saving asks for a file name."""
        try:
            g = Graph.load(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, T("開啟失敗"), f"{type(e).__name__}: {e}")
            return
        self.set_graph(g)
        self._saved = ""                      # Different from anything saved -> the title gets *, and closing will ask
        self._update_title()
        self.auto_step()

    def open_project(self):
        if not self._confirm_discard():
            return
        start = os.path.dirname(self.path) if self.path else (appdata.get("last_dir") or "")
        path, _ = QFileDialog.getOpenFileName(self, T("開啟專案"), start, FILE_FILTER)
        if path:
            self.open_path(path, confirmed=True)

    def open_path(self, path: str, confirmed: bool = False):
        """Open the given project file (used by "recent files" and drag and drop)."""
        if not confirmed and not self._confirm_discard():
            return
        try:
            g = Graph.load(path)
        except Exception as e:  # noqa: BLE001  loading a file can fail in many ways; show them all in one place instead of crashing
            QMessageBox.warning(self, T("開啟失敗"), f"{type(e).__name__}: {e}")
            return
        appdata.add_recent(path)
        self.set_graph(g, path)
        self.auto_step()

    def new_project(self):
        if self._confirm_discard():
            self.set_graph(Graph())

    def load_template(self, i: int):
        if not self._confirm_discard():
            return
        try:
            g = TEMPLATES[i][2]()
        except Exception as e:  # noqa: BLE001  for example a missing sample image
            QMessageBox.warning(self, T("載入範例失敗"), f"{type(e).__name__}: {e}")
            return
        self.set_graph(g)
        gone = take_missing()
        if gone:
            self.statusBar().showMessage(T("缺範例素材 {0}，已改用內建圖；到「擴充中心 → 範例素材」下載就能看到真實效果", '、'.join(gone)), 10000)
        blank = [n for n in g.nodes.values() if n.TYPE == "file" and not n.params.get("path")]
        if blank and self.prompt_for_files:
            self.canvas.select_node(blank[0].id)          # Example whose source path is empty (your own video): open the file dialog right away
            self.prompt_missing_source()
        else:
            self.auto_step()

    def _swap_graph(self, g: Graph, fit: bool = True):
        """Replace the current flow (the file name, undo stack and unsaved baseline are left alone)."""
        self.stop()
        self.runner.wait()
        if layout_mod.overlaps(g):                    # saved with narrower nodes: arrange once so nothing hides behind something else
            layout_mod.apply_layout(g)
        self.graph, self.last, self.selected = g, None, None
        self.btn_freeze.setChecked(False)
        self.trend.clear()
        self.runner.set_graph(g)
        self.canvas.set_graph(g, fit=fit)
        self.panel.show_node(None)
        self.preview.set_image(None)
        self.preview.caption = T("按「單步除錯」或「執行流程」開始")
        self.lbl_run.setText(""); self.lbl_err.setText("")

    def set_graph(self, g: Graph, path: str | None = None):
        """Load a brand-new flow: clear the undo stack and reset the unsaved baseline."""
        self._swap_graph(g)
        self.path = path
        self._saved = self._fingerprint()
        self.history = History(self._saved)
        self._commit_timer.stop()
        self._update_title()

    def closeEvent(self, e):
        if getattr(self, "_switching", False):                # Language switch: the data was handed to the new window, only the cleanup is left here
            self._hide_plain_panels()
            self.stop()
            super().closeEvent(e)
            return
        if not self._confirm_discard():
            e.ignore()
            return
        self._remember_layout()                                # Next start opens with the same window size, position and panel arrangement
        self._hide_plain_panels()
        self.stop()
        self.center_plugins.wait_idle()       # If something is still downloading or installing in the background, abort it first (the downloaded part is kept and can resume next time)
        self._remove_autosave()               # Reaching this point means a normal close (saved or discarded), so the autosave is no longer needed
        super().closeEvent(e)
