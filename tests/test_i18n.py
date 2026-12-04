"""Language switch tests.

Covers: translation tables are complete and consistent, no user-visible string was forgotten (lint), the whole
UI shows no Chinese in English mode, logic that depends on translated text still works in English mode, and
switching language keeps the flow, history and selection.
Run: python -m unittest tests.test_i18n -v
"""
import os
import re
import sys
import tempfile
import unittest

import cv2
from PyQt6.QtWidgets import QPushButton
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TMP = tempfile.mkdtemp(prefix="seelab_i18n_")
try:
    from tests import _env
except ImportError:                                       # run as `python -m unittest discover -s tests`
    import _env
_env.isolate_home(os.path.join(TMP, "home"))
from seelab import bootstrap                                  # noqa: E402
from seelab.core import Graph, NODE_TYPES, appdata, i18n      # noqa: E402
from seelab.core import node as node_mod                      # noqa: E402

CJK = re.compile(r"[㐀-鿿＀-￯　-〿]")
bootstrap.init()
i18n.set_lang("zh")
node_mod.NAME_MODE = "zh"


def placeholders(s: str):
    return sorted(re.findall(r"\{\d*[^}]*\}", s))


class TranslationTableTest(unittest.TestCase):
    def test_every_key_has_english_and_placeholders_match(self):
        import i18n_keys
        keys = i18n_keys.all_keys()
        missing = [k for k in keys if not i18n.EN.get(k, "").strip()]
        self.assertEqual(missing, [], f"{len(missing)} strings have no English; run tools/i18n_keys.py")
        for zh, where in keys.items():
            en = i18n.EN[zh]
            self.assertEqual(placeholders(zh), placeholders(en), f"placeholder mismatch at {where}: {zh!r}")

    def test_english_values_contain_no_chinese_except_examples(self):
        allowed = {"我的濾鏡"}                                    # an example name quoted inside a prompt
        for zh, en in i18n.EN.items():
            stripped = en
            for a in allowed:
                stripped = stripped.replace(a, "")
            self.assertIsNone(CJK.search(stripped), f"{zh!r} -> {en!r}")

    def test_no_orphan_keys(self):
        """Keys that are no longer used anywhere would silently rot; keep the tables tidy."""
        import i18n_keys
        keys = i18n_keys.all_keys()
        orphans = [k for k in i18n.EN if k not in keys]
        self.assertEqual(orphans, [], f"{len(orphans)} unused translation keys")

    def test_T_behaviour(self):
        try:
            i18n.set_lang("zh")
            self.assertEqual(i18n.T("共 {0} 個", 3), "共 3 個")
            i18n.set_lang("en")
            self.assertEqual(i18n.T("共 {0} 個", 3), "{0} total".format(3))
            self.assertEqual(i18n.T("這句沒有翻譯"), "這句沒有翻譯")          # missing keys fall back to the original text
            self.assertEqual(i18n.T("已整理 {0} 個節點的位置", 5), "Arranged 5 nodes")
        finally:
            i18n.set_lang("zh")

    def test_language_resolution_order(self):
        old_env, old_set = os.environ.get("SEELAB_LANG"), appdata.get("lang")
        try:
            os.environ.pop("SEELAB_LANG", None)
            appdata.set("lang", "en")
            self.assertEqual(bootstrap.resolve_language(), "en")
            os.environ["SEELAB_LANG"] = "zh"                          # environment variable wins over the setting
            self.assertEqual(bootstrap.resolve_language(), "zh")
            os.environ.pop("SEELAB_LANG")
            appdata.set("lang", "")
            self.assertEqual(bootstrap.resolve_language(), "en")        # nothing chosen yet: English
        finally:
            appdata.set("lang", old_set)
            if old_env is not None:
                os.environ["SEELAB_LANG"] = old_env


class LintTest(unittest.TestCase):
    """Re-run the wrapping tool in dry-run mode: if it would still wrap something, a user-visible string was missed."""

    FILES = ["ui", "plugins/installer.py", "plugins/modules.py", "core/graph.py", "core/report.py", "core/nodes"]
    ALLOW = {"selfcheck.py"}                                         # developer-facing diagnostics, not UI

    def test_no_unwrapped_user_visible_chinese(self):
        import i18n_wrap
        root = os.path.join(os.path.dirname(__file__), "..", "seelab")
        pending = []
        for entry in self.FILES:
            p = os.path.join(root, entry)
            paths = [p] if p.endswith(".py") else [os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f.endswith(".py")]
            for path in paths:
                if os.path.basename(path) in self.ALLOW:
                    continue
                edits, _skipped = i18n_wrap.process(os.path.abspath(path), dry=True)
                pending += [(os.path.relpath(path, root), ln) for _s, _e, _n, ln in edits]
        self.assertEqual(pending, [], "user-visible Chinese strings not wrapped in T(): run tools/i18n_wrap.py")


class UiBase(unittest.TestCase):
    LANG = "zh"

    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        from seelab.ui.theme import GLOBAL_STYLE
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyleSheet(GLOBAL_STYLE)

    def setUp(self):
        from seelab.ui.main_window import MainWindow
        i18n.set_lang(self.LANG)
        node_mod.NAME_MODE = self.LANG
        p = os.path.join(TMP, "u.png")
        cv2.imencode(".png", np.full((60, 80, 3), 80, np.uint8))[1].tofile(p)
        g = Graph()
        g.add_node("file", "src", {"path": p}, (0, 0))
        g.add_node("blur", "b", pos=(300, 0))
        g.add_node("canny", "c", pos=(600, 0))
        g.connect("src", "b"); g.connect("b", "c")
        self.win = MainWindow(g)
        self.win.ask_to_save = False
        self.win.autosave_dir = os.path.join(TMP, "auto")
        self.win.resize(1300, 800)
        self.win.show()

    def tearDown(self):
        from seelab.ui import main_window
        for w in list(main_window._KEEP):
            w.ask_to_save = False
            w._switching = True
            w.close()
        main_window._KEEP.clear()
        self.win.close()
        i18n.set_lang("zh")
        node_mod.NAME_MODE = "zh"

    def run_once(self):
        self.win.step()
        self.win.runner.wait()
        self.app.processEvents()


def all_visible_text(win):
    """Every text a user can see or hover over in the window: labels, buttons, menus, tabs, tables, trees, tooltips."""
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import (QAbstractButton, QGroupBox, QLabel, QLineEdit, QTableWidget, QTabWidget, QTreeWidget, QWidget)
    out = []
    for w in win.findChildren(QWidget):
        if isinstance(w, QLabel):
            out.append(("label", w.text()))
        if isinstance(w, QAbstractButton):
            out.append(("button", w.text()))
        if isinstance(w, QGroupBox):
            out.append(("group", w.title()))
        if isinstance(w, QLineEdit):
            out.append(("placeholder", w.placeholderText()))
        if isinstance(w, QTabWidget):
            out += [("tab", w.tabText(i)) for i in range(w.count())]
        if isinstance(w, QTableWidget):
            out += [("header", w.horizontalHeaderItem(c).text()) for c in range(w.columnCount())]
            out += [("cell", w.item(r, c).text()) for r in range(w.rowCount()) for c in range(w.columnCount()) if w.item(r, c)]
        if isinstance(w, QTreeWidget):
            stack = [w.topLevelItem(i) for i in range(w.topLevelItemCount())]
            while stack:
                it = stack.pop()
                out += [("tree", it.text(0)), ("tree-tip", it.toolTip(0))]
                stack += [it.child(i) for i in range(it.childCount())]
        out.append(("tooltip", w.toolTip()))
    from PyQt6.QtWidgets import QComboBox, QGraphicsTextItem
    for w in win.findChildren(QComboBox):
        out += [("combo", w.itemText(i)) for i in range(w.count())]
    out.append(("preview-caption", win.preview.caption))
    for it in win.canvas._scene.items():                       # text drawn inside the canvas (node titles, port labels, timings)
        if isinstance(it, QGraphicsTextItem):
            out.append(("canvas-text", it.toPlainText()))
        if it.toolTip():
            out.append(("canvas-tip", it.toolTip()))
    for a in win.findChildren(QAction):
        out += [("action", a.text()), ("action-tip", a.toolTip()), ("status-tip", a.statusTip())]
    return [(k, t) for k, t in out if t]


ALLOWED_CJK = {"中文", "語言 / Language"}                          # language names are always shown in their own language
PATH_IN_TEXT = re.compile(r"[A-Za-z]:[\\/]\S*")                        # file paths are user data, not UI text (a folder name may contain Chinese)


def has_ui_chinese(text: str) -> bool:
    return bool(CJK.search(PATH_IN_TEXT.sub("", text)))


class EnglishModeTest(UiBase):
    LANG = "en"

    def test_whole_window_has_no_chinese(self):
        self.run_once()
        self.win.canvas.select_node("b")
        self.app.processEvents()
        bad = [(k, t) for k, t in all_visible_text(self.win) if has_ui_chinese(t) and t not in ALLOWED_CJK]
        self.assertEqual(bad, [], "Chinese text visible in English mode")

    def test_every_tab_and_every_node_panel_is_english(self):
        bad = []
        for t, cls in sorted(NODE_TYPES.items()):
            if t.startswith("custom_"):
                continue
            g = Graph()
            g.add_node(t, "n")
            self.win.set_graph(g)
            self.win.canvas.select_node("n")
            self.app.processEvents()
            bad += [(t, k, x) for k, x in all_visible_text(self.win) if has_ui_chinese(x) and x not in ALLOWED_CJK]
        self.assertEqual(bad, [])
        self.win.tabs.setCurrentIndex(1)
        for i in range(self.win.center_plugins.inner.count()):
            self.win.center_plugins.inner.setCurrentIndex(i)
        bad = [(k, t) for k, t in all_visible_text(self.win) if has_ui_chinese(t) and t not in ALLOWED_CJK]
        self.assertEqual(bad, [])

    def test_extension_center_buttons_are_not_clipped_in_english(self):
        """The Remove / Website buttons were cut off ("Remove" shown as "Remove" with its edges missing) because the column ignored the buttons' width."""
        self.win.tabs.setCurrentIndex(1)
        self.app.processEvents()
        clipped = []
        for table in self.win.center_plugins.tables.values():
            for r in range(table.rowCount()):
                for b in table.cellWidget(r, 5).findChildren(QPushButton):
                    if b.width() < b.sizeHint().width():
                        clipped.append((b.text(), b.width(), b.sizeHint().width()))
        self.assertEqual(clipped, [])

    def test_node_titles_and_search_in_english(self):
        from seelab.core.catalog import search
        self.assertEqual(node_mod.title_of(NODE_TYPES["canny"]), "Canny edge detector")
        self.assertIn("canny", [c.TYPE for c in search("edge")])
        # the description is searchable in English too (the Chinese source is translated before matching)
        self.assertIn("cvtcolor", [c.TYPE for c in search("color space")])

    def test_status_and_error_messages_are_english(self):
        g = Graph()
        g.add_node("file", "s", {"path": os.path.join(TMP, "missing.png")})
        self.win.set_graph(g)
        self.run_once()
        self.assertIn("seelab", self.win.windowTitle().lower())
        err = self.win.graph.nodes["s"].error
        self.assertIsNone(CJK.search(err), err)
        self.assertIn("⚠", self.win.lbl_err.text())
        self.assertIsNone(CJK.search(self.win.lbl_err.text()), self.win.lbl_err.text())

    def test_compare_view_logic_survives_translation(self):
        self.win.canvas.select_node("c")
        self.win.btn_compare.setChecked(True)
        self.run_once()
        self.assertIn("left: input", self.win.preview.caption)
        self.assertEqual(self.win.preview._raw.shape[1], 80 * 2 + 6)

    def test_info_text_and_help_in_english(self):
        g = Graph()
        g.add_node("file", "s", {"path": os.path.join(TMP, "u.png")})
        g.add_node("threshold", "t"); g.add_node("contours", "n")
        g.connect("s", "t"); g.connect("t", "n"); g.connect("s", "n", 1)
        self.win.set_graph(g)
        self.run_once()
        text = self.win.graph.nodes["n"].info.get("text", "")
        self.assertIsNone(CJK.search(text), text)
        self.assertIsNone(CJK.search(i18n.T(__import__("seelab.ui.main_window", fromlist=["x"]).HELP_TEXT)))


class SwitchLanguageTest(UiBase):
    LANG = "zh"

    def test_switch_with_floating_closed_and_tabbed_panels_keeps_the_layout(self):
        from seelab.ui import main_window
        w = self.win
        w.reset_layout()                                                 # an earlier test may have left a layout in the settings
        w.docks["canvas"].setFloating(True)
        w.docks["trend"].close()
        w.editor.tabifyDockWidget(w.docks["params"], w.docks["toolbox"])
        self.app.processEvents()
        w.switch_language("en")
        self.app.processEvents()
        new = main_window._KEEP[-1]
        self.assertIsNot(new, w)
        self.assertTrue(new.docks["canvas"].isFloating())                # a panel that floats alone stays out of the window after the switch
        self.assertTrue(new.docks["trend"].isHidden())
        self.assertIn("1", new.btn_panels.text())                        # one panel is still counted as closed
        self.assertTrue(all(d.isHidden() for d in w.docks.values()))      # the old window's panels are gone, no orphan windows

    def test_switch_keeps_flow_history_selection_and_persists(self):
        from seelab.ui import main_window
        w = self.win
        w.canvas.select_node("b")
        w.graph.nodes["b"].set_param("ksize", 9)
        w._commit()
        history, graph, path = w.history, w.graph, w.path
        self.assertIn("SeeLab", w.windowTitle())
        w.switch_language("en")
        new = main_window._KEEP[-1]
        self.assertIsNot(new, w)
        self.assertEqual(i18n.get_lang(), "en")
        self.assertEqual(appdata.get("lang"), "en")
        self.assertIs(new.graph, graph)                                  # same flow object, nothing lost
        self.assertIs(new.history, history)
        self.assertEqual(new.path, path)
        self.assertEqual(new.selected.id, "b")
        self.assertIn("Untitled", new.windowTitle())
        self.assertEqual(new.graph.nodes["b"].params["ksize"], 9)
        self.assertTrue(new.lang_actions["en"].isChecked())
        self.assertFalse(new.lang_actions["zh"].isChecked())
        # undo still works in the new window
        new.undo()
        self.assertNotEqual(new.graph.nodes["b"].params["ksize"], 9)
        new.redo()
        new.switch_language("zh")                                        # and back
        self.assertEqual(i18n.get_lang(), "zh")
        self.assertIn("未命名", main_window._KEEP[-1].windowTitle())
        self.assertEqual(node_mod.NAME_MODE, "zh")

    def test_switch_is_blocked_while_installing_and_name_mode_both_is_kept(self):
        from seelab.ui import main_window
        w = self.win
        node_mod.NAME_MODE = "both"
        w.switch_language("en")
        self.assertEqual(node_mod.NAME_MODE, "both")                    # the user's explicit choice is not overridden
        new = main_window._KEEP[-1]
        new.center_plugins.worker = type("W", (), {"isRunning": lambda self: True})()
        from PyQt6.QtWidgets import QMessageBox
        shown = []
        orig = QMessageBox.information
        QMessageBox.information = staticmethod(lambda *a, **k: shown.append(a[2]))
        try:
            new.switch_language("zh")
        finally:
            QMessageBox.information = orig
            new.center_plugins.worker = None
        self.assertEqual(i18n.get_lang(), "en")                          # still English
        self.assertTrue(shown)

    def test_menu_has_language_entries(self):
        labels = {a.text() for a in self.win.lang_actions.values()}
        self.assertEqual(labels, {"中文", "English"})

    def test_corner_buttons_switch_language_and_show_current(self):
        """The always-visible buttons at the top-right of the tab bar mirror the menu: they show the current language and switch on click."""
        from seelab.ui import main_window
        w = self.win
        self.assertEqual(set(w.lang_buttons), {"zh", "en"})
        self.assertTrue(w.lang_buttons["zh"].isChecked() and not w.lang_buttons["en"].isChecked())
        self.assertIsNotNone(w.tabs.cornerWidget())
        w.lang_buttons["en"].click()
        new = main_window._KEEP[-1]
        self.assertEqual(i18n.get_lang(), "en")
        self.assertTrue(new.lang_buttons["en"].isChecked() and not new.lang_buttons["zh"].isChecked())
        new.lang_buttons["en"].click()                                   # clicking the current language does nothing
        self.assertIs(main_window._KEEP[-1], new)


if __name__ == "__main__":
    unittest.main()
