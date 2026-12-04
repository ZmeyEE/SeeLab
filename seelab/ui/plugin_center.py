"""Extension Center: the tab that manages feature packs, models, sample assets and custom modules.

    Feature packs / models / sample assets   a table lists the items of plugins/catalog.py: name, description, size, license, status, with buttons "Install / Download, Remove, Website".
                             The website is the official source page of the item; the download URLs are official locations too (GitHub releases, Hugging Face, PyPI, Google's MediaPipe model store).
    Custom modules           left: the user's .py nodes (new from template, open folder, reload, view load errors); right: flow fragments saved with "Save as custom module".
    Progress bar below       shows progress and can cancel; pip output goes to the log box (the cause is visible when something fails).

Installing and downloading run in a background thread (Worker), one item at a time, so the UI does not freeze; when done the state refreshes and a changed signal is emitted (the toolbox updates with it).
Nothing is installed on its own: every action is triggered by the user pressing a button.
"Download everything" first shows what it will install (names and rough sizes) and asks; after a yes it works through the list one item at a time
(a failure does not stop the rest; Cancel stops after the current item), then shows a summary.
"""
import os
import threading

from PyQt6.QtCore import Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices
from PyQt6.QtWidgets import (QFileDialog, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QListWidgetItem,
                             QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QTabWidget, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from ..core import appdata
from ..core.node import NODE_TYPES, title_of
from ..plugins import catalog, installer, modules
from ..core.i18n import T
from . import theme

KIND_TABS = (("功能包", "pack"), ("模型", "model"), ("範例素材", "asset"))


class Worker(QThread):
    """Run one install or uninstall action in the background."""
    progress = pyqtSignal(float, str)
    log = pyqtSignal(str)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, item: catalog.Item, action: str):
        super().__init__()
        self.item, self.action = item, action
        self.cancel = threading.Event()

    def run(self):
        try:
            if self.action == "install":
                installer.install_item(self.item, lambda f, t: self.progress.emit(f, t), self.log.emit, self.cancel)
                self.finished_ok.emit(T("已安裝「{0}」", self.item.title))
            else:
                left = installer.uninstall_item(self.item, self.log.emit)
                if left:
                    self.failed.emit(T("有 {0} 個檔案刪不掉（可能正被使用中），請關閉程式後再試一次移除", len(left)))
                else:
                    self.finished_ok.emit(T("已移除「{0}」", self.item.title))
        except installer.Cancelled:
            self.failed.emit(T("已取消（已下載的部分保留，再按一次可續傳）"))
        except Exception as e:  # noqa: BLE001  every error must be shown to the user; the thread must not end silently
            self.failed.emit(f"{type(e).__name__}: {e}")


class PluginCenter(QWidget):
    changed = pyqtSignal()                     # Emitted after install, uninstall or reload of custom modules; the toolbox redraws on it
    open_fragment_requested = pyqtSignal(str)  # Reserved: insert into the current flow when a fragment is double-clicked

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker: Worker | None = None
        self.tables: dict[str, QTableWidget] = {}
        self.buttons: dict[str, tuple] = {}    # item.id -> (install button, remove button)
        self._queue: list[catalog.Item] = []   # "download everything": the items still to do
        self._queue_total, self._queue_done, self._queue_failed = 0, 0, []
        self._queue_cancelled = False

        # ----- Top: data locations -----
        self.lbl_home = QLabel(T("資料資料夾：{0}", appdata.app_home()))
        self.lbl_home.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_home.setStyleSheet(f"color: {theme.MUTED};")
        self.lbl_models = QLabel()
        self.btn_models = QPushButton(T("更改模型資料夾…"))
        self.btn_models.clicked.connect(self.change_model_dir)
        btn_open = QPushButton(T("開啟資料夾"))
        btn_open.clicked.connect(lambda: self._open_path(appdata.app_home()))
        top = QHBoxLayout()
        col = QVBoxLayout()
        col.addWidget(self.lbl_home)
        col.addWidget(self.lbl_models)
        top.addLayout(col, 1)
        top.addWidget(self.btn_models)
        top.addWidget(btn_open)
        self.btn_all = QPushButton(T("一鍵下載全部…"))
        self.btn_all.setObjectName("primary")
        self.btn_all.setToolTip(T("把還沒安裝的功能包、模型、範例素材一次裝完（先列出清單讓你確認）"))
        self.btn_all.clicked.connect(self.install_all)
        top.addWidget(self.btn_all)

        # ----- Middle: tabs -----
        self.inner = QTabWidget()
        for title, kind in KIND_TABS:
            self.tables[kind] = self._make_table(kind)
            self.inner.addTab(self.tables[kind], T(title))
        self.inner.addTab(self._make_custom_tab(), T("自訂模組"))

        # ----- Bottom: progress and log -----
        self.bar = QProgressBar()
        self.bar.setTextVisible(True)
        self.bar.setFormat("")
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.btn_cancel = QPushButton(T("取消"))
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(500)
        self.log_box.setFixedHeight(90)
        self.log_box.setPlaceholderText(T("安裝記錄"))
        prog = QHBoxLayout()
        prog.addWidget(self.bar, 1)
        prog.addWidget(self.btn_cancel)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        lay.addLayout(top)
        lay.addWidget(self.inner, 1)
        lay.addLayout(prog)
        lay.addWidget(self.lbl_status)
        lay.addWidget(self.log_box)
        self.refresh()

    # ---------- Tables ----------
    def _make_table(self, kind: str) -> QTableWidget:
        items = [i for i in catalog.ITEMS if i.kind == kind]
        t = QTableWidget(len(items), 6)
        t.setHorizontalHeaderLabels([T("名稱"), T("說明"), T("大小"), T("授權"), T("狀態"), T("操作")])
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        t.setWordWrap(True)
        h = t.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for c in (2, 3, 4):
            h.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)     # ResizeToContents ignores cell widgets, so the width is set from the buttons below
        btn_w = 0
        for r, it in enumerate(items):
            for c, text in enumerate((T(it.title), T(it.desc), T(it.size), T(it.license))):
                cell = QTableWidgetItem(text)
                cell.setToolTip(text)
                t.setItem(r, c, cell)
            t.setItem(r, 4, QTableWidgetItem(""))
            inst, rem, web = QPushButton(T("安裝") if kind == "pack" else T("下載")), QPushButton(T("移除")), QPushButton(T("官網"))
            inst.clicked.connect(lambda _c=False, i=it: self.start(i, "install"))
            rem.clicked.connect(lambda _c=False, i=it: self.confirm_remove(i))
            web.setToolTip(it.source)
            web.clicked.connect(lambda _c=False, u=it.source: QDesktopServices.openUrl(QUrl(u)))
            box = QWidget()
            hl = QHBoxLayout(box)
            hl.setContentsMargins(4, 2, 4, 2)
            for b in (inst, rem, web):
                hl.addWidget(b)
            t.setCellWidget(r, 5, box)
            btn_w = max(btn_w, box.sizeHint().width())               # English labels ("Remove", "Website") are wider than the Chinese ones
            t.setRowHeight(r, 56)
            self.buttons[it.id] = (inst, rem, r, kind)
        t.setColumnWidth(5, btn_w + 12)
        return t

    def refresh(self):
        """Update the status text and button availability of every row from the real install state."""
        busy = self.worker is not None and self.worker.isRunning()
        for it in catalog.ITEMS:
            inst, rem, r, kind = self.buttons[it.id]
            ok = catalog.installed(it)
            miss = catalog.missing_needs(it)
            clash = [o for o in it.exclusive if catalog.installed(catalog.BY_ID[o])]
            if busy and self.worker.item.id == it.id:
                text = T("處理中…")
            elif ok:
                text = T("已安裝") if kind == "pack" else T("已下載")
            elif clash:
                text = T("已裝另一版本（不能並存）")
            elif miss:
                text = T("需先安裝：") + T(" 或 ").join(T(catalog.BY_ID[m].title).split("（")[0].split(" (")[0] for m in miss)
            else:
                text = T("未安裝") if kind == "pack" else T("未下載")
            cell = self.tables[kind].item(r, 4)
            cell.setText(text)
            cell.setForeground(QColor(theme.OK if ok else theme.TEXT))          # theme colors: a fixed dark green was unreadable on the dark theme
            inst.setEnabled(not ok and not busy and not clash)
            rem.setEnabled(ok and not busy)
        self.lbl_models.setText(T("模型資料夾：{0}", catalog.model_root()))
        self.btn_cancel.setEnabled(busy)
        self.btn_all.setEnabled(not busy and bool(catalog.plan_install_all()[0]))
        self.refresh_custom()

    # ---------- Install and uninstall ----------
    def start(self, item: catalog.Item, action: str, from_queue: bool = False):
        if self.worker is not None and self.worker.isRunning():
            return
        if action == "install" and item.kind == "pack" and item.id == "ultralytics" and not from_queue:       # a queue was confirmed as a whole, with this reminder in its list
            r = QMessageBox.question(self, T("授權提醒"), T("Ultralytics 使用 AGPL-3.0 授權：用它做出的軟體若要對外散布，需要遵守 AGPL（或另外購買商業授權）。\n自己實驗使用沒有問題。要繼續安裝嗎？"))
            if r != QMessageBox.StandardButton.Yes:
                return
        self.log_box.clear()
        self.bar.setRange(0, 0)                # Show a back-and-forth "working" animation first, and switch to a percentage once progress arrives
        self.worker = Worker(item, action)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self.log_box.appendPlainText)
        self.worker.finished_ok.connect(lambda m: self._finish(m, True))
        self.worker.failed.connect(lambda m: self._finish(m, False))
        step = T("（{0}/{1}）", self._queue_done + len(self._queue_failed) + 1, self._queue_total) if from_queue else ""
        self.lbl_status.setText((T("安裝：") if action == "install" else T("移除：")) + item.title + step)
        self.worker.start()
        self.refresh()

    def confirm_remove(self, item: catalog.Item):
        r = QMessageBox.question(self, T("移除"), T("要移除「{0}」嗎？", item.title))
        if r == QMessageBox.StandardButton.Yes:
            self.start(item, "uninstall")

    def cancel(self):
        if self.worker is not None:
            self._queue_cancelled = bool(self._queue_total)        # during "download everything" it also drops the items that have not started
            self._queue.clear()
            self.worker.cancel.set()

    # ---------- Download everything ----------
    def install_all(self):
        """Ask, then install every item that is not installed yet, one after another."""
        if self.worker is not None and self.worker.isRunning():
            return
        todo, skipped = catalog.plan_install_all()
        if not todo:
            QMessageBox.information(self, T("一鍵下載全部"), T("全部都已經安裝好了。"))
            return
        lines = [f"- {T(i.title)}  {T(i.size)}" for i in todo]
        text = T("要安裝或下載以下 {0} 項嗎？", len(todo)) + "\n\n" + "\n".join(lines)
        text += "\n\n" + T("大小是大概的數字；PyTorch、模型加起來可能有數百 MB 到數 GB，需要網路，下載會花一些時間。中途可以按「取消」。")
        if any(i.id == "ultralytics" for i in todo):
            text += "\n\n" + T("Ultralytics 使用 AGPL-3.0 授權：用它做出的軟體若要對外散布，需要遵守 AGPL（或另外購買商業授權）。自己實驗使用沒有問題。")
        if skipped:
            text += "\n\n" + T("不會裝的：") + "\n" + "\n".join(f"・{T(i.title)}：{why}" for i, why in skipped)
        if QMessageBox.question(self, T("一鍵下載全部"), text) != QMessageBox.StandardButton.Yes:
            return
        self._queue = list(todo)
        self._queue_total, self._queue_done, self._queue_failed, self._queue_cancelled = len(todo), 0, [], False
        self.log_box.clear()
        self._next_in_queue()

    def _next_in_queue(self):
        if self._queue:
            self.start(self._queue.pop(0), "install", from_queue=True)
        else:
            self._queue_summary()

    def _queue_summary(self):
        total, done, failed = self._queue_total, self._queue_done, self._queue_failed
        self._queue_total = 0
        left = total - done - len(failed)
        text = T("完成：成功 {0} 項、失敗 {1} 項。", done, len(failed)) + (T("　取消，剩下 {0} 項沒做。", left) if left > 0 else "")
        if failed:
            text += "\n\n" + "\n".join(f"・{title}：{msg.splitlines()[0][:120]}" for title, msg in failed)
        self.lbl_status.setText(text.splitlines()[0])
        self.log_box.appendPlainText(text)
        QMessageBox.information(self, T("一鍵下載全部"), text)

    def _on_progress(self, frac: float, text: str):
        if frac < 0:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(frac * 1000))
        self.lbl_status.setText(text)

    def _finish(self, msg: str, ok: bool):
        self.bar.setRange(0, 1000)
        self.bar.setValue(1000 if ok else 0)
        self.lbl_status.setText(msg)
        self.log_box.appendPlainText(("✔ " if ok else "✘ ") + msg)
        item = self.worker.item if self.worker is not None else None
        if self.worker is not None:
            self.worker.wait()
        if self._queue_total and item is not None:
            if ok:
                self._queue_done += 1
            else:
                self._queue_failed.append((T(item.title), msg))
        self.refresh()
        self.changed.emit()
        if self._queue_total:                                    # one item of "download everything" is done: the next one (a failure does not stop the rest)
            QTimer.singleShot(0, self._next_in_queue if not self._queue_cancelled else self._queue_summary)

    def wait_idle(self):
        """Wait for the background work to end (for tests and when the window closes)."""
        if self.worker is not None:
            self.worker.cancel.set()
            self.worker.wait()

    # ---------- Model folder ----------
    def change_model_dir(self):
        d = QFileDialog.getExistingDirectory(self, T("選擇模型資料夾"), catalog.model_root())
        if d:
            appdata.set("model_dir", os.path.normpath(d))
            QMessageBox.information(self, T("模型資料夾"), T("已更改。節點的預設模型路徑在下次啟動後才會跟著換；已經設定好的節點不受影響。"))
            self.refresh()
            self.changed.emit()

    @staticmethod
    def _open_path(p: str):
        os.makedirs(p, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    # ---------- Custom modules ----------
    def _make_custom_tab(self) -> QWidget:
        w = QWidget()
        info = QLabel(T("兩種加新技術的方式：① 寫一個 .py（進階，按「新增模組」會產生範本）；② 不寫程式：在流程畫布選幾個節點 → 右鍵「存成自訂模組…」，之後從模組庫的「自訂模組」一次插入整段。"))
        info.setWordWrap(True)
        self.mod_list = QListWidget()
        self.frag_list = QListWidget()
        b_new, b_reload, b_folder, b_edit, b_del = (QPushButton(t) for t in (T("新增模組…"), T("重新載入"), T("開啟資料夾"), T("用編輯器開啟"), T("刪除")))
        b_new.clicked.connect(self.new_module)
        b_reload.clicked.connect(self.reload_modules)
        b_folder.clicked.connect(lambda: self._open_path(modules.modules_dir()))
        b_edit.clicked.connect(self.edit_module)
        b_del.clicked.connect(self.delete_module)
        left = QVBoxLayout()
        left.addWidget(QLabel(T("程式模組（.py）")))
        left.addWidget(self.mod_list, 1)
        row = QHBoxLayout()
        for b in (b_new, b_edit, b_reload, b_folder, b_del):
            row.addWidget(b)
        left.addLayout(row)
        fb_folder, fb_del, fb_rename = QPushButton(T("開啟資料夾")), QPushButton(T("刪除")), QPushButton(T("改名"))
        fb_folder.clicked.connect(lambda: self._open_path(modules.fragments_dir()))
        fb_del.clicked.connect(self.delete_fragment)
        fb_rename.clicked.connect(self.rename_fragment)
        right = QVBoxLayout()
        right.addWidget(QLabel(T("流程片段（存成自訂模組）")))
        right.addWidget(self.frag_list, 1)
        r2 = QHBoxLayout()
        for b in (fb_rename, fb_folder, fb_del):
            r2.addWidget(b)
        right.addLayout(r2)
        lw, rw = QWidget(), QWidget()
        lw.setLayout(left)
        rw.setLayout(right)
        sp = QSplitter()
        sp.addWidget(lw)
        sp.addWidget(rw)
        lay = QVBoxLayout(w)
        lay.addWidget(info)
        lay.addWidget(sp, 1)
        return w

    def refresh_custom(self):
        self.mod_list.clear()
        d = modules.modules_dir()
        for f in sorted(os.listdir(d)):
            if not f.endswith(".py"):
                continue
            err = modules.last_errors.get(f)
            types = modules._loaded.get(f, [])
            it = QListWidgetItem(T("{0}　", f) + (T("⚠ 載入失敗：{0}", err) if err else T("、").join(title_of(NODE_TYPES[t]) for t in types if t in NODE_TYPES) or T("（沒有節點）")))
            it.setData(Qt.ItemDataRole.UserRole, f)
            if err:
                it.setToolTip(err)
            self.mod_list.addItem(it)
        self.frag_list.clear()
        for fname, label in modules.list_fragments().items():
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, fname)
            self.frag_list.addItem(it)

    def new_module(self):
        title, ok = QInputDialog.getText(self, T("新增自訂模組"), T("模組中文名稱（例如：我的濾鏡）："))
        if not ok or not title.strip():
            return
        title_en, ok = QInputDialog.getText(self, T("新增自訂模組"), T("English name（習慣英文搜尋的人用，可留空）："))
        if not ok:
            return
        path = modules.new_module_file(title.strip(), title_en.strip())
        self.reload_modules()
        self.lbl_status.setText(T("已建立 {0}；用編輯器改完後按「重新載入」。", path))
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _selected_module(self) -> str | None:
        it = self.mod_list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def edit_module(self):
        f = self._selected_module()
        if f:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.join(modules.modules_dir(), f)))

    def delete_module(self):
        f = self._selected_module()
        if f and QMessageBox.question(self, T("刪除"), T("要刪除 {0} 嗎？", f)) == QMessageBox.StandardButton.Yes:
            os.remove(os.path.join(modules.modules_dir(), f))
            self.reload_modules()

    def reload_modules(self):
        res = modules.load_user_modules()
        self.refresh_custom()
        n = sum(len(v) for v in res.values())
        bad = len(modules.last_errors)
        self.lbl_status.setText(T("已重新載入：{0} 個自訂節點", n) + (T("，{0} 個檔案載入失敗（看清單的警告）", bad) if bad else ""))
        self.changed.emit()

    def _selected_fragment(self) -> str | None:
        it = self.frag_list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def delete_fragment(self):
        f = self._selected_fragment()
        if f and QMessageBox.question(self, T("刪除"), T("要刪除這個自訂模組嗎？")) == QMessageBox.StandardButton.Yes:
            modules.delete_fragment(f)
            self.refresh_custom()
            self.changed.emit()

    def rename_fragment(self):
        f = self._selected_fragment()
        if not f:
            return
        frag = modules.load_fragment(f)
        name, ok = QInputDialog.getText(self, T("改名"), T("新名稱："), text=frag.get("name", ""))
        if ok and name.strip():
            frag["name"] = name.strip()
            modules.delete_fragment(f)
            modules.save_fragment(name.strip(), {k: v for k, v in frag.items() if k != "name"})
            self.refresh_custom()
            self.changed.emit()
