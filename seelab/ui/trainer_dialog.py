"""Collect and train: the window of the "Tools" menu for making your own target detector from video.

    1. "Add collection flow" puts a tracker and a collector after the selected source node. Sample the target on the tracker (paint it in the preview), run the video,
       switch the collector's "Collecting" on: every N-th frame is saved with the target's box into a dataset.
    2. Pick a dataset here and press "Train": a HOG + SVM detector (core/trainer.py) is trained in a background thread (the window stays usable) and its recall and
       precision on frames it never saw are shown. The model is saved by name.
    3. "Add detector node" puts a "trained target" node with that model after the selected node.
    The dataset can also be exported in the YOLO format to train a deep model with the Ultralytics pack.
"""
from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton,
                             QVBoxLayout)

from ..core import dataset, trainer
from ..core.i18n import T


class _TrainThread(QThread):
    log = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, ds_name: str, model_name: str):
        super().__init__()
        self.ds_name, self.model_name = ds_name, model_name

    def run(self):
        try:
            self.finished_ok.emit(trainer.train_hog_svm(self.ds_name, self.model_name, self.log.emit))
        except Exception as e:  # noqa: BLE001  any failure is reported in the window, never kills the program
            self.failed.emit(f"{type(e).__name__}: {e}")


class TrainerDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.thread_: _TrainThread | None = None
        self.setWindowTitle(T("蒐集與訓練"))
        self.resize(760, 560)
        lay = QVBoxLayout(self)
        intro = QLabel(T("1. 加入蒐集流程，框選／塗出目標，播放影片並打開「蒐集中」。　2. 在這裡選資料集訓練。　3. 加入偵測節點。"))
        intro.setWordWrap(True)
        lay.addWidget(intro)
        body = QHBoxLayout()
        left, right = QVBoxLayout(), QVBoxLayout()
        left.addWidget(QLabel(T("資料集")))
        self.ds_list = QListWidget()
        left.addWidget(self.ds_list, 1)
        for text, fn in ((T("加入蒐集流程"), self._add_flow), (T("匯出 YOLO 格式…"), self._export), (T("刪除資料集"), self._delete_ds)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, f=fn: f())
            left.addWidget(b)
        right.addWidget(QLabel(T("模型")))
        self.model_list = QListWidget()
        right.addWidget(self.model_list, 1)
        for text, fn in ((T("加入偵測節點"), self._add_node), (T("刪除模型"), self._delete_model)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, f=fn: f())
            right.addWidget(b)
        body.addLayout(left, 1)
        body.addLayout(right, 1)
        lay.addLayout(body, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel(T("模型名稱：")))
        self.model_name = QLineEdit()
        row.addWidget(self.model_name, 1)
        self.btn_train = QPushButton(T("開始訓練"))
        self.btn_train.setObjectName("primary")
        self.btn_train.clicked.connect(self._train)
        row.addWidget(self.btn_train)
        lay.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(200)
        lay.addWidget(self.log, 1)
        self.ds_list.currentItemChanged.connect(lambda cur, _p: self.model_name.setText(cur.data(Qt.ItemDataRole.UserRole) if cur else ""))
        self.refresh()

    def refresh(self):
        keep_ds = self._current_ds()
        self.ds_list.clear()
        for name, n in dataset.list_datasets().items():
            it = QListWidgetItem(T("{0}（{1} 張）", name, n))
            it.setData(Qt.ItemDataRole.UserRole, name)
            self.ds_list.addItem(it)
            if name == keep_ds:
                self.ds_list.setCurrentItem(it)
        self.model_list.clear()
        for m in trainer.list_models():
            it = QListWidgetItem(m)
            it.setData(Qt.ItemDataRole.UserRole, m)
            self.model_list.addItem(it)

    def _current_ds(self) -> str | None:
        it = self.ds_list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _current_model(self) -> str | None:
        it = self.model_list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _add_flow(self):
        self.win.add_collect_flow(self._current_ds() or "my_target")
        self.log.appendPlainText(T("已在流程裡加入「目標追蹤 → 樣本蒐集器」。先在追蹤節點塗出目標，再播放影片並打開「蒐集中」。"))

    def _delete_ds(self):
        name = self._current_ds()
        if name and QMessageBox.question(self, T("刪除資料集"), T("確定刪除資料集「{0}」？無法復原。", name)) == QMessageBox.StandardButton.Yes:
            dataset.delete(name)
            self.refresh()

    def _export(self):
        name = self._current_ds()
        if not name:
            return
        folder = QFileDialog.getExistingDirectory(self, T("選擇要匯出的資料夾"))
        if folder:
            try:
                path = dataset.export_yolo(name, folder)
            except ValueError as e:
                QMessageBox.warning(self, T("匯出失敗"), str(e))
                return
            self.log.appendPlainText(T("已匯出：{0}\n訓練（需 Ultralytics）：yolo detect train data=\"{0}\" model=yolov8n.pt", path))

    def _train(self):
        name, model = self._current_ds(), self.model_name.text().strip()
        if not name or not model:
            QMessageBox.information(self, T("蒐集與訓練"), T("先選一個資料集，並填模型名稱。"))
            return
        self.btn_train.setEnabled(False)
        self.log.appendPlainText(T("開始訓練「{0}」…", name))
        self.thread_ = _TrainThread(name, model)
        self.thread_.log.connect(self.log.appendPlainText)
        self.thread_.finished_ok.connect(self._trained)
        self.thread_.failed.connect(self._failed)
        self.thread_.start()

    def _trained(self, m: dict):
        self.btn_train.setEnabled(True)
        self.log.appendPlainText(T("完成。在沒訓練過的 {0} 張影格上：找到目標 {1:.0%}，框對的比例 {2:.0%}（誤框 {3} 個）。",
                                   m["frames"], m["recall"], m["precision"], m["false_positives"]))
        self.refresh()

    def _failed(self, msg: str):
        self.btn_train.setEnabled(True)
        self.log.appendPlainText(T("訓練失敗：{0}", msg))

    def _add_node(self):
        m = self._current_model() or self.model_name.text().strip()
        if m:
            self.win.add_trained_node(m)

    def _delete_model(self):
        m = self._current_model()
        if m:
            trainer.delete_model(m)
            self.refresh()

    def closeEvent(self, e):
        if self.thread_ is not None and self.thread_.isRunning():
            self.thread_.wait(60000)                      # let a running training finish: it writes the model file
        super().closeEvent(e)
