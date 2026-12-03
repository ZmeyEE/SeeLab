"""SeeLab (image-recognition experiment bench): program entry point.

Usage:
    python main.py                      # start from the edge-detection example (sample image -> gray -> blur -> Canny)
    python main.py project.seelab.json  # open the given project
    python main.py --demo-image PATH    # example flow with an image as the source (to try it without a camera)
"""
import datetime
import os
import sys
import traceback

# In a windowed exe (no console) sys.stdout / sys.stderr are None and any library that prints would crash; replace them with the null device first
for _name in ("stdout", "stderr"):
    if getattr(sys, _name) is None:
        setattr(sys, _name, open(os.devnull, "w"))

from PyQt6.QtWidgets import QApplication, QMessageBox

from seelab.core import Graph
from seelab.core.demo import default_graph
from seelab.core.templates import build as build_template
from seelab.ui.main_window import MainWindow
from seelab.ui import icons, theme


def log_path() -> str:
    """The error log lives next to the program (next to the exe for the exe build, in the project folder when run from source)."""
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "錯誤記錄.txt")


def install_excepthook():
    """Handle uncaught exceptions: write them to the error log and show a dialog, then keep running.
    A windowed exe has no console, so without this a crash would leave the user with nothing to look at; PyQt6 aborts the program by default on an unhandled exception inside a slot.
    """
    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        try:
            with open(log_path(), "a", encoding="utf-8") as f:
                f.write(f"--- {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ---\n{text}\n")
        except OSError:
            pass
        if QApplication.instance() is not None:
            QMessageBox.critical(None, "發生錯誤", f"{etype.__name__}: {value}\n\n完整內容已寫入：{log_path()}")
    sys.excepthook = hook


def main(argv: list[str]) -> int:
    if argv[1:2] == ["--pip-worker"]:                # Installing packs from the exe: start the exe itself as a second process that runs the bundled pip (see plugins/installer.py)
        log = argv[argv.index("--log") + 1]
        sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)
        # pip's bundled distlib needs a "resource finder" at import time to read its own files, but it does not know PyInstaller's loader and fails with
        # "Unable to locate finder"; register the ordinary filesystem finder for it (collect_all already put those files on disk)
        import pip._vendor.distlib as _dl
        from pip._vendor.distlib import resources as _res
        _res.register_finder(_dl.__loader__, _res.ResourceFinder)     # Pass the loader INSTANCE; distlib takes its type itself
        from pip._internal.cli.main import main as pip_main
        return pip_main(argv[4:])
    if argv[1:2] == ["--install"]:                   # Headless install: SeeLab.exe --install ITEM_ID [LOG_FILE]; uses the same installer as the Extension Center
        from seelab import bootstrap
        from seelab.plugins import catalog, installer
        bootstrap.init()
        item = catalog.BY_ID.get(argv[2]) if len(argv) > 2 else None
        out = open(argv[3], "w", encoding="utf-8", buffering=1) if len(argv) > 3 else sys.stdout
        if item is None:
            print(f"不認得的項目：{argv[2:3]}；可用：{', '.join(catalog.BY_ID)}", file=out)
            return 2
        try:
            installer.install_item(item, lambda f, t: print(f"[{f:.0%}] {t}" if f >= 0 else f"[...] {t}", file=out), lambda s: print(s, file=out))
            print(f"完成：{item.title}（安裝後可用：{catalog.installed(item)}）", file=out)
            return 0
        except Exception as e:  # noqa: BLE001
            print(f"失敗：{type(e).__name__}: {e}", file=out)
            return 1
    if argv[1:2] == ["--selfcheck"]:                 # No window: run every node on one sample image and write a report (see seelab/selfcheck.py)
        from seelab import bootstrap
        from seelab.selfcheck import run
        bootstrap.init()
        return run(hardware="--hardware" in argv)         # --hardware also tries the real camera and screen once
    if argv[1:2] == ["-m"]:
        # Some library (Ultralytics' auto-install, for example) ran "<this exe> -m pip ..." as if the exe were a Python interpreter.
        # Opening a window for that would show a confusing error dialog; refuse quietly. Packs are installed from the Extension Center.
        if sys.stderr is not None:
            print("SeeLab.exe is not a Python interpreter; install packages from the Extension Center.", file=sys.stderr)
        return 1
    from PyQt6.QtCore import Qt
    # Windows display scaling of 125% / 150% would otherwise be rounded to 100% / 200% and look blurry or oversized; must be set before the QApplication exists
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    if sys.platform == "win32":
        try:                                           # Own taskbar identity: the taskbar shows the SeeLab icon and groups the windows under it (not under python.exe)
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ZmeyEE.SeeLab")
        except Exception:  # noqa: BLE001  cosmetic only
            pass
    app = QApplication(argv)
    app.setWindowIcon(icons.app_icon())
    install_excepthook()
    from seelab import bootstrap
    bad_modules = bootstrap.init()
    from seelab.core import appdata
    saved = appdata.get("theme")
    theme.apply(app, saved if saved in ("system", "light", "dark") else "system", appdata.get("ui_size"))      # follows the Windows color mode unless the user chose one
    args = app.arguments()[1:]
    if args[:1] == ["--demo-image"] and len(args) > 1:
        graph, path = default_graph(args[1]), None
    elif args:
        graph, path = Graph.load(args[0]), args[0]
    else:
        # First launch: start from the bundled edge-detection example so the preview shows a result at once
        # (a camera-only flow shows nothing until Run is pressed, and fails on a PC without a camera)
        graph, path = build_template(0), None
    win = MainWindow(graph)
    win.path = path
    win._update_title()
    win.prompt_for_files = True
    win.show()
    win.autosave_hint()
    if bad_modules:
        win.statusBar().showMessage(f"{bad_modules} 個自訂模塊載入失敗，到「擴充中心 → 自訂模塊」看原因", 10000)
    win.auto_step()                      # An image or project source runs one frame first so there is something to see right away; camera sources are not started automatically
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
