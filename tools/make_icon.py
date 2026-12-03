"""Write the SeeLab application icon: packaging/SeeLab.ico (used by PyInstaller for the exe) and packaging/SeeLab.png (256 px, for the README).

The picture is drawn in code (seelab/ui/icons.py: brand_image), so the window icon, the taskbar icon and the exe icon always match.
Usage: python tools/make_icon.py
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from PyQt6.QtWidgets import QApplication  # noqa: E402

from seelab.ui import icons  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "packaging")


def main() -> int:
    app = QApplication.instance() or QApplication([])
    ico = os.path.join(ROOT, "SeeLab.ico")
    with open(ico, "wb") as f:
        f.write(icons.ico_bytes())
    icons.brand_image(256).save(os.path.join(ROOT, "SeeLab.png"), "PNG")
    print("wrote", os.path.normpath(ico), os.path.getsize(ico), "bytes; and SeeLab.png")
    del app
    return 0


if __name__ == "__main__":
    sys.exit(main())
