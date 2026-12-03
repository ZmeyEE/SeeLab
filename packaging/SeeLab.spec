# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: package SeeLab as a one-folder exe (onedir). The exe contains only the "core".

Usage (from the project folder):  packaging/build_exe.bat
Output: dist/SeeLab/SeeLab.exe

Design: the exe is only the entry point; it holds the UI, basic image processing (PyQt6, numpy, OpenCV, mss, Pillow) and pip.
    MediaPipe, OCR, barcodes, scikit-image, tracking and counting, PyTorch, Ultralytics, Transformers and so on are never bundled;
    the user downloads them with one click in the "Extension Center" tab into data/plugins/site-packages (installed by the bundled pip);
    model files and sample assets are downloaded from their official sources in the Extension Center too. This keeps the exe small, the build fast and distribution light.
    Nodes whose pack is missing are still shown and tell the user "install XX in the Extension Center".

Trade-offs:
    onedir instead of onefile: onefile unpacks itself on every start; onedir starts fast and is easier to debug.
    pip is bundled: the exe has no separate Python, so installing a pack starts the exe itself as a second process that runs the bundled pip (see --pip-worker in main.py).
    The Haar cascade .xml files are OpenCV data files and must be collected separately (otherwise the Haar node cannot find its file).
shortcut: the exclude list is hand-written; when a new dependency becomes part of the core, remove it from EXCLUDES and verify with SeeLab.exe --selfcheck.
"""
from PyInstaller.utils.hooks import collect_all, collect_data_files

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))     # SPECPATH is provided by PyInstaller: the folder that contains this spec file

# All of these are downloaded from the Extension Center instead (the packs in plugins/catalog.py); they are not in the exe
EXCLUDES = ["torch", "torchvision", "torchaudio", "ultralytics", "transformers", "timm", "tensorflow", "jax", "sympy",
            "mediapipe", "rapidocr_onnxruntime", "onnxruntime", "zxingcpp", "skimage", "imagehash", "scipy", "supervision",
            "trackers", "matplotlib", "pandas", "polars", "huggingface_hub", "sklearn", "numba", "llvmlite",
            "IPython", "notebook", "pytest", "tkinter", "PyQt5", "PySide2", "PySide6", "paddle", "paddleocr",
            "gevent", "zmq", "cryptography", "OpenSSL"]       # These are pulled in as side effects of other packages in the build environment; the core does not need them

datas, binaries, hiddenimports = [(os.path.join(ROOT, "samples"), "samples")], [], ["samples.make_samples"]
d, b, h = collect_all("pip")                                 # Needed for installing packs; includes pip's own certificate file
datas += d; binaries += b; hiddenimports += h
# Feature packs installed later (PyTorch, Ultralytics, ...) import standard-library modules that PyInstaller never sees, because those packages are not analysed
# (found by the real install test: torch needs `timeit`). Bundle the whole standard library except GUI toolkits and test suites; it costs a few MB.
import sys
from PyInstaller.utils.hooks import collect_submodules
_SKIP = ("_", "test", "idlelib", "tkinter", "turtle", "lib2to3", "ensurepip", "pydoc_data", "this", "antigravity")
# Packs installed later check the core libraries with importlib.metadata.version(...) (transformers asks for "Pillow" and treats a missing answer as "no PIL",
# which silently disables its image processing: found by the install test). PyInstaller does not copy that metadata unless told to.
from PyInstaller.utils.hooks import copy_metadata
# The same copy also carries the license files of the bundled libraries (GPL needs the notices to travel with the binaries): PyQt6, Qt and sip included.
for _dist in ("Pillow", "numpy", "opencv-contrib-python", "opencv-python", "mss", "pip", "PyQt6", "PyQt6-Qt6", "PyQt6-sip", "attrs"):
    try:
        datas += copy_metadata(_dist)
    except Exception:  # noqa: BLE001  a distribution that is not installed in the build environment is simply skipped
        pass
# The core libraries that later packs import more of than the program itself does (found by the install test: torchvision needs PIL.ImageEnhance)
for _m in ("PIL", "numpy"):
    hiddenimports += [x for x in collect_submodules(_m) if ".tests" not in x and not x.endswith(".conftest")]
for _m in sorted(sys.stdlib_module_names):
    if _m.startswith(_SKIP):
        continue
    hiddenimports.append(_m)
    try:
        hiddenimports += [x for x in collect_submodules(_m) if not x.startswith(_SKIP) and ".test" not in x and ".tests" not in x]   # packages such as unittest.mock, xml.dom, email.mime
    except Exception:  # noqa: BLE001  a few standard modules cannot be imported on every platform; skipping them is fine
        pass
datas += [(os.path.join(ROOT, "seelab", "plugins", "hashes.json"), os.path.join("seelab", "plugins"))]   # Pinned sha256 values used to verify downloads
datas += collect_data_files("cv2", includes=["data/*"])      # The .xml files of the Haar cascades
datas += [(os.path.join(ROOT, "LICENSE"), "."), (os.path.join(ROOT, "THIRD_PARTY_NOTICES.md"), ".")]   # GPL-3.0 text and the third-party notices travel with the exe

a = Analysis([os.path.join(ROOT, "main.py")], pathex=[ROOT], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, excludes=EXCLUDES, noarchive=False)
# Large files that are not needed: Qt software OpenGL (the Widgets UI does not use it), Qt PDF, and the ffmpeg plugin of the old OpenCV that is installed twice in the build environment (about 25 MB)
DROP = {"opengl32sw.dll", "Qt6Pdf.dll", "opencv_videoio_ffmpeg481_64.dll"}
a.binaries = [b for b in a.binaries if os.path.basename(b[0]) not in DROP]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SeeLab", console=False,
          icon=os.path.join(ROOT, "packaging", "SeeLab.ico"))      # drawn by tools/make_icon.py from the same code as the window icon
coll = COLLECT(exe, a.binaries, a.datas, name="SeeLab")
