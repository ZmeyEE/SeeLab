"""Downloader and installer: install items from the catalog onto this machine, or remove them. No Qt dependency; progress is reported through callbacks, so the UI and the command line can both use it.

    download(url, dest, progress, cancel)   streaming download, writes .part first and then renames; a retry after an interruption resumes with Range
    download_first(urls, dest, ...)         tries several URLs in order (official release tags may change)
    pip_install(reqs, index_url, log)       runs pip and installs into data/plugins/site-packages (--no-deps, wheels only)
    install_item(item, ...) / uninstall_item(item, ...)

Callbacks: progress(fraction, text) - fraction is 0..1, or -1 when unknown; log(line) receives pip output; cancel is a threading.Event.
Offline install: put .whl files in data/plugins/wheels and they are added to the pip search path automatically (--find-links), so no network is needed.

Integrity: the completeness of every download is checked (Content-Length). On top of that, files listed in plugins/hashes.json are verified against a pinned
sha256 after a fresh download (a mismatch deletes the file and raises), and every fresh download is appended to data/downloads.json with its sha256 so a later
re-download that differs can be noticed. tools/pin_hashes.py refreshes hashes.json from the files already present in the model folder.
shortcut: pins exist only for the files that were present when tools/pin_hashes.py was last run, and official sources can legitimately re-publish a file under the same name
          (the install then fails with a "hash mismatch" message); when that happens, check the source page and re-run tools/pin_hashes.py. pip packs are not pinned here
          (pip verifies wheels against the index metadata, and the pinned versions in the catalog keep them reproducible).
"""
import glob
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from ..core import appdata
from . import catalog
from .modules import activate_site_packages
from ..core.i18n import T

UA = {"User-Agent": "seelab-plugin-manager"}
HASH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hashes.json")   # {relative model path: sha256}


class Cancelled(Exception):
    """The user cancelled. The downloaded .part file is kept so the next attempt can resume."""


def _noop(*_a):
    pass


def download(url: str, dest: str, progress=_noop, cancel=None, timeout: int = 60) -> str:
    """Download url to dest; if dest already exists and is not empty it is returned as it is. Returns dest on success."""
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        progress(1.0, T("已存在 {0}", os.path.basename(dest)))
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = dict(UA)
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:          # The server says the range is wrong = the .part file is already complete (or stale): throw it away and start over
            os.remove(part)
            return download(url, dest, progress, cancel, timeout)
        raise
    with resp:
        resumed = resp.status == 206
        if have and not resumed:            # The server does not support resuming: start from the beginning
            have = 0
        length = resp.headers.get("Content-Length")
        total = int(length) + have if length else 0
        done = have
        with open(part, "ab" if resumed else "wb") as f:
            while True:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                progress(done / total if total else -1, f"{os.path.basename(dest)}  {done / 1e6:.1f}" + (f" / {total / 1e6:.1f} MB" if total else " MB"))
    if total and os.path.getsize(part) != total:
        raise OSError(T("下載不完整：{0}（{1} / {2} 位元組），再按一次可續傳", os.path.basename(dest), os.path.getsize(part), total))
    os.replace(part, dest)
    return dest


def sha256_of(path: str) -> str:
    """sha256 of a file, read in 1 MB pieces so large models do not fill memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned_hashes() -> dict:
    """The pinned sha256 values shipped with the program; an unreadable file means "nothing pinned"."""
    try:
        with open(HASH_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def verify_download(rel: str, path: str) -> str:
    """Check a freshly downloaded file against its pinned sha256 (if any) and record it in data/downloads.json.
    A mismatch deletes the file and raises RuntimeError. Returns the sha256."""
    digest = sha256_of(path)
    want = pinned_hashes().get(rel)
    if want and want.lower() != digest:
        os.remove(path)
        raise RuntimeError(T("檔案雜湊值與已知的官方版本不同，已刪除：{0}（預期 {1}…，實得 {2}…）。可能是官方更新了檔案或下載被竄改，請到來源頁確認", rel, want[:12], digest[:12]))
    log_path = os.path.join(appdata.app_home(), "downloads.json")
    try:
        with open(log_path, encoding="utf-8") as f:
            log = json.load(f)
    except (OSError, ValueError):
        log = {}
    log[rel] = {"sha256": digest, "size": os.path.getsize(path), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "pinned": bool(want)}
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=1)
    except OSError:
        pass                                                      # The audit log is best-effort; a read-only data folder must not fail the install
    return digest


def download_first(urls, dest: str, progress=_noop, cancel=None) -> str:
    """Try urls in order and use the first one that succeeds; if all fail, raise the last error."""
    last = None
    for u in urls:
        try:
            return download(u, dest, progress, cancel)
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001  404, connection errors and so on all move on to the next URL
            last = e
    raise last if last else ValueError(T("沒有下載網址"))


# ---------- pip ----------
def pip_command(log_file: str) -> list[str]:
    """Command prefix that starts pip.
    Source version: python -m pip. The exe has no separate Python, so it starts another process from its own exe:
    SeeLab.exe --pip-worker --log LOGFILE <pip arguments...> (main.py takes it over and calls the bundled pip directly).
    Why a separate process instead of calling pip in-process: pip officially does not support that (importing a module after install triggers its import hook warning and output redirection breaks),
    and a separate process can also be cancelled (terminate the process).
    """
    if getattr(sys, "frozen", False):
        return [sys.executable, "--pip-worker", "--log", log_file]
    return [sys.executable, "-m", "pip"]


def pip_install(reqs: list[str], index_url: str = "", log=_noop, offline: bool = False, cancel=None) -> None:
    """Install reqs (which already contain the full dependencies, hence --no-deps) into the plugin folder. Raises RuntimeError on failure (with the last lines of pip output) and Cancelled on cancel.
    Output goes to a temporary log file; every 0.3 s the new lines are read and handed to the log callback.
    """
    target = activate_site_packages()
    args = ["install", "--target", target, "--no-deps", "--only-binary=:all:", "--upgrade", "--disable-pip-version-check",
            "--no-input", "--progress-bar", "off", *reqs]
    wheels = appdata.sub("plugins", "wheels")
    if os.path.isdir(wheels):
        args[1:1] = ["--find-links", wheels]
    if index_url:
        args[1:1] = ["--index-url", index_url]
    if offline:                          # Use only the files in plugins/wheels and never touch the network (offline machines, tests)
        args[1:1] = ["--no-index"]
    fd, log_file = tempfile.mkstemp(prefix="seelab_pip_", suffix=".log")
    os.close(fd)
    cmd = pip_command(log_file)
    out: list[str] = []
    pos = 0

    def pump():
        nonlocal pos
        with open(log_file, encoding="utf-8", errors="replace") as f:
            f.seek(pos)
            text = f.read()
            pos = f.tell()
        for ln in text.splitlines():
            if ln.strip():
                out.append(ln.rstrip())
                log(ln.rstrip())
    try:
        with open(log_file, "ab") as sink:
            kw = {"stdout": sink, "stderr": subprocess.STDOUT} if "--pip-worker" not in cmd else {}
            proc = subprocess.Popen([*cmd, *args], stdin=subprocess.DEVNULL, creationflags=0x08000000 if os.name == "nt" else 0, **kw)
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    proc.terminate()
                    proc.wait(10)
                    raise Cancelled()
                pump()
                time.sleep(0.3)
        pump()
        if proc.returncode != 0:
            raise RuntimeError(T("pip 安裝失敗：\n") + "\n".join(out[-6:]))
    finally:
        try:
            os.remove(log_file)
        except OSError:
            pass
    importlib.invalidate_caches()


def _dist_names(item: catalog.Item) -> list[str]:
    return [re.split(r"[=<>!~ ]", r, 1)[0] for reqs, _ in item.pip for r in reqs]


def _norm(n: str) -> str:
    return re.sub(r"[-_.]+", "_", n).lower()


def _remove_dist(target: str, name: str, log=_noop) -> list[str]:
    """Delete one installed package according to its RECORD; returns the files that could not be deleted (usually .pyd / .dll locked by the running program)."""
    failed = []
    for info in glob.glob(os.path.join(target, f"{_norm(name)}-*.dist-info")):
        rec = os.path.join(info, "RECORD")
        files = []
        if os.path.isfile(rec):
            with open(rec, encoding="utf-8") as f:
                files = [ln.split(",")[0] for ln in f if ln.strip()]
        for rel in files:
            p = os.path.normpath(os.path.join(target, rel))
            if p.startswith(os.path.normpath(target)) and os.path.isfile(p):
                try:
                    os.remove(p)
                except OSError:
                    failed.append(p)
        shutil.rmtree(info, ignore_errors=True)
        for rel in files:                    # Remove folders that became empty (deepest first)
            d = os.path.dirname(os.path.normpath(os.path.join(target, rel)))
            while d.startswith(os.path.normpath(target)) and d != os.path.normpath(target):
                try:
                    os.rmdir(d)
                except OSError:
                    break
                d = os.path.dirname(d)
        log(T("已移除 {0}", name))
    return failed


# ---------- Install and uninstall ----------
def install_item(item: catalog.Item, progress=_noop, log=_noop, cancel=None) -> None:
    """Install one item; raises an exception on failure and Cancelled on cancel."""
    miss = catalog.missing_needs(item)
    if miss:
        names = "、".join(catalog.BY_ID[i].title for i in miss)
        raise RuntimeError(T("請先安裝：{0}", names))
    for other in item.exclusive:
        if catalog.installed(catalog.BY_ID[other]):
            raise RuntimeError(T("已安裝「{0}」，兩個版本不能並存；請先移除它", catalog.BY_ID[other].title))
    if item.kind == "pack":
        for n, (reqs, index) in enumerate(item.pip):
            progress(-1, T("pip 安裝（{0}/{1}）：{2} 個套件", n + 1, len(item.pip), len(reqs)))
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            pip_install(reqs, index, log, cancel=cancel)
        if item.post == "ultralytics_clip":
            progress(-1, T("下載 Ultralytics 的 CLIP（GitHub 原始碼壓縮檔）"))
            install_ultralytics_clip(progress, cancel)
        progress(1.0, T("完成"))
        return
    total = max(len(item.files), 1)
    for i, (urls, rel) in enumerate(item.files):
        dest = os.path.join(catalog.model_root(), rel)
        fresh = not (os.path.isfile(dest) and os.path.getsize(dest) > 0)           # An existing file may be the user's own; only verify what we just downloaded
        download_first(urls, dest, lambda f, t, i=i: progress(-1 if f < 0 else (i + f) / total, t), cancel)
        if fresh:
            verify_download(rel.replace("\\", "/"), dest)
    for repo in item.hf:
        progress(-1, T("下載 {0}（Hugging Face）", repo))
        os.environ.setdefault("HF_HOME", os.path.join(catalog.model_root(), "hf"))
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise RuntimeError(T("需要先安裝「Hugging Face Transformers」功能包")) from e
        snapshot_download(repo, ignore_patterns=["*.msgpack", "*.h5", "*.onnx", "*.ot", "*.tflite", "*.mlmodel", "*.pth"])
    if item.post == "assemble_clip":
        assemble_clip()
    progress(1.0, T("完成"))


def uninstall_item(item: catalog.Item, log=_noop) -> list[str]:
    """Remove an item and return the list of files that could not be deleted (empty = everything succeeded). Shared dependencies used by other installed packs are kept."""
    failed: list[str] = []
    if item.kind == "pack":
        target = appdata.sub("plugins", "site-packages")
        keep = {_norm(n) for o in catalog.ITEMS if o.kind == "pack" and o.id != item.id and catalog.installed(o) for n in _dist_names(o)}
        for name in _dist_names(item):
            if _norm(name) not in keep:
                failed += _remove_dist(target, name, log)
        if item.post == "ultralytics_clip":
            for d in ("clip", "clip-1.0.dist-info"):
                shutil.rmtree(os.path.join(target, d), ignore_errors=True)
        importlib.invalidate_caches()
        return failed
    for p in catalog.file_paths(item):
        try:
            os.remove(p)
        except OSError:
            if os.path.exists(p):
                failed.append(p)
    for repo in item.hf:
        shutil.rmtree(os.path.join(catalog.model_root(), "hf", "hub", "models--" + repo.replace("/", "--")), ignore_errors=True)
    if item.post == "assemble_clip":
        shutil.rmtree(os.path.join(catalog.model_root(), "local", "clip-vit-base-patch32"), ignore_errors=True)
    return failed


CLIP_COMMIT = "7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"        # The commit that was tested with ultralytics 8.4.225
CLIP_URL = f"https://github.com/ultralytics/CLIP/archive/{CLIP_COMMIT}.zip"


def install_ultralytics_clip(progress=_noop, cancel=None) -> None:
    """Unpack the `clip` package of Ultralytics' CLIP fork (pure Python, no wheel exists) into data/plugins/site-packages.

    Why not pip: the installer only accepts wheels (--only-binary), and this fork is only published as source on GitHub.
    The archive is pinned to one commit; its sha256 is recorded in data/downloads.json (no value is pinned in hashes.json because GitHub
    regenerates source archives, so their bytes are not guaranteed to stay the same). A minimal dist-info is written so tools can see the version.
    shortcut: needs its dependencies (ftfy, regex, wcwidth) from the same pack and PyTorch from the PyTorch pack."""
    import zipfile
    target = appdata.sub("plugins", "site-packages", create=True)
    tmp = tempfile.mkdtemp(prefix="seelab_clip_")
    try:
        archive = os.path.join(tmp, "clip.zip")
        download(CLIP_URL, archive, progress, cancel)
        verify_download("pack/ultralytics-clip-" + CLIP_COMMIT[:8] + ".zip", archive)
        prefix = f"CLIP-{CLIP_COMMIT}/clip/"
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if n.startswith(prefix) and not n.endswith("/")]
            if not names:
                raise RuntimeError(T("下載的壓縮檔裡找不到 clip 資料夾"))
            shutil.rmtree(os.path.join(target, "clip"), ignore_errors=True)
            for n in names:
                dest = os.path.join(target, "clip", n[len(prefix):])
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(n) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
        info = os.path.join(target, "clip-1.0.dist-info")
        os.makedirs(info, exist_ok=True)
        with open(os.path.join(info, "METADATA"), "w", encoding="utf-8") as f:
            f.write("\n".join(["Metadata-Version: 2.1", "Name: clip", "Version: 1.0", "Summary: Ultralytics fork of CLIP (source: " + CLIP_URL + ")", ""]))
        with open(os.path.join(info, "RECORD"), "w", encoding="utf-8") as f:
            f.write("".join(f"clip/{n[len(prefix):]},,\n" for n in names))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    importlib.invalidate_caches()


CLIP_SAFETENSORS_REVISION = "c237dc49a33fc61debc9276459120b7eac67e7ef"      # The Hub revision of openai/clip-vit-base-patch32 that holds only model.safetensors


def assemble_clip() -> None:
    """Assemble CLIP into the local folder models/local/clip-vit-base-patch32.

    Why: the main revision on the Hub has only the old weight format (pytorch_model.bin), which transformers refuses to load for safety when torch < 2.6;
    the Hub also has a revision that contains only model.safetensors. transformers may fall back to reading .bin when it checks the network,
    so instead: the config and tokenizer come from main, the weights come from the revision with safetensors, both go into one local folder, and the node reads that local path directly.
    """
    root = catalog.model_root()
    pattern = os.path.join(root, "hf", "hub", "models--openai--clip-vit-base-patch32", "snapshots", "*")
    has_st = lambda: [d for d in glob.glob(pattern) if os.path.isfile(os.path.join(d, "model.safetensors"))]   # noqa: E731  Any revision is fine as long as it has safetensors weights
    if not has_st():
        # The download of the main revision only brings pytorch_model.bin; the safetensors weights live in a separate revision (a converted copy of the same weights)
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download("openai/clip-vit-base-patch32", "model.safetensors", revision=CLIP_SAFETENSORS_REVISION)
        except Exception as e:  # noqa: BLE001  network errors, a removed revision, a missing huggingface_hub: all end in the clear error below
            raise RuntimeError(T("CLIP 組裝失敗：快取裡找不到設定檔版本或 safetensors 權重")) from e
    snaps = glob.glob(pattern)
    st = has_st()
    cfg = [d for d in snaps if os.path.isfile(os.path.join(d, "config.json"))]
    if not st or not cfg:
        raise RuntimeError(T("CLIP 組裝失敗：快取裡找不到設定檔版本或 safetensors 權重"))
    dst = os.path.join(root, "local", "clip-vit-base-patch32")
    os.makedirs(dst, exist_ok=True)
    for name in ("config.json", "merges.txt", "preprocessor_config.json", "special_tokens_map.json",
                 "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        src = os.path.join(cfg[0], name)
        if os.path.isfile(src):
            shutil.copy(os.path.realpath(src), os.path.join(dst, name))
    shutil.copy(os.path.join(st[0], "model.safetensors"), os.path.join(dst, "model.safetensors"))

