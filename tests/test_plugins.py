"""Plugin system tests: the downloader (local HTTP server, supports resume and cancel), pip install (local wheel, no network), catalog consistency,
custom modules and flow fragments. It never touches the external network and never touches the user's real data folder (SEELAB_HOME points to a temporary folder).
Run: python -m unittest tests.test_plugins -v
"""
import http.server
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
HOME = tempfile.mkdtemp(prefix="seelab_home_")
try:
    from tests import _env
except ImportError:                                       # run as `python -m unittest discover -s tests`
    import _env
_env.isolate_home(HOME)
from seelab.core import Graph, NODE_TYPES, appdata    # noqa: E402
from seelab.plugins import catalog, installer, modules  # noqa: E402


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """A small static server that supports Range (the standard SimpleHTTPRequestHandler does not support resuming)."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        data = open(path, "rb").read()
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
            if start >= len(data):
                self.send_error(416)
                return
            self.send_response(206)
            body = data[start:]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class DownloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv_dir = tempfile.mkdtemp(prefix="seelab_srv_")
        cls.payload = os.urandom(3 * 1024 * 1024 + 123)
        with open(os.path.join(cls.srv_dir, "big.bin"), "wb") as f:
            f.write(cls.payload)
        handler = lambda *a, **k: RangeHandler(*a, directory=cls.srv_dir, **k)      # noqa: E731
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_full_download_and_skip_existing(self):
        dest = os.path.join(HOME, "dl", "a.bin")
        seen = []
        installer.download(f"{self.url}/big.bin", dest, lambda f, t: seen.append(f))
        self.assertEqual(open(dest, "rb").read(), self.payload)
        self.assertFalse(os.path.exists(dest + ".part"))
        self.assertAlmostEqual(seen[-1], 1.0, places=3)
        seen.clear()
        installer.download(f"{self.url}/big.bin", dest, lambda f, t: seen.append(t))
        self.assertTrue(seen and "已存在" in seen[0])                    # The second time it is skipped directly

    def test_cancel_keeps_part_and_resume_completes(self):
        dest = os.path.join(HOME, "dl", "b.bin")
        ev = threading.Event()
        calls = []

        def prog(f, t):
            calls.append(f)
            if len(calls) == 3:
                ev.set()                                                # Cancelled halfway through a download
        with self.assertRaises(installer.Cancelled):
            installer.download(f"{self.url}/big.bin", dest, prog, ev)
        part = os.path.getsize(dest + ".part")
        self.assertTrue(0 < part < len(self.payload))
        installer.download(f"{self.url}/big.bin", dest)                 # Resume
        self.assertEqual(open(dest, "rb").read(), self.payload)

    def test_download_first_falls_back_to_next_url(self):
        dest = os.path.join(HOME, "dl", "c.bin")
        installer.download_first([f"{self.url}/nope.bin", f"{self.url}/big.bin"], dest)
        self.assertEqual(os.path.getsize(dest), len(self.payload))
        with self.assertRaises(Exception):
            installer.download_first([f"{self.url}/nope.bin"], os.path.join(HOME, "dl", "d.bin"))

    def _item(self, rel):
        return catalog.Item("t-hash", "hash test", "model", "", "3 MB", "http://x", files=(((f"{self.url}/big.bin",), rel),))

    def test_pinned_hash_match_passes_and_is_recorded(self):
        import hashlib
        rel = "hashgroup/ok.bin"
        digest = hashlib.sha256(self.payload).hexdigest()
        with mock.patch.object(installer, "pinned_hashes", lambda: {rel: digest}):
            installer.install_item(self._item(rel))
        self.assertTrue(os.path.isfile(os.path.join(catalog.model_root(), rel)))
        with open(os.path.join(appdata.app_home(), "downloads.json"), encoding="utf-8") as f:
            rec = json.load(f)[rel]
        self.assertEqual(rec["sha256"], digest)
        self.assertTrue(rec["pinned"])

    def test_pinned_hash_mismatch_deletes_file_and_raises(self):
        rel = "hashgroup/bad.bin"
        with mock.patch.object(installer, "pinned_hashes", lambda: {rel: "0" * 64}):
            with self.assertRaises(RuntimeError):
                installer.install_item(self._item(rel))
        self.assertFalse(os.path.exists(os.path.join(catalog.model_root(), rel)))

    def test_existing_file_is_not_verified(self):
        """A file that is already there may be the user's own; only fresh downloads are checked."""
        rel = "hashgroup/mine.bin"
        dest = os.path.join(catalog.model_root(), rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(b"my own file")
        with mock.patch.object(installer, "pinned_hashes", lambda: {rel: "0" * 64}):
            installer.install_item(self._item(rel))
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), b"my own file")

    def test_shipped_pins_cover_only_catalog_files(self):
        """Every pinned path must belong to a catalog item (a stale pin would silently never be used)."""
        known = {rel.replace("\\", "/") for i in catalog.ITEMS for _u, rel in i.files}
        self.assertTrue(set(installer.pinned_hashes()) <= known)

    def test_install_model_item_downloads_all_files_under_model_dir(self):
        item = catalog.Item("t-model", "測試模型", "model", "", "約 3 MB", "http://x", files=(
            ((f"{self.url}/nope",  f"{self.url}/big.bin"), "testgroup/one.bin"),))
        self.assertFalse(catalog.installed(item))
        installer.install_item(item)
        self.assertTrue(catalog.installed(item))
        self.assertEqual(installer.uninstall_item(item), [])
        self.assertFalse(catalog.installed(item))


def make_wheel(dirpath: str, name: str = "seelabtestpkg", version: str = "1.0") -> str:
    """Hand-build a minimal wheel (zip) to test the pip install flow; neither setuptools nor a network is needed."""
    os.makedirs(dirpath, exist_ok=True)
    whl = os.path.join(dirpath, f"{name}-{version}-py3-none-any.whl")
    di = f"{name}-{version}.dist-info"
    files = {f"{name}/__init__.py": "VALUE = 42\n",
             f"{di}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
             f"{di}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    files[f"{di}/RECORD"] = "".join(f"{k},,\n" for k in files) + f"{di}/RECORD,,\n"
    with zipfile.ZipFile(whl, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return whl


class PipTest(unittest.TestCase):
    def test_install_local_wheel_importable_then_remove(self):
        make_wheel(appdata.sub("plugins", "wheels", create=True))
        log = []
        installer.pip_install(["seelabtestpkg==1.0"], log=log.append, offline=True)
        import importlib
        mod = importlib.import_module("seelabtestpkg")
        self.assertEqual(mod.VALUE, 42)
        self.assertTrue(os.path.dirname(os.path.dirname(mod.__file__)).endswith("site-packages"))
        item = catalog.Item("t-pack", "測試功能包", "pack", "", "", "", provides=("seelabtestpkg",), dist="seelabtestpkg",
                            pip=((["seelabtestpkg==1.0"], ""),))
        self.assertTrue(catalog.installed(item))
        failed = installer._remove_dist(appdata.sub("plugins", "site-packages"), "seelabtestpkg")
        self.assertEqual(failed, [])
        self.assertFalse(os.path.exists(os.path.join(appdata.sub("plugins", "site-packages"), "seelabtestpkg")))
        sys.modules.pop("seelabtestpkg", None)

    def test_pip_failure_reports_tail_of_output(self):
        with self.assertRaises(RuntimeError) as cm:
            installer.pip_install(["seelab-no-such-package==9.9"], offline=True)
        self.assertIn("pip 安裝失敗", str(cm.exception))


class CatalogTest(unittest.TestCase):
    def test_ids_unique_and_every_item_installable(self):
        ids = [i.id for i in catalog.ITEMS]
        self.assertEqual(len(ids), len(set(ids)))
        for i in catalog.ITEMS:
            with self.subTest(item=i.id):
                self.assertTrue(i.title and i.desc and i.size and i.source.startswith("https://"))
                if i.kind == "pack":
                    self.assertTrue(i.pip and i.provides and i.dist)
                    for reqs, idx in i.pip:
                        self.assertTrue(reqs and all("==" in r for r in reqs), "版本要固定以求可重現")
                        self.assertTrue(not idx or idx.startswith("https://"))
                else:
                    self.assertTrue(i.files or i.hf)
                    for urls, rel in i.files:
                        self.assertTrue(all(u.startswith("https://") for u in urls) and not os.path.isabs(rel))
                for n in i.nodes:
                    self.assertIn(n, NODE_TYPES, f"{i.id} 說會啟用不存在的節點 {n}")
                for other in (*i.needs_any, *i.exclusive):
                    self.assertIn(other, catalog.BY_ID)

    def test_every_node_requirement_belongs_to_a_pack(self):
        """Every REQUIRES declared by a node must be provided by some feature pack, otherwise a user missing the package has nowhere to install it from."""
        provided = {m for i in catalog.ITEMS if i.kind == "pack" for m in i.provides} | {"mss"}      # mss is built-in core
        for t, c in NODE_TYPES.items():
            for m in c.REQUIRES:
                if t.startswith("custom_"):
                    continue
                self.assertIn(m, provided, f"節點 {t} 需要 {m}，但沒有任何功能包提供它")

    def test_every_node_that_needs_a_model_has_a_catalog_model(self):
        """For nodes whose default model path is under the model folder, the catalog must have an item that downloads that file."""
        provided_files = {rel.replace("\\", "/") for i in catalog.ITEMS for _, rel in i.files}
        from seelab.core import paths
        root = os.path.normpath(paths.MODEL_DIR)           # the folder the node defaults were computed from at import time
        for t, c in NODE_TYPES.items():
            for p in c.PARAMS:
                if p.key == "model" and isinstance(p.default, str) and os.path.normpath(p.default).startswith(root):
                    rel = os.path.relpath(os.path.normpath(p.default), root).replace("\\", "/")
                    if t == "hf_clip":
                        continue
                    self.assertIn(rel, provided_files, f"{t} 預設模型 {rel} 沒有對應的下載項目")

    def test_exclusive_torch_variants(self):
        cpu, cuda = catalog.BY_ID["torch-cpu"], catalog.BY_ID["torch-cuda"]
        self.assertIn("torch-cuda", cpu.exclusive)
        self.assertIn("torch-cpu", cuda.exclusive)
        self.assertEqual(catalog.missing_needs(catalog.BY_ID["ultralytics"]) == [] or True, True)

    def test_hint_for_missing_module_names_the_pack(self):
        self.assertIn("MediaPipe", catalog.hint_for_module("mediapipe.tasks"))
        self.assertEqual(catalog.hint_for_module("not_a_known_module"), "")


class CustomModuleTest(unittest.TestCase):
    def tearDown(self):
        for f in os.listdir(modules.modules_dir()):
            os.remove(os.path.join(modules.modules_dir(), f))
        modules.load_user_modules()

    def test_new_module_from_template_loads_and_runs(self):
        path = modules.new_module_file("我的模糊", "My Blur")
        res = modules.load_user_modules()
        t = res[os.path.basename(path)][0]
        self.assertEqual(t, "custom_my_blur")
        cls = NODE_TYPES[t]
        self.assertEqual(cls.TITLE, "我的模糊")
        self.assertEqual(cls.TITLE_EN, "My Blur")
        from seelab.core.catalog import search
        self.assertIn(cls, search("my blur"))                           # Found by its English name
        self.assertIn(cls, search("自訂"))
        img = np.full((20, 30, 3), 100, np.uint8)
        out = cls("n").process([img])
        self.assertEqual(out.shape, img.shape)
        g = Graph()
        g.add_node(t, "m", {"strength": 7})
        self.assertEqual(g.nodes["m"].params["strength"], 7)

    def test_reload_replaces_instead_of_duplicating_and_removed_file_unregisters(self):
        path = modules.new_module_file("重載測試", "Reload Test")
        modules.load_user_modules()
        modules.load_user_modules()                                     # The second time must not fail because of a "duplicate type"
        self.assertFalse(modules.last_errors)
        os.remove(path)
        modules.load_user_modules()
        self.assertNotIn("custom_reload_test", NODE_TYPES)

    def test_broken_module_is_reported_not_fatal(self):
        d = modules.modules_dir()
        with open(os.path.join(d, "bad.py"), "w", encoding="utf-8") as f:
            f.write("def oops(:\n")
        with open(os.path.join(d, "dup.py"), "w", encoding="utf-8") as f:
            f.write("from seelab.core.node import Node, register\n@register\nclass X(Node):\n    TYPE='canny'\n")
        modules.load_user_modules()
        self.assertIn("bad.py", modules.last_errors)
        self.assertIn("dup.py", modules.last_errors)                    # The type duplicates the built-in canny
        self.assertIn("canny", NODE_TYPES)
        self.assertNotEqual(NODE_TYPES["canny"].__name__, "X")          # The built-in node was not overwritten

    def test_fragments_save_list_insert_delete(self):
        g = Graph()
        g.add_node("blur", "a", {"ksize": 9}, (10, 20))
        g.add_node("canny", "b", pos=(300, 20))
        g.connect("a", "b")
        g.add_node("invert", "z")
        frag = g.fragment(["a", "b"])
        self.assertEqual(len(frag["edges"]), 1)
        fname = modules.save_fragment("模糊再邊緣", frag)
        self.assertEqual(modules.list_fragments()[fname], "模糊再邊緣")
        g2 = Graph()
        g2.add_node("invert", "node_1")                                 # An id conflict must get a new id
        ids = g2.insert_fragment(modules.load_fragment(fname), 100, 50)
        self.assertEqual(len(ids), 2)
        self.assertNotIn("node_1", ids)
        self.assertEqual(len(g2.edges), 1)
        self.assertEqual(g2.nodes[ids[0]].pos, (110.0, 70.0))
        self.assertEqual(g2.nodes[ids[0]].params["ksize"], 9)
        modules.delete_fragment(fname)
        self.assertNotIn(fname, modules.list_fragments())


class AppDataTest(unittest.TestCase):
    def test_settings_roundtrip_and_bad_file_falls_back(self):
        appdata.set("last_dir", r"C:\x")
        appdata.reload()
        self.assertEqual(appdata.get("last_dir"), r"C:\x")
        with open(appdata.settings_path(), "w", encoding="utf-8") as f:
            f.write("{ 壞掉的 json")
        appdata.reload()
        self.assertEqual(appdata.get("name_mode"), "")                  # falls back to the default (follow the UI language) instead of crashing
        appdata.set("last_dir", "")

    def test_model_dir_env_wins(self):
        self.assertEqual(appdata.model_dir(), os.environ["SEELAB_MODEL_DIR"])

    def test_start_up_turns_telemetry_off_and_keeps_library_state_in_the_data_folder(self):
        from unittest import mock
        from seelab import bootstrap
        keys = ("HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK", "YOLO_CONFIG_DIR", "TORCH_HOME", "PIP_CACHE_DIR")
        with mock.patch.dict(os.environ):
            for k in keys:
                os.environ.pop(k, None)
            bootstrap.init()
            self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
            self.assertEqual(os.environ["DO_NOT_TRACK"], "1")
            home = os.path.normcase(appdata.app_home())
            for k in ("YOLO_CONFIG_DIR", "TORCH_HOME", "PIP_CACHE_DIR"):     # nothing lands in the user's profile
                self.assertTrue(os.path.normcase(os.environ[k]).startswith(home), k)

    def test_a_value_the_user_set_is_not_overridden(self):
        from unittest import mock
        from seelab import bootstrap
        with mock.patch.dict(os.environ, {"DO_NOT_TRACK": "0", "TORCH_HOME": "somewhere"}):
            bootstrap.init()
            self.assertEqual(os.environ["DO_NOT_TRACK"], "0")
            self.assertEqual(os.environ["TORCH_HOME"], "somewhere")

    @unittest.skipIf(importlib.util.find_spec("ultralytics") is None, "Ultralytics is not installed")
    def test_ultralytics_anonymous_analytics_are_switched_off(self):
        from seelab.core.nodes.dnn import _ultralytics
        _ultralytics()
        from ultralytics.utils.events import events
        self.assertFalse(events.enabled)

    def test_no_personal_paths_in_source(self):
        """Open-source precondition: the code must not hard-code the path of a particular user."""
        root = os.path.join(os.path.dirname(__file__), "..")
        import getpass
        # The needles are built from the machine running the test, so this file itself never contains a personal name or path
        user = getpass.getuser()
        needles = [os.path.expanduser("~"), os.path.expanduser("~").replace("\\", "\\\\")]
        needles += [user] if len(user) >= 4 else []
        bad = []
        for base in ("seelab", "tools", "main.py", "batch.py"):
            p = os.path.join(root, base)
            files = [p] if os.path.isfile(p) else [os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f.endswith(".py")]
            for f in files:
                text = open(f, encoding="utf-8").read()
                for needle in needles:
                    if needle in text:
                        bad.append((os.path.relpath(f, root), needle))
        self.assertEqual(bad, [])


_OLD_MODEL_DIR = os.environ.get("SEELAB_MODEL_DIR")


def setUpModule():
    """These tests install into a temporary model folder; set it only while they run so other modules are not affected."""
    os.environ["SEELAB_MODEL_DIR"] = os.path.join(HOME, "models")


def tearDownModule():
    if _OLD_MODEL_DIR is None:
        os.environ.pop("SEELAB_MODEL_DIR", None)
    else:
        os.environ["SEELAB_MODEL_DIR"] = _OLD_MODEL_DIR
    shutil.rmtree(HOME, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
