"""Download models and sample assets from the command line (same list as the in-app "Extension Center": seelab/plugins/catalog.py).

Usage:
    python tools/fetch_models.py                 list the id, size and current state of all models and sample assets
    python tools/fetch_models.py m-yolov8n a-photos     download the given items (ids are in the list above)
    python tools/fetch_models.py all             all models and sample assets (feature packs excluded; use the Extension Center for packs)

The download location is the model folder (default data/models, see core/appdata.py). It can be run repeatedly: existing files are skipped, and a rerun after an interruption resumes.
Hugging Face models need the "Hugging Face Transformers" feature pack installed first (huggingface_hub is used).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from seelab.plugins import catalog, installer  # noqa: E402


def show_list() -> None:
    print(f"模型資料夾：{catalog.model_root()}\n")
    for i in catalog.ITEMS:
        if i.kind != "pack":
            print(f"  {i.id:16s} {'已下載' if catalog.installed(i) else '未下載':4s} {i.size:10s} {i.title}")


def main(argv: list[str]) -> int:
    if not argv:
        show_list()
        return 0
    ids = [i.id for i in catalog.ITEMS if i.kind != "pack"] if argv == ["all"] else argv
    bad = [i for i in ids if i not in catalog.BY_ID or catalog.BY_ID[i].kind == "pack"]
    if bad:
        print(f"不認得的項目：{bad}（功能包請用擴充中心；項目 id 見不帶參數執行的列表）")
        return 2
    failed = 0
    for i in ids:
        item = catalog.BY_ID[i]
        print(f"[{item.id}] {item.title}")
        try:
            installer.install_item(item, lambda f, t: print(f"  {t}" if f < 0 or f >= 1 else "", end="" if 0 <= f < 1 else "\n"))
            print("  完成")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  失敗：{type(e).__name__}: {e}")
    print("全部成功" if not failed else f"{failed} 個項目失敗，請看上面訊息")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
