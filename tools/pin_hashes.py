"""Pin sha256 values of the official model files already present in the model folder.

Usage:
    python tools/pin_hashes.py            update seelab/plugins/hashes.json from the files in the model folder
    python tools/pin_hashes.py --check    only compare; exit code 1 when a present file differs from its pin

Why: installer.verify_download() compares a freshly downloaded file with the value pinned here, so a tampered or corrupted
download is rejected. Only files that exist locally are pinned (and only files listed in the catalog), so run this after
downloading from the official source yourself and checking the source page.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from seelab.plugins import catalog, installer  # noqa: E402


def main(argv: list[str]) -> int:
    pins = installer.pinned_hashes()
    changed, bad = 0, 0
    for item in catalog.ITEMS:
        for _urls, rel in item.files:
            path = os.path.join(catalog.model_root(), rel)
            if not os.path.isfile(path):
                continue
            key = rel.replace("\\", "/")
            digest = installer.sha256_of(path)
            if key in pins and pins[key] != digest:
                print(f"DIFFERENT  {key}\n  pinned {pins[key]}\n  actual {digest}")
                bad += 1
                if "--check" in argv:
                    continue
            elif key not in pins:
                print(f"new pin    {key}  {digest[:16]}...")
            pins[key] = digest if "--check" not in argv else pins.get(key, digest)
            changed += 1
    if "--check" in argv:
        print("OK" if not bad else f"{bad} file(s) differ from their pins")
        return 1 if bad else 0
    with open(installer.HASH_FILE, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(pins.items())), f, indent=1)
    print(f"{len(pins)} pins written to {installer.HASH_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
