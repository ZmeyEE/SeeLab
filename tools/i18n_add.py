"""Add translations to the English tables from a text file.

Each non-empty line of the input file is   Chinese source text ||| English text
Use <NL> for a line break. Entries are added to seelab/i18n/en_ui.py (or the table given with --table).
Usage:  python tools/i18n_add.py new_strings.txt [--table ui|nodes|catalog]
Run tools/i18n_keys.py first to see which strings are missing.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def add(entries: dict[str, str], table: str = "ui") -> int:
    mod = importlib.import_module(f"seelab.i18n.en_{table}")
    t = dict(mod.TABLE)
    t.update(entries)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "seelab", "i18n", f"en_{table}.py")
    head = open(path, encoding="utf-8").read().split("TABLE = {", 1)[0]
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "TABLE = {\n")
        for k, v in t.items():
            f.write(f"    {k!r}: {v!r},\n")
        f.write("}\n")
    return len(entries)


if __name__ == "__main__":
    src = sys.argv[1]
    table = sys.argv[sys.argv.index("--table") + 1] if "--table" in sys.argv else "ui"
    entries = {}
    for line in open(src, encoding="utf-8").read().split("\n"):
        if " ||| " in line:
            zh, en = line.split(" ||| ", 1)
            entries[zh.strip()] = en.replace("<NL>", "\n")
    print(f"added {add(entries, table)} entries to en_{table}.py")
