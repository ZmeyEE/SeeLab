"""List every Chinese string (key) that needs an English translation, and those that are still untranslated. Used by tests/test_i18n.py and for adding translations by hand.

Sources:
    1. The first argument of T("...") in the code (AST scan; covers the UI, messages and the text results of nodes)
    2. Data that only exists at run time: node descriptions, parameter labels, port names, sampling hints; example titles and descriptions; Extension Center catalog names, descriptions, sizes, licenses;
       port type names and category names; the full text of the help window
Usage:  python tools/i18n_keys.py            print the keys missing a translation (grouped by source)
        python tools/i18n_keys.py --all      list all keys
"""
import ast
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "seelab")
CJK = re.compile(r"[㐀-鿿＀-￯　-〿]")


def code_keys() -> dict[str, str]:
    """{key: where it first appears}"""
    out = {}
    for r, _, fs in os.walk(ROOT):
        for f in fs:
            if not f.endswith(".py") or os.sep + "i18n" + os.sep in os.path.join(r, f) or f == "i18n.py":
                continue
            p = os.path.join(r, f)
            tree = ast.parse(open(p, encoding="utf-8").read())
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "T" and n.args:
                    a = n.args[0]
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and CJK.search(a.value):
                        out.setdefault(a.value, f"{os.path.relpath(p, ROOT)}:{n.lineno}")
    return out


def runtime_keys() -> dict[str, str]:
    from seelab.core import NODE_TYPES
    from seelab.core.names_en import CATEGORIES_EN
    from seelab.core.node import TYPE_LABEL
    from seelab.core.templates import TEMPLATES
    from seelab.plugins.catalog import ITEMS
    from seelab.ui import main_window, plugin_center
    out = {}

    def add(s, where):
        if isinstance(s, str) and CJK.search(s):
            out.setdefault(s, where)
    for t, c in NODE_TYPES.items():
        if t.startswith("custom_"):
            continue
        add(c.DESC, f"node:{t}.DESC")
        add(c.SAMPLE_HINT, f"node:{t}.SAMPLE_HINT")
        for p in c.PARAMS:
            add(p.label, f"node:{t}.param.{p.key}")
            for ch in p.choices:                      # choices are displayed through T(), the stored value stays as is
                add(ch, f"node:{t}.choice.{p.key}")
        for n, _tp in (*c.INPUTS, *c.OUTPUTS):
            add(n, f"node:{t}.port")
    for v in TYPE_LABEL.values():
        add(v, "type")
    for k in CATEGORIES_EN:
        add(k, "category")
    for title, tip, _f in TEMPLATES:
        add(title, "template.title")
        add(tip, "template.tip")
    for i in ITEMS:
        for f in ("title", "desc", "size", "license"):
            add(getattr(i, f), f"catalog:{i.id}.{f}")
    add(main_window.HELP_TEXT, "help")
    for title, _k in plugin_center.KIND_TABS:
        add(title, "plugin.tab")
    return out


def all_keys():
    k = code_keys()
    for s, w in runtime_keys().items():
        k.setdefault(s, w)
    return k


if __name__ == "__main__":
    from seelab.core import i18n
    i18n.load_translations()
    keys = all_keys()
    show_all = "--all" in sys.argv
    missing = {s: w for s, w in keys.items() if s not in i18n.EN or not i18n.EN[s].strip()}
    groups = {}
    for s, w in (keys if show_all else missing).items():
        g = w.split(":")[0].split(".")[0] if not w.startswith("node:") else "node"
        groups.setdefault(g, []).append((s, w))
    for g, items in groups.items():
        print(f"## {g}  {len(items)}")
        for s, w in items:
            print(f"{s!r}  # {w}")
    print(f"總鍵數 {len(keys)}，缺翻譯 {len(missing)}")
