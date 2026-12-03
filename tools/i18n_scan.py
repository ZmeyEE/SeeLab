"""Scan the code for string constants that contain Chinese (docstrings excluded) and list the count per file; --list FILE prints the contents.

Why: used to take stock of "strings to translate" when adding language switching, and it is the shared logic with which tests/test_i18n.py checks "was a T() forgotten".
Rule: a string constant contains CJK characters and is not a docstring. A string wrapped in T("...") counts as "handled"; the rest are "unhandled".
"""
import ast
import os
import re
import sys

CJK = re.compile(r"[㐀-鿿＀-￯　-〿]")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "seelab")


def scan_file(path: str):
    """Return (handled, unhandled), each a list of [(line number, string)]. Chinese parts of an f-string are caught too (Constant inside a JoinedStr)."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    doc_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                doc_ids.add(id(b[0].value))
    wrapped = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "T":
            for a in node.args[:1]:
                for c in ast.walk(a):
                    if isinstance(c, ast.Constant):
                        wrapped.add(id(c))
    done, todo = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and CJK.search(node.value) and id(node) not in doc_ids:
            (done if id(node) in wrapped else todo).append((node.lineno, node.value))
    return done, todo


def all_files():
    for r, _, fs in os.walk(ROOT):
        for f in fs:
            if f.endswith(".py"):
                yield os.path.join(r, f)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--list":
        for p in all_files():
            if sys.argv[2] in p:
                d, t = scan_file(p)
                for ln, s in sorted(t):
                    print(f"{ln}: {s!r}")
        sys.exit(0)
    tot_d = tot_t = 0
    for p in sorted(all_files()):
        d, t = scan_file(p)
        if d or t:
            print(f"{os.path.relpath(p, ROOT):38s} 已處理 {len(d):4d}  未處理 {len(t):4d}")
        tot_d += len(d); tot_t += len(t)
    print(f"合計：已處理 {tot_d}，未處理 {tot_t}")
