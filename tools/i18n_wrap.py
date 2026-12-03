"""One-off tool: rewrite "Chinese strings shown to the user" in the code into T("...") calls (for language switching).

Why rewrite by program instead of by hand: there are over a thousand Chinese strings (UI, error messages, text results of nodes), and editing by hand misses some and slips.
Rules (positions come from the AST, then the source text is edited, leaving layout and comments alone):
    Only strings inside functions are changed: constants at module and class level are fixed at import time and do not update when the language changes, so wrap them with T() by hand where they are displayed;
      this tool lists them in the report under "skipped: module / class level" for a person to handle
    f-string (with Chinese) -> T("template {0} {1:.2f}", expr0, expr1); plain string (with Chinese) -> T("...")
    Not changed: docstrings, comments, strings used for comparison (==, in) and for startswith / endswith / get and similar "lookups", dictionary keys, strings used as subscripts
In node files (core/nodes/*.py) only raise messages and info text are changed (DESC, parameter labels and port names are translated where they are displayed).
Usage:
    python tools/i18n_wrap.py --dry FILE...     only report what would change
    python tools/i18n_wrap.py FILE...           rewrite for real (adds the import of T)
Rewriting is idempotent: strings already wrapped in T() are not wrapped again.
"""
import ast
import os
import re
import sys

CJK = re.compile(r"[\u3400-\u9fff\uff00-\uffef\u3000-\u303f]")
JUDGE_CALLS = {"startswith", "endswith", "get", "index", "find", "count", "replace", "split", "join", "setObjectName", "format"}


def is_doc(node, parents):
    p = parents.get(node)
    return isinstance(p, ast.Expr) and isinstance(parents.get(p), (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))


def in_function(node, parents):
    p = parents.get(node)
    while p is not None:
        if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return True
        if isinstance(p, ast.ClassDef):
            return False
        p = parents.get(p)
    return False


def under_call_named(node, parents, names):
    p = parents.get(node)
    while p is not None and not isinstance(p, (ast.stmt,)):
        if isinstance(p, ast.Call):
            f = p.func
            n = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if n in names:
                return True
        p = parents.get(p)
    return False


def in_raise(node, parents):
    p = parents.get(node)
    while p is not None:
        if isinstance(p, ast.Raise):
            return True
        if isinstance(p, ast.stmt):
            return False
        p = parents.get(p)
    return False


def in_info_text(node, parents):
    """self.info = {"text": <here>, ...} or self.info["text"] = <here>."""
    p = parents.get(node)
    while p is not None:
        if isinstance(p, ast.Dict):
            for k, v in zip(p.keys, p.values):
                if isinstance(k, ast.Constant) and k.value == "text" and (v is node or any(v is c for c in ast.walk(v) if c is node)):
                    return True
        if isinstance(p, ast.stmt):
            return False
        p = parents.get(p)
    return False


def skip_context(node, parents):
    p = parents.get(node)
    if isinstance(p, ast.Compare) or isinstance(p, ast.Subscript) or (isinstance(p, ast.Dict) and node in p.keys):
        return True
    if isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id == "T":
        return True
    # Constant pieces inside an f-string are handled via the whole JoinedStr and not changed on their own
    if isinstance(p, (ast.JoinedStr, ast.FormattedValue)):
        return True
    return under_call_named(node, parents, JUDGE_CALLS) and not under_call_named(node, parents, {"format"})


def fstring_to_template(js: ast.JoinedStr, src: str):
    parts, args = [], []
    for v in js.values:
        if isinstance(v, ast.Constant):
            parts.append(v.value.replace("{", "{{").replace("}", "}}"))
        else:
            expr = ast.get_source_segment(src, v.value)
            idx = len(args)
            args.append(expr)
            spec = ""
            if v.format_spec is not None:
                spec = ":" + "".join(c.value for c in v.format_spec.values if isinstance(c, ast.Constant))
            conv = {-1: "", 115: "!s", 114: "!r", 97: "!a"}[v.conversion]
            parts.append("{" + str(idx) + conv + spec + "}")
    return "".join(parts), args


def py_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def relative_import(path: str) -> str:
    rel = os.path.relpath(path, start=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "seelab"))
    depth = rel.replace("\\", "/").count("/")
    if depth == 0:
        return "from .core.i18n import T"
    sub = rel.replace("\\", "/").split("/")
    if sub[0] == "core" and len(sub) == 2:
        return "from .i18n import T"
    return "from " + "." * (depth + 1) + "core.i18n import T" if sub[0] != "core" else "from ..i18n import T"


def process(path: str, dry: bool):
    src = open(path, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in src else "\n"
    src = src.replace(nl, "\n")
    tree = ast.parse(src)
    parents = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parents[c] = p
    is_node_file = os.sep + "nodes" + os.sep in path
    lines = src.split("\n")
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln.encode("utf-8")) + 1)
    b = src.encode("utf-8")

    def span(n):
        return offs[n.lineno - 1] + n.col_offset, offs[n.end_lineno - 1] + n.end_col_offset

    edits, skipped = [], []
    for node in ast.walk(tree):
        is_f = isinstance(node, ast.JoinedStr)
        is_c = isinstance(node, ast.Constant) and isinstance(node.value, str)
        if not (is_f or is_c) or is_doc(node, parents):
            continue
        text = "".join(v.value for v in node.values if isinstance(v, ast.Constant)) if is_f else node.value
        if not CJK.search(text):
            continue
        if is_c and isinstance(parents.get(node), (ast.JoinedStr, ast.FormattedValue)):
            continue
        if skip_context(node, parents):
            continue
        if not in_function(node, parents):
            skipped.append((node.lineno, text))
            continue
        if is_node_file and not (in_raise(node, parents) or in_info_text(node, parents)):
            continue
        # A JoinedStr nested inside the expression of another f-string is not handled on its own (the outer one handles it)
        if is_f and any(isinstance(a, (ast.JoinedStr, ast.FormattedValue)) for a in [parents.get(node)]):
            continue
        s, e = span(node)
        if is_f:
            tpl, args = fstring_to_template(node, src)
            new = f"T({py_str(tpl)}" + "".join(", " + a for a in args) + ")"
        else:
            new = f"T({py_str(node.value)})"
        edits.append((s, e, new, node.lineno))
    edits.sort(key=lambda x: x[0])
    # Drop the ones that contain each other (the outer one wins)
    pruned = []
    for ed in edits:
        if pruned and ed[0] < pruned[-1][1]:
            continue
        pruned.append(ed)
    if dry:
        return pruned, skipped
    out = b
    for s, e, new, _ in reversed(pruned):
        out = out[:s] + new.encode("utf-8") + out[e:]
    text = out.decode("utf-8")
    if pruned and not re.search(r"import Ts*$", text, re.M):
        imp = relative_import(path)
        mlines = text.split("\n")
        # Insert after the last top-level import
        last = 0
        t2 = ast.parse(text)
        for n in t2.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                last = n.end_lineno
        mlines.insert(last, imp)
        text = "\n".join(mlines)
    open(path, "w", encoding="utf-8", newline="").write(text.replace("\n", nl))
    return pruned, skipped


if __name__ == "__main__":
    args = sys.argv[1:]
    dry = "--dry" in args
    files = [a for a in args if not a.startswith("--")]
    tot = 0
    for f in files:
        done, skipped = process(os.path.abspath(f), dry)
        tot += len(done)
        print(f"{os.path.basename(f):24s} 改寫 {len(done):4d}  跳過（模組／類別層級）{len(skipped):3d}")
        if dry or "--show-skipped" in args:
            for ln, t in skipped:
                print(f"    跳過 {ln}: {t[:60]!r}")
    print(f"合計改寫 {tot}")
