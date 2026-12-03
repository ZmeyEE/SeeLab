"""Experiment report: a human-readable and machine-readable record of a flow and every parameter in it.

Why: SeeLab is an experiment bench. To reproduce or compare a result later you need to know exactly which
nodes ran, how they were wired, what every parameter was set to (and which ones differ from the defaults),
and what software it ran on. The project file has the data but is not meant to be read by people.

    build_report(graph, last=None)  -> dict   everything below, as plain data (JSON-serializable)
    to_markdown(report) / to_csv(report) / to_json(report)
    write_report(path, graph, last, preview_png)  picks the format from the file extension
    diff_reports(a, b) / diff_to_markdown(d)      what changed between two experiments (parameters, nodes, wiring, software versions)

The report text follows the current UI language (see core/i18n.py): headings and parameter labels are
translated, parameter keys and values are not.
No Qt dependency, so it can be used from batch.py and tests.
"""
import csv
import datetime
import importlib.metadata
import io
import json
import os
import platform
import sys

import cv2

from .. import __version__
from .i18n import T, get_lang
from .node import title_of

PACKAGES = ("numpy", "opencv-contrib-python", "opencv-python", "PyQt6", "torch", "torchvision", "ultralytics", "mediapipe",
            "onnxruntime", "rapidocr-onnxruntime", "transformers", "supervision", "trackers", "scikit-image", "zxing-cpp")


def environment_info() -> dict:
    """Software versions that can change a result. Only packages that are installed are listed."""
    pkgs = {}
    for name in PACKAGES:
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    info = {"seelab": __version__, "python": platform.python_version(), "platform": platform.platform(),
            "opencv": cv2.__version__, "packages": pkgs}
    torch = sys.modules.get("torch")           # do not import torch just for the report (slow); report the GPU if it is already loaded
    if torch is not None:
        try:
            info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        except Exception:  # noqa: BLE001  a broken CUDA install must not break the report
            info["gpu"] = "unknown"
    return info


def _fmt_value(spec, value) -> str:
    """Printable form of a parameter value. Embedded images (blob) are summarized instead of dumped."""
    if spec.kind == "blob":
        if not value:
            return ""
        from .nodes.util import decode_blob
        img = decode_blob(value)
        return f"<embedded image {img.shape[1]}x{img.shape[0]}>" if img is not None else "<embedded image>"
    if spec.kind == "bool":
        return "true" if value else "false"
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple)) else str(value)


def _node_rows(node, last):
    rows = []
    for spec in node.PARAMS:
        value = node.params[spec.key]
        default = list(spec.default) if spec.kind == "range" else spec.default
        rows.append({"key": spec.key, "label": T(spec.label), "kind": spec.kind, "value": _fmt_value(spec, value),
                     "default": _fmt_value(spec, default), "changed": value != default})
    entry = {"id": node.id, "type": node.TYPE, "title": title_of(type(node)), "title_zh": node.TITLE,
             "title_en": node.TITLE_EN or node.TITLE, "bypass": node.bypass, "params": rows}
    if last:
        entry["last_run"] = {"ms": round(last.get("ms", {}).get(node.id, 0.0), 2), "text": last.get("infos", {}).get(node.id, {}).get("text", ""),
                             "error": last.get("errors", {}).get(node.id, "")}
    return entry


def build_report(graph, last: dict | None = None, project_name: str = "") -> dict:
    """last = {"ms": {id: ms}, "infos": {id: info}, "errors": {id: text}} from the most recent run, or None."""
    order = graph.topo_order()
    edges = []
    for s, sp, d, dp in graph.edges:
        edges.append({"from": s, "from_port": T(graph.nodes[s].OUTPUTS[sp][0]), "to": d, "to_port": T(graph.nodes[d].INPUTS[dp][0])})
    nodes = [_node_rows(graph.nodes[i], last) for i in order]
    return {"seelab_report": 1, "created": datetime.datetime.now().isoformat(timespec="seconds"), "language": get_lang(),
            "project": project_name, "environment": environment_info(), "nodes": nodes, "edges": edges,
            "changed_parameters": sum(1 for n in nodes for r in n["params"] if r["changed"]),
            "total_run_ms": round(sum(last.get("ms", {}).values()), 2) if last else None,
            "flow": graph.to_dict()}          # the full project, so a report can be turned back into a runnable flow


def to_json(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2)


def to_csv(report: dict) -> str:
    """One row per parameter: handy for spreadsheets and for diffing two experiments."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["node_id", "node_type", "node_title", "disabled", "param_key", "param_label", "kind", "value", "default", "changed"])
    for n in report["nodes"]:
        for r in n["params"]:
            w.writerow([n["id"], n["type"], n["title"], n["bypass"], r["key"], r["label"], r["kind"], r["value"], r["default"], r["changed"]])
        if not n["params"]:
            w.writerow([n["id"], n["type"], n["title"], n["bypass"], "", "", "", "", "", ""])
    return buf.getvalue()


def _md_cell(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def to_markdown(report: dict, preview_name: str = "") -> str:
    """preview_name: file name of a preview image saved next to the report (referenced if given)."""
    L = [f"# {T('SeeLab 實驗報告')}", ""]
    L.append(f"- {T('建立時間')}: {report['created']}")
    if report["project"]:
        L.append(f"- {T('專案')}: {report['project']}")
    L.append(f"- {T('節點數')}: {len(report['nodes'])}  {T('已修改的參數')}: {report['changed_parameters']}")
    if report["total_run_ms"] is not None:
        L.append(f"- {T('上次執行總耗時')}: {report['total_run_ms']} ms")
    L += ["", f"## {T('環境')}", "", f"| {T('項目')} | {T('版本')} |", "|---|---|"]
    env = report["environment"]
    rows = [("SeeLab", env["seelab"]), ("Python", env["python"]), (T("作業系統"), env["platform"]), ("OpenCV", env["opencv"])]
    rows += [(k, v) for k, v in env["packages"].items()]
    if "gpu" in env:
        rows.append(("GPU", env["gpu"]))
    L += [f"| {_md_cell(a)} | {_md_cell(b)} |" for a, b in rows]
    if preview_name:
        L += ["", f"## {T('預覽')}", "", f"![{T('預覽')}]({preview_name})"]
    L += ["", f"## {T('連線')}", ""]
    title = {n["id"]: f"{n['id']} ({n['title']})" for n in report["nodes"]}
    L += [f"{i}. {title[e['from']]} · {e['from_port']} → {title[e['to']]} · {e['to_port']}" for i, e in enumerate(report["edges"], 1)] or [T("（沒有連線）")]
    L += ["", f"## {T('節點與參數')}"]
    for i, n in enumerate(report["nodes"], 1):
        L += ["", f"### {i}. {n['id']} — {n['title']} (`{n['type']}`)" + (f"  **{T('已停用')}**" if n["bypass"] else "")]
        if "last_run" in n:
            lr = n["last_run"]
            L.append(f"{T('上次執行')}: {lr['ms']} ms" + (f"  {lr['text']}" if lr["text"] else "") + (f"  **{T('錯誤')}: {lr['error']}**" if lr["error"] else ""))
        if n["params"]:
            L += ["", f"| {T('參數')} | key | {T('值')} | {T('預設值')} |", "|---|---|---|---|"]
            for r in n["params"]:
                mark = "✱ " if r["changed"] else ""
                val = f"**{_md_cell(r['value'])}**" if r["changed"] else _md_cell(r["value"])
                L.append(f"| {mark}{_md_cell(r['label'])} | `{r['key']}` | {val} | {_md_cell(r['default'])} |")
        else:
            L += ["", T("（這個節點沒有參數）")]
    L += ["", f"> ✱ = {T('和預設值不同')}", ""]
    return "\n".join(L)


def write_report(path: str, graph, last: dict | None = None, preview_png=None, project_name: str = "") -> str:
    """Write the report; the format comes from the extension (.md, .csv, .json). Returns the path written.
    For Markdown, preview_png (a callable that writes the image to a given path, or None) saves the preview next to it."""
    report = build_report(graph, last, project_name)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        text, enc = to_csv(report), "utf-8-sig"          # utf-8-sig so Excel opens Chinese text correctly
    elif ext == ".json":
        text, enc = to_json(report), "utf-8"
    else:
        preview_name = ""
        if preview_png is not None:
            preview_name = os.path.splitext(os.path.basename(path))[0] + "_preview.png"
            preview_png(os.path.join(os.path.dirname(path), preview_name))
        text, enc = to_markdown(report, preview_name), "utf-8"
    with open(path, "w", encoding=enc, newline="") as f:
        f.write(text)
    return path


# ---------- comparing two experiments ----------
def diff_reports(a: dict, b: dict) -> dict:
    """Compare two reports (as returned by build_report / read from experiment.json) and list what differs.

    Returns {"params": [{"node", "type", "key", "label", "a", "b"}], "nodes_only_in_a": [ids], "nodes_only_in_b": [ids],
             "disabled": [{"node", "a", "b"}], "edges_only_in_a": [...], "edges_only_in_b": [...], "packages": [{"name", "a", "b"}]}.
    Nodes are matched by id, so compare experiments that come from the same flow (a flow with renumbered nodes looks entirely different)."""
    na = {n["id"]: n for n in a["nodes"]}
    nb = {n["id"]: n for n in b["nodes"]}
    out = {"params": [], "nodes_only_in_a": sorted(set(na) - set(nb)), "nodes_only_in_b": sorted(set(nb) - set(na)), "disabled": []}
    for nid in sorted(set(na) & set(nb)):
        x, y = na[nid], nb[nid]
        if x["bypass"] != y["bypass"]:
            out["disabled"].append({"node": nid, "a": x["bypass"], "b": y["bypass"]})
        va = {r["key"]: r for r in x["params"]}
        for r in y["params"]:
            old = va.get(r["key"])
            if old is not None and old["value"] != r["value"]:
                out["params"].append({"node": nid, "type": y["type"], "key": r["key"], "label": r["label"], "a": old["value"], "b": r["value"]})
    ea = {(e["from"], e["from_port"], e["to"], e["to_port"]) for e in a["edges"]}
    eb = {(e["from"], e["from_port"], e["to"], e["to_port"]) for e in b["edges"]}
    out["edges_only_in_a"], out["edges_only_in_b"] = sorted(ea - eb), sorted(eb - ea)
    def versions(rep):
        env = rep["environment"]
        return {"python": env.get("python"), "opencv": env.get("opencv"), **env.get("packages", {})}
    pa, pb = versions(a), versions(b)
    out["packages"] = [{"name": k, "a": pa.get(k), "b": pb.get(k)} for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)]
    return out


def diff_to_markdown(d: dict, name_a: str = "A", name_b: str = "B") -> str:
    """Readable form of diff_reports(); sections with nothing to report are left out."""
    L = [f"# {T('實驗比較')}: {name_a} → {name_b}", ""]
    if d["params"]:
        L += [f"## {T('不同的參數')}", "", f"| {T('節點')} | {T('參數')} | key | {name_a} | {name_b} |", "|---|---|---|---|---|"]
        L += [f"| {_md_cell(r['node'])} ({_md_cell(r['type'])}) | {_md_cell(r['label'])} | `{r['key']}` | {_md_cell(r['a'])} | **{_md_cell(r['b'])}** |" for r in d["params"]]
        L.append("")
    if d["disabled"]:
        L += [f"## {T('停用狀態不同')}", ""] + [f"- {x['node']}: {x['a']} → {x['b']}" for x in d["disabled"]] + [""]
    if d["nodes_only_in_a"] or d["nodes_only_in_b"]:
        L += [f"## {T('節點差異')}", ""]
        L += [f"- {T('只在')} {name_a}: {', '.join(d['nodes_only_in_a']) or '-'}", f"- {T('只在')} {name_b}: {', '.join(d['nodes_only_in_b']) or '-'}", ""]
    if d["edges_only_in_a"] or d["edges_only_in_b"]:
        L += [f"## {T('連線差異')}", ""]
        L += [f"- {name_a}: {s} · {sp} → {t} · {tp}" for s, sp, t, tp in d["edges_only_in_a"]]
        L += [f"- {name_b}: {s} · {sp} → {t} · {tp}" for s, sp, t, tp in d["edges_only_in_b"]] + [""]
    if d["packages"]:
        L += [f"## {T('軟體版本差異')}", "", f"| {T('套件')} | {name_a} | {name_b} |", "|---|---|---|"]
        L += [f"| {p['name']} | {p['a'] or '-'} | {p['b'] or '-'} |" for p in d["packages"]] + [""]
    if len(L) == 2:
        L += [T("兩個實驗完全相同（流程、參數與軟體版本）。"), ""]
    return "\n".join(L)
