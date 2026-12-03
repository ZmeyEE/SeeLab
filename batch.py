"""Batch run: process a whole folder of images or one video with the same project (.seelab.json), without opening a window.

Purpose: after tuning a flow in the GUI, validate it on a set of images and keep the numbers (boxes, counts, timings, errors per image).
Flow:
    load the project -> find the source node (the first "File source" by default) -> for every input: set the source path -> run graph.run() once
    -> write the result of every end node (a node with no outgoing connection) as one line of results.jsonl; with --save-images the first image output of each end node is saved as PNG

Usage (from the project folder):
    python batch.py project.seelab.json --input image_folder --out batch_out --save-images
    python batch.py project.seelab.json --input video.mp4 --max-frames 300 --out out_folder
    python batch.py project.seelab.json --input image_folder --sweep det.conf=0.1,0.25,0.5 --out out_folder
    Options: --source picks the source node id; --nodes picks the nodes to report (comma-separated, default: end nodes)
    Sweep:   --sweep node_id.param=v1,v2,...; every value runs the whole input once and writes sweep.csv (mean time and mean box count per end node)
             It answers "which threshold gives the steadiest count and how much speed does it cost"; without labels it cannot measure accuracy (see --labels).
             The mean box count is taken at the end nodes; to look at the detector itself add --nodes detector_node_id.

Behavior:
    Images are processed in file-name order; stateful nodes (trackers, background models) are reset after every image, so images do not affect each other.
    A video is processed as one continuous stream and keeps its state (tracking only makes sense that way).
    Video: looping is turned off; the run stops when the video ends or --max-frames is reached.
    shortcut: single-threaded, one image at a time; split the images over several processes if you need it faster.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seelab.core import Graph                              # noqa: E402
from seelab.core.evaluate import evaluate, evaluate_range, load_labels, read_classes  # noqa: E402
from seelab.core.export import node_results                # noqa: E402
from seelab.core.nodes.source import IMAGE_EXTS            # noqa: E402


def list_inputs(path: str) -> list[str]:
    if os.path.isdir(path):
        return [os.path.join(path, f) for f in sorted(os.listdir(path)) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    return [path]


def leaf_nodes(g: Graph) -> list[str]:
    """Nodes with no outgoing connection (the final outputs of the flow); every node has at least one output."""
    has_out = {e[0] for e in g.edges}
    return [n for n in g.topo_order() if n not in has_out]


def save_png(path: str, img: np.ndarray):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)                        # Not imwrite: it cannot write paths that contain non-ASCII characters


def run_batch(g: Graph, inputs: list[str], out_dir: str, source_id: str, targets: list[str],
              save_images: bool = False, max_frames: int = 0, preds: dict | None = None, eval_node: str | None = None) -> dict:
    """Return the summary {"processed", "failed", "seconds"}; the result file is written to out_dir/results.jsonl."""
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    if save_images:
        os.makedirs(img_dir, exist_ok=True)
    src = g.nodes[source_id]
    is_video = len(inputs) == 1 and os.path.splitext(inputs[0])[1].lower() not in IMAGE_EXTS
    if is_video:
        src.set_param("loop", False)
    done = failed = 0
    t0 = time.time()
    with open(os.path.join(out_dir, "results.jsonl"), "w", encoding="utf-8") as f:
        for path in inputs:
            src.set_param("path", path)
            frame = 0
            while True:
                outputs = g.run()
                if src.error:
                    if is_video and frame > 0:          # End of the video: the source reports "finished" at the end, which is not a failure
                        break
                    failed += 1
                    f.write(json.dumps({"input": path, "frame": frame, "error": src.error}, ensure_ascii=False) + "\n")
                    break
                rec = {"input": path, "frame": frame, "ms": round(sum(g.timings.values()), 1),
                       "errors": {n.id: n.error for n in g.nodes.values() if n.error},
                       "nodes": {nid: node_results(g.nodes[nid], outputs[nid]) for nid in targets}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if save_images:
                    stem = os.path.splitext(os.path.basename(path))[0] + (f"_{frame:05d}" if is_video else "")
                    for nid in targets:
                        img = next((v for (_, tp), v in zip(g.nodes[nid].OUTPUTS, outputs[nid]) if tp == "image" and v is not None), None)
                        if img is not None:
                            save_png(os.path.join(img_dir, f"{stem}__{nid}.png"), img)
                if preds is not None and eval_node:        # keep the boxes of the evaluated node, keyed like the ground truth
                    key = os.path.splitext(os.path.basename(path))[0] + (f"_{frame:05d}" if is_video else "")
                    preds[key] = boxes_of(g.nodes[eval_node], outputs[eval_node])
                done += 1
                frame += 1
                if not is_video or (max_frames and frame >= max_frames):
                    break
            if not is_video:
                # Different images are unrelated: reset stateful nodes (trackers, background models); otherwise the trails of the previous image eat the detections of this one.
                # close() only clears state and does not unload loaded models, so this costs almost nothing
                for n in g.nodes.values():
                    n.close()
    g.close_all()
    return {"processed": done, "failed": failed, "seconds": round(time.time() - t0, 1)}


def boxes_of(node, outs) -> list:
    """The first 'boxes' output of a node (an empty list if it has none or it produced nothing)."""
    for (_, tp), v in zip(node.OUTPUTS, outs):
        if tp == "boxes" and v is not None:
            return list(v)
    return []


def image_sizes(inputs: list[str]) -> dict:
    """{image stem: (width, height)}, needed to turn normalized YOLO label coordinates into pixels."""
    out = {}
    for p in inputs:
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            out[os.path.splitext(os.path.basename(p))[0]] = (img.shape[1], img.shape[0])
    return out


def write_metrics(out_dir: str, m: dict, map_range: float) -> None:
    """metrics.json (everything), per_class.csv and per_image.csv next to the batch results."""
    import csv
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({**m, "map_50_95": map_range}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "per_class.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt", "tp", "fp", "fn", "precision", "recall", "f1", "ap"])
        for c, d in sorted(m["per_class"].items()):
            w.writerow([c, d["gt"], d["tp"], d["fp"], d["fn"], round(d["precision"], 4), round(d["recall"], 4), round(d["f1"], 4), round(d["ap"], 4)])
    with open(os.path.join(out_dir, "per_image.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "tp", "fp", "fn"])
        for k, d in sorted(m["per_image"].items()):
            w.writerow([k, d["tp"], d["fp"], d["fn"]])


def coerce(node, key: str, text: str):
    """Convert command-line text to the parameter's type (per its Param declaration); composite parameters such as range or blob cannot be swept."""
    spec = next((p for p in node.PARAMS if p.key == key), None)
    if spec is None:
        raise KeyError(f"{node.TITLE}（{node.id}）沒有參數 {key}；可用：{[p.key for p in node.PARAMS]}")
    if spec.kind == "int":
        return int(float(text))
    if spec.kind == "float":
        return float(text)
    if spec.kind == "bool":
        return text.strip().lower() in ("1", "true", "yes", "是", "開")
    if spec.kind in ("choice", "text", "path"):
        return text
    raise ValueError(f"參數 {key}（{spec.kind}）不支援掃描")


def summarise(results_path: str, targets: list[str]) -> dict:
    """Read results.jsonl and compute, per value, the mean time and the mean box count of each end node (info.count when a node has no boxes output, None when neither exists)."""
    rows = []
    with open(results_path, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    ok = [r for r in rows if "nodes" in r]
    out = {"images": len(ok), "mean_ms": round(sum(r["ms"] for r in ok) / len(ok), 1) if ok else None}
    for t in targets:
        counts = []
        for r in ok:
            res = r["nodes"][t]
            lists = [v for v in res["outputs"].values() if isinstance(v, list)]
            c = len(lists[0]) if lists else res["info"].get("count")
            if isinstance(c, (int, float)):
                counts.append(c)
        out[f"{t}.mean_count"] = round(sum(counts) / len(counts), 2) if counts else None
    return out


def run_sweep(g: Graph, inputs: list[str], out_dir: str, source_id: str, targets: list[str], spec: str,
              save_images: bool = False, max_frames: int = 0, gts: dict | None = None, eval_node: str | None = None,
              iou_thr: float = 0.5, agnostic: bool = False) -> list[dict]:
    """spec = "node_id.param=v1,v2": run the whole input once per value, return one summary row per value and write out_dir/sweep.csv."""
    import csv
    target, _, vals = spec.partition("=")
    nid, _, key = target.partition(".")
    if nid not in g.nodes or not key or not vals:
        raise ValueError(f"--sweep 格式是 節點id.參數=值1,值2；收到 {spec!r}；專案內的節點：{list(g.nodes)}")
    node, rows = g.nodes[nid], []
    g.nodes[source_id].set_param("path", inputs[0])
    g.run()                                  # Warm-up: the first run has to load the models; without it the timing of the first value would be inflated
    for n in g.nodes.values():
        n.close()
    for text in vals.split(","):
        node.set_param(key, coerce(node, key, text))
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in text)
        sub = os.path.join(out_dir, f"sweep_{key}_{safe}")
        preds = {} if gts is not None else None
        s = run_batch(g, inputs, sub, source_id, targets, save_images, max_frames, preds, eval_node)
        row = {key: text, **summarise(os.path.join(sub, "results.jsonl"), targets), "failed": s["failed"]}
        if gts is not None:                        # accuracy columns: pick the best parameter value by F1 or mAP, not only by speed
            m = evaluate(preds, gts, iou_thr, agnostic)
            write_metrics(sub, m, evaluate_range(preds, gts, agnostic))
            row.update({"precision": round(m["precision"], 4), "recall": round(m["recall"], 4), "f1": round(m["f1"], 4), "map": round(m["map"], 4)})
        rows.append(row)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sweep.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def write_experiment(g: Graph, out_dir: str, info: dict) -> None:
    """Write experiment.json and experiment.md into out_dir: the flow, every parameter, the software versions and
    what this batch run did. The report is built from the graph as loaded (a sweep changes one parameter per value;
    the sweep spec is recorded under "batch" instead)."""
    from seelab.core import report
    os.makedirs(out_dir, exist_ok=True)
    rep = report.build_report(g, None, info.get("project", ""))
    rep["batch"] = info
    with open(os.path.join(out_dir, "experiment.json"), "w", encoding="utf-8") as f:
        f.write(report.to_json(rep))
    with open(os.path.join(out_dir, "experiment.md"), "w", encoding="utf-8") as f:
        f.write(report.to_markdown(rep))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="用專案批次處理圖片資料夾或影片")
    ap.add_argument("project", help=".seelab.json 專案檔")
    ap.add_argument("--input", required=True, help="圖片資料夾、單張圖片或影片")
    ap.add_argument("--out", default="batch_out", help="輸出資料夾（預設 batch_out）")
    ap.add_argument("--source", help="來源節點 id（預設第一個檔案來源）")
    ap.add_argument("--nodes", help="要輸出結果的節點 id，逗號分隔（預設所有終點節點）")
    ap.add_argument("--save-images", action="store_true", help="另外把終點節點的影像輸出存成 PNG")
    ap.add_argument("--sweep", help="掃描一個參數：節點id.參數=值1,值2,…（例如 det.conf=0.1,0.25,0.5）")
    ap.add_argument("--labels", help="ground truth: a folder of YOLO .txt files, a COCO .json or a .csv; adds accuracy metrics")
    ap.add_argument("--classes", help="class names for YOLO labels: a classes.txt path or a comma-separated list")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for a match (default 0.5)")
    ap.add_argument("--eval-node", help="node whose boxes are scored (default: the first end node with a boxes output)")
    ap.add_argument("--class-agnostic", action="store_true", help="ignore class names when matching")
    ap.add_argument("--max-frames", type=int, default=0, help="影片最多處理幾張（0 = 全部）")
    a = ap.parse_args(argv)
    from seelab import bootstrap
    bootstrap.init()                                     # language, plugin packs and custom modules, same as the GUI
    g = Graph.load(a.project)
    src = a.source or next((n.id for n in g.nodes.values() if n.TYPE == "file"), None)
    if src is None or src not in g.nodes or g.nodes[src].TYPE != "file":
        print("專案裡找不到「檔案來源」節點；用 --source 指定，或先在介面加一個。", file=sys.stderr)
        return 2
    inputs = list_inputs(a.input)
    if not inputs or not all(os.path.exists(p) for p in inputs):
        print(f"找不到輸入或資料夾裡沒有圖片：{a.input}", file=sys.stderr)
        return 2
    targets = a.nodes.split(",") if a.nodes else leaf_nodes(g)
    unknown = [t for t in targets if t not in g.nodes]
    if unknown:
        print(f"沒有這些節點：{unknown}；專案內的節點：{list(g.nodes)}", file=sys.stderr)
        return 2
    gts = eval_node = None
    if a.labels:
        eval_node = a.eval_node or next((t for t in targets if any(tp == "boxes" for _, tp in g.nodes[t].OUTPUTS)), None)
        if eval_node is None or eval_node not in g.nodes or not any(tp == "boxes" for _, tp in g.nodes[eval_node].OUTPUTS):
            print("--labels needs a node with a boxes output; pass --eval-node NODE_ID", file=sys.stderr)
            return 2
        try:
            gts = load_labels(a.labels, read_classes(a.classes) if a.classes else None, image_sizes(inputs))
        except (OSError, ValueError, KeyError) as e:
            print(f"cannot read the labels: {e}", file=sys.stderr)
            return 2
    info = {"argv": list(argv if argv is not None else sys.argv[1:]), "project": os.path.basename(a.project), "input": a.input,
            "inputs": len(inputs), "source": src, "targets": targets, "sweep": a.sweep or "", "max_frames": a.max_frames,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t_start = time.time()
    if a.sweep:
        try:
            rows = run_sweep(g, inputs, a.out, src, targets, a.sweep, a.save_images, a.max_frames, gts, eval_node, a.iou, a.class_agnostic)
        except (ValueError, KeyError) as e:
            print(e, file=sys.stderr)
            return 2
        info.update({"seconds": round(time.time() - t_start, 1), "sweep_rows": rows})
        write_experiment(g, a.out, info)
        cols = list(rows[0])
        print("\t".join(cols))
        for r in rows:
            print("\t".join(str(r[c]) for c in cols))
        print(f"掃描結果表：{os.path.join(a.out, 'sweep.csv')}")
        return 0
    preds = {} if gts is not None else None
    s = run_batch(g, inputs, a.out, src, targets, a.save_images, a.max_frames, preds, eval_node)
    info.update({"summary": s})
    if gts is not None:
        m = evaluate(preds, gts, a.iou, a.class_agnostic)
        m50_95 = evaluate_range(preds, gts, a.class_agnostic)
        write_metrics(a.out, m, m50_95)
        info["metrics"] = {"node": eval_node, "labels": a.labels, "iou": a.iou, "class_agnostic": a.class_agnostic, "precision": m["precision"],
                           "recall": m["recall"], "f1": m["f1"], "map_50": m["map"], "map_50_95": m50_95, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}
        print(f"accuracy on {m['images']} images (IoU>={a.iou}): precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['f1']:.3f}  "
              f"mAP@{a.iou} {m['map']:.3f}  mAP@.5:.95 {m50_95:.3f}  (TP {m['tp']} FP {m['fp']} FN {m['fn']})")
    write_experiment(g, a.out, info)
    print(f"完成：處理 {s['processed']} 張、失敗 {s['failed']} 張、花 {s['seconds']} 秒；結果在 {os.path.join(a.out, 'results.jsonl')}")
    return 1 if s["failed"] and not s["processed"] else 0


if __name__ == "__main__":
    sys.exit(main())
