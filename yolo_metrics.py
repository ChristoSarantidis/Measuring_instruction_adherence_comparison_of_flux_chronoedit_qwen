#!/usr/bin/env python3
"""
Object-insertion metrics from YOLO detections (yolo_detect.py) and the prompt file.

For every requested object in every generated image it checks:
    detected   - YOLO finds that class anywhere in the edited image
    inserted   - the edited image has MORE of that class than the original photo
                 (so objects that were already in the photo don't count)
    placed     - a NEW detection of that class (not matching an object already in
                 the original) sits at the requested position: its centre is within
                 --tol of the target point, or its box contains the target point
    right size - it is placed AND its width matches the requested size range
                 (the prompt says "roughly", so --size-tol widens the range)

Per image it also counts:
    duplicates   - extra copies of a requested class (the prompt asked for exactly one)
    unrequested  - new detections of classes that were NOT requested
    precision    - share of new detections that are requested classes

The original photos get a "detected" rate too: how many requested classes YOLO
already finds before any editing (the baseline).

Outputs (in <results>/metrics/):
    metrics_summary.csv     by model, by model+resolution, by model+scene, ...
    metrics_per_class.csv   by model and object class
    metrics_per_image.csv   one row per image
    metrics_per_object.csv  one row per requested object, with distances and sizes
    metrics_info.txt        the settings used

Usage:
    python yolo_metrics.py
    python yolo_metrics.py --conf 0.5 --tol 0.15
    python yolo_metrics.py --prompts prompts.txt     # single-object prompt file
"""

import argparse
import csv
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

ORIGINAL = "Original"
RES_ORDER = ["720p", "1080p", "2K", "4K"]
SOURCE_ORDER = ["FLUX", "QWEN", "CHRONO"]
SCENE_ORDER = ["indoor", "outdoor"]

# Multi-object prompts give exact target points. Single-object prompts (prompts.txt)
# only give words, so these approximate points are used for them instead.
POSITION_POINTS = {
    "left side": (20, 60), "right side": (80, 60), "center": (50, 55),
    "lower-left area": (25, 80), "lower-right area": (75, 80), "foreground": (50, 80),
    "upper part of the image, flying in the sky": (50, 15),
}

MULTI_LINE = re.compile(
    r"^\d+\.\s+An?\s+(?P<name>.+?)\s+-\s+(?P<pos>.+?)\s+"
    r"\(centered around x=(?P<x>[\d.]+)%,\s*y=(?P<y>[\d.]+)% of the image\)", re.I)
SINGLE_POS = re.compile(r"Place it in the (?P<pos>.+?) of the image\.", re.I)
SIZE_RANGE = re.compile(r"roughly (?P<lo>[\d.]+)-(?P<hi>[\d.]+)% of the image width", re.I)


# ---------------- Prompt file ----------------
def parse_prompts(path):
    """{figure: {"scene": ..., "targets": [{class_id, class_name, x, y, size_min, size_max, position}]}}"""
    entries, current, section = {}, None, None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            m = re.match(r"^==== (.+) ====$", s)
            if m:
                current = {"scene": "", "classes": {}, "prompt": []}
                entries[m.group(1)] = current
                section = None
                continue
            if current is None:
                continue
            if s.startswith("Scene:"):
                current["scene"] = s.split(":", 1)[1].strip()
                section = None
            elif s.startswith("Classes:") or s.startswith("Class:"):
                for cid, cname in re.findall(r"(\d+) \(([^)]+)\)", s):
                    current["classes"][cname.lower()] = int(cid)
                section = None
            elif s == "Images:":
                section = "images"
            elif s == "Prompt:":
                section = "prompt"
            elif s == "":
                section = None
            elif section == "prompt":
                current["prompt"].append(s)

    prompts = {}
    for figure, e in entries.items():
        targets = []
        for line in e["prompt"]:
            m = MULTI_LINE.match(line)
            if not m:
                continue
            name = m.group("name").strip().lower()
            if name not in e["classes"]:
                print(f"[!] {figure}: '{name}' is not in its Classes line; skipped")
                continue
            size = SIZE_RANGE.search(line)
            targets.append({
                "class_id": e["classes"][name], "class_name": name,
                "x": float(m.group("x")), "y": float(m.group("y")), "position": m.group("pos"),
                "size_min": float(size.group("lo")) if size else None,
                "size_max": float(size.group("hi")) if size else None,
            })

        if not targets and len(e["classes"]) == 1:          # single-object prompt file
            text = " ".join(e["prompt"])
            name, cid = next(iter(e["classes"].items()))
            pos = SINGLE_POS.search(text)
            point = POSITION_POINTS.get(pos.group("pos").lower()) if pos else None
            size = SIZE_RANGE.search(text)
            if point:
                targets.append({
                    "class_id": cid, "class_name": name, "x": point[0], "y": point[1],
                    "position": pos.group("pos"),
                    "size_min": float(size.group("lo")) if size else None,
                    "size_max": float(size.group("hi")) if size else None,
                })
            else:
                print(f"[!] {figure}: could not read the position; skipped")

        if targets:
            prompts[figure] = {"scene": e["scene"], "targets": targets}
    return prompts


# ---------------- Detections ----------------
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_detections(results_dir, conf):
    images = read_csv(os.path.join(results_dir, "images.csv"))
    dets = defaultdict(list)
    for r in read_csv(os.path.join(results_dir, "detections.csv")):
        if float(r["conf"]) < conf:
            continue
        cx, cy, w, h = (float(r[k]) for k in ("cx", "cy", "w", "h"))
        key = (r["scene"], r["source"], r["resolution"], r["figure"])
        dets[key].append({
            "class_id": int(r["class_id"]), "class_name": r["class_name"], "conf": float(r["conf"]),
            "cx": cx, "cy": cy, "w": w, "h": h,
            "box": (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
        })
    return images, dets


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mark_pre_existing(dets, originals, threshold):
    """A detection is pre-existing if it overlaps a same-class detection in the original
    photo (IoU >= threshold). One-to-one, best overlaps first."""
    pairs = sorted(((iou(d["box"], o["box"]), i, j)
                    for i, d in enumerate(dets) for j, o in enumerate(originals)
                    if d["class_id"] == o["class_id"]), reverse=True)
    used_d, used_o = set(), set()
    for value, i, j in pairs:
        if value < threshold:
            break
        if i not in used_d and j not in used_o:
            used_d.add(i)
            used_o.add(j)
    for i, d in enumerate(dets):
        d["pre_existing"] = i in used_d


def contains(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


# ---------------- Evaluation ----------------
def evaluate(info, targets, dets, originals, args):
    """Returns (object rows, image row) for one generated image."""
    mark_pre_existing(dets, originals, args.iou)
    original_count = Counter(o["class_id"] for o in originals)
    requested = {t["class_id"] for t in targets}
    new = [d for d in dets if not d["pre_existing"]]

    objects = []
    for t in targets:
        c = t["class_id"]
        tx, ty = t["x"] / 100, t["y"] / 100
        of_class = [d for d in dets if d["class_id"] == c]
        candidates = [d for d in new if d["class_id"] == c]
        for d in candidates:
            d["dist"] = math.hypot(d["cx"] - tx, d["cy"] - ty)

        on_target = [d for d in candidates if d["dist"] <= args.tol or contains(d["box"], tx, ty)]
        if on_target:
            best, placed = max(on_target, key=lambda d: d["conf"]), True
        else:
            best = min(candidates, key=lambda d: d["dist"]) if candidates else None
            placed = False

        width = best["w"] * 100 if best else None
        right_size = False
        if placed and t["size_min"] is not None:
            right_size = (t["size_min"] * (1 - args.size_tol) <= width
                          <= t["size_max"] * (1 + args.size_tol))

        objects.append({
            **info, "class_id": c, "class_name": t["class_name"],
            "target_x_pct": t["x"], "target_y_pct": t["y"],
            "detected": int(bool(of_class)),
            "inserted": int(len(of_class) > original_count[c]),
            "placed": int(placed), "right_size": int(right_size),
            "conf": round(best["conf"], 4) if best else "",
            "max_conf": round(max(d["conf"] for d in of_class), 4) if of_class else "",
            "dist_to_target": round(best["dist"], 4) if best else "",
            "width_pct": round(width, 2) if best else "",
            "size_min_pct": t["size_min"] if t["size_min"] is not None else "",
            "size_max_pct": t["size_max"] if t["size_max"] is not None else "",
            "n_in_edited": len(of_class), "n_in_original": original_count[c],
            "n_new": len(candidates),
        })

    new_requested = sum(1 for d in new if d["class_id"] in requested)
    image = {
        **info, "n_targets": len(targets),
        "detected": sum(o["detected"] for o in objects),
        "inserted": sum(o["inserted"] for o in objects),
        "placed": sum(o["placed"] for o in objects),
        "right_size": sum(o["right_size"] for o in objects),
        "new_detections": len(new),
        "new_requested": new_requested,
        "unrequested": len(new) - new_requested,
        "duplicates": sum(max(0, o["n_new"] - 1) for o in objects),
        "n_detections": len(dets), "n_original_detections": len(originals),
    }
    return objects, image


def baseline(info, targets, originals):
    """Original photo: which requested classes YOLO already finds before editing."""
    found = {o["class_id"] for o in originals}
    return {**info, "n_targets": len(targets),
            "detected": sum(1 for t in targets if t["class_id"] in found),
            "n_detections": len(originals)}


# ---------------- Summaries ----------------
def pct(num, den):
    return round(100.0 * num / den, 1) if den else ""


def summarize(image_rows, object_rows, keys):
    groups = defaultdict(lambda: {"images": [], "objects": []})
    for r in image_rows:
        groups[tuple(r[k] for k in keys)]["images"].append(r)
    for o in object_rows:
        groups[tuple(o[k] for k in keys)]["objects"].append(o)

    rows = []
    for key, g in groups.items():
        imgs, objs = g["images"], g["objects"]
        targets = sum(r["n_targets"] for r in imgs)
        row = dict(zip(keys, key))
        row.update({"images": len(imgs), "targets": targets,
                    "detected_pct": pct(sum(r["detected"] for r in imgs), targets)})
        if imgs and imgs[0]["source"] != ORIGINAL:
            placed = [o for o in objs if o["placed"]]
            new = sum(r["new_detections"] for r in imgs)
            row.update({
                "inserted_pct": pct(sum(r["inserted"] for r in imgs), targets),
                "placed_pct": pct(sum(r["placed"] for r in imgs), targets),
                "placed_right_size_pct": pct(sum(r["right_size"] for r in imgs), targets),
                "mean_conf_placed": round(sum(o["conf"] for o in placed) / len(placed), 3) if placed else "",
                "new_precision_pct": pct(sum(r["new_requested"] for r in imgs), new),
                "unrequested_per_image": round(sum(r["unrequested"] for r in imgs) / len(imgs), 2),
                "duplicates_per_image": round(sum(r["duplicates"] for r in imgs) / len(imgs), 2),
            })
        rows.append(row)
    return rows


def summarize_classes(object_rows):
    groups = defaultdict(list)
    for o in object_rows:
        groups[(o["source"], o["class_name"])].append(o)
    rows = []
    for (source, name), objs in groups.items():
        n = len(objs)
        placed = [o for o in objs if o["placed"]]
        rows.append({
            "source": source, "class_name": name, "targets": n,
            "in_original_pct": pct(sum(1 for o in objs if o["n_in_original"] > 0), n),
            "detected_pct": pct(sum(o["detected"] for o in objs), n),
            "inserted_pct": pct(sum(o["inserted"] for o in objs), n),
            "placed_pct": pct(len(placed), n),
            "placed_right_size_pct": pct(sum(o["right_size"] for o in objs), n),
            "mean_conf_placed": round(sum(o["conf"] for o in placed) / len(placed), 3) if placed else "",
        })
    return rows


def order(value, preferred):
    return (preferred.index(value), "") if value in preferred else (len(preferred), str(value))


def sort_rows(rows):
    def key(r):
        source = r.get("source", "")
        return (source == ORIGINAL, order(source, SOURCE_ORDER), order(r.get("scene", ""), SCENE_ORDER),
                order(r.get("resolution", ""), RES_ORDER), str(r.get("class_name", "")))
    return sorted(rows, key=key)


SUMMARY_FIELDS = ["level", "source", "scene", "resolution", "images", "targets", "detected_pct",
                  "inserted_pct", "placed_pct", "placed_right_size_pct", "mean_conf_placed",
                  "new_precision_pct", "unrequested_per_image", "duplicates_per_image"]


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def print_table(title, rows, label_keys):
    cols = [("detected_pct", "detected%"), ("inserted_pct", "inserted%"), ("placed_pct", "placed%"),
            ("placed_right_size_pct", "size-ok%"), ("mean_conf_placed", "conf"),
            ("new_precision_pct", "precision%"), ("unrequested_per_image", "extra/img"),
            ("duplicates_per_image", "dupl/img")]
    print(f"\n{title}")
    head = " ".join(f"{k:>10s}" for k in label_keys) + " " + " ".join(f"{h:>10s}" for _, h in cols)
    print(head)
    print("-" * len(head))
    for r in rows:
        left = " ".join(f"{str(r.get(k, '')):>10s}" for k in label_keys)
        print(left + " " + " ".join(f"{str(r.get(c, '')):>10s}" for c, _ in cols))


# ---------------- Main ----------------
def main():
    default_base = os.environ.get("FLUX_BASE_DIR", os.path.expanduser("[YOUR_PATH]"))
    ap = argparse.ArgumentParser(description="Object-insertion metrics from YOLO detections.")
    ap.add_argument("--base", default=default_base, help=f"Dataset folder (default {default_base})")
    ap.add_argument("--results", default="", help="yolo_detect.py output (default <base>/yolo_results)")
    ap.add_argument("--prompts", default="", help="Prompt file (default <base>/prompts_all_objects.txt)")
    ap.add_argument("--out", default="", help="Metrics folder (default <results>/metrics)")
    ap.add_argument("--conf", type=float, default=0.25, help="Minimum detection confidence (default 0.25)")
    ap.add_argument("--tol", type=float, default=0.15,
                    help="Max distance from the target point, as a fraction of the image (default 0.15)")
    ap.add_argument("--iou", type=float, default=0.5,
                    help="Overlap with an original object that makes a detection pre-existing (default 0.5)")
    ap.add_argument("--size-tol", type=float, default=0.5,
                    help="How far outside the requested size range still counts, 0.5 = +/-50%% (default 0.5)")
    args = ap.parse_args()

    base = os.path.abspath(os.path.expanduser(args.base))
    results = os.path.abspath(os.path.expanduser(args.results)) if args.results else os.path.join(base, "yolo_results")
    prompts_path = os.path.expanduser(args.prompts) if args.prompts else os.path.join(base, "prompts_all_objects.txt")
    if not os.path.isabs(prompts_path) and not os.path.isfile(prompts_path):
        prompts_path = os.path.join(base, prompts_path)
    out = os.path.abspath(os.path.expanduser(args.out)) if args.out else os.path.join(results, "metrics")

    for path in (prompts_path, os.path.join(results, "images.csv"), os.path.join(results, "detections.csv")):
        if not os.path.isfile(path):
            raise SystemExit(f"Not found: {path}\nRun yolo_detect.py first, or check --base/--results/--prompts.")

    prompts = parse_prompts(prompts_path)
    images, dets = load_detections(results, args.conf)
    print(f"Prompts: {len(prompts)} figures from {prompts_path}")
    print(f"Images:  {len(images)} from {results}")

    originals_present = {(r["scene"], r["resolution"], r["figure"]) for r in images if r["source"] == ORIGINAL}
    image_rows, object_rows, no_prompt, no_original = [], [], set(), set()

    for r in images:
        figure = r["figure"]
        if figure not in prompts:
            no_prompt.add(figure)
            continue
        targets = prompts[figure]["targets"]
        info = {"scene": r["scene"], "source": r["source"], "resolution": r["resolution"],
                "figure": figure, "image_path": r["image_path"]}
        originals = dets.get((r["scene"], ORIGINAL, r["resolution"], figure), [])

        if r["source"] == ORIGINAL:
            image_rows.append(baseline(info, targets, originals))
            continue
        if (r["scene"], r["resolution"], figure) not in originals_present:
            no_original.add((r["scene"], r["resolution"], figure))
        edited = [dict(d) for d in dets.get((r["scene"], r["source"], r["resolution"], figure), [])]
        objects, image = evaluate(info, targets, edited, originals, args)
        object_rows += objects
        image_rows.append(image)

    if no_prompt:
        print(f"[!] No prompt for {len(no_prompt)} figure name(s), skipped: {sorted(no_prompt)[:5]}")
    if no_original:
        print(f"[!] {len(no_original)} generated image(s) have no original to compare with; "
              f"'inserted' and pre-existing checks assume an empty original for them.")
    if not object_rows:
        raise SystemExit("No generated images could be matched to the prompt file.")

    levels = [("model", ["source"]), ("model+resolution", ["source", "resolution"]),
              ("model+scene", ["source", "scene"]), ("model+scene+resolution", ["source", "scene", "resolution"])]
    summary = []
    for level, keys in levels:
        for row in sort_rows(summarize(image_rows, object_rows, keys)):
            summary.append({"level": level, **{k: row.get(k, "all") for k in ("source", "scene", "resolution")}, **row})

    per_class = sort_rows(summarize_classes(object_rows))

    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, "metrics_summary.csv"), SUMMARY_FIELDS, summary)
    write_csv(os.path.join(out, "metrics_per_class.csv"),
              ["source", "class_name", "targets", "in_original_pct", "detected_pct", "inserted_pct",
               "placed_pct", "placed_right_size_pct", "mean_conf_placed"], per_class)
    write_csv(os.path.join(out, "metrics_per_image.csv"),
              ["scene", "source", "resolution", "figure", "image_path", "n_targets", "detected", "inserted",
               "placed", "right_size", "new_detections", "new_requested", "unrequested", "duplicates",
               "n_detections", "n_original_detections"], sort_rows(image_rows))
    write_csv(os.path.join(out, "metrics_per_object.csv"),
              ["scene", "source", "resolution", "figure", "class_id", "class_name", "target_x_pct",
               "target_y_pct", "detected", "inserted", "placed", "right_size", "conf", "max_conf",
               "dist_to_target", "width_pct", "size_min_pct", "size_max_pct", "n_in_edited",
               "n_in_original", "n_new", "image_path"], sort_rows(object_rows))
    with open(os.path.join(out, "metrics_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}\nPrompts: {prompts_path}\nDetections: {results}\n"
                f"Confidence threshold: {args.conf}\nPosition tolerance: {args.tol}\n"
                f"Pre-existing IoU: {args.iou}\nSize tolerance: {args.size_tol}\n")

    print_table("By model", [r for r in summary if r["level"] == "model"], ["source"])
    print_table("By model and resolution", [r for r in summary if r["level"] == "model+resolution"],
                ["source", "resolution"])
    print(f"\nCSV files written to: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
