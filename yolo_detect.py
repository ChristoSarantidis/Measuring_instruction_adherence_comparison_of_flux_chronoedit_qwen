#!/usr/bin/env python3
"""
Run YOLO on every generated image, plus the original photos as a baseline, and
save one folder per image containing:

    <FIG>_annotated.jpg   the image with boxes, class names and confidences drawn
    <FIG>.txt             Path / Class / Conf for every detection

Input (under --base, default [YOUR_PATH]):
    indoor/Generated_from_FLUX/<720p...>/INDOOR_FIG_1.jpg
    indoor/Generated_from_QWEN/<720p...>/...
    indoor/Generated_from_CHRONO/<720p...>/...
    indoor/720p/INDOOR_FIG_1.jpg        original photos (baseline for the metrics)
    outdoor/...                         same layout

Output (under --out, default <base>/yolo_results), mirroring the input:
    indoor/Generated_from_FLUX/<720p...>/INDOOR_FIG_1/INDOOR_FIG_1.txt
    indoor/Generated_from_FLUX/<720p...>/INDOOR_FIG_1/INDOOR_FIG_1_annotated.jpg
    indoor/Original/720p/INDOOR_FIG_1/...
    detections.csv     one row per detection, with boxes (used by yolo_metrics.py)
    images.csv         one row per image, including images with no detections
    run_info.txt       model and settings used, for your methodology

Usage:
    python yolo_detect.py --dry-run      # list what was found, load nothing
    python yolo_detect.py                # run YOLO on everything
    python yolo_detect.py --weights yolo11x.pt --conf 0.25 --imgsz 640 --device 0
"""

import argparse
import csv
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime

SCENES = ["indoor", "outdoor"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GENERATED_PREFIX = "Generated_from_"
ORIGINAL = "Original"

# Resolution folders: originals are named exactly like this (any case); generated
# folders only need to start with it (e.g. 720p_LAMA, 4k_CHRONO_BF16).
RES_NAMES = {"720p": "720p", "1080p": "1080p", "2k": "2K", "4k": "4K"}
RES_PREFIX = re.compile(r"(?i)^(720p|1080p|2k|4k)")
RES_ORDER = ["720p", "1080p", "2K", "4K"]

IMAGE_FIELDS = ["scene", "source", "resolution", "res_folder", "figure", "image_path",
                "img_w", "img_h", "n_detections", "txt_path", "annotated_path"]
DET_FIELDS = ["scene", "source", "resolution", "res_folder", "figure", "image_path",
              "img_w", "img_h", "class_id", "class_name", "conf",
              "x1", "y1", "x2", "y2", "cx", "cy", "w", "h"]


# ---------------- Finding the images ----------------
def natural_key(text):
    """Sort FIG_2 before FIG_10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def is_image(name):
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def resolution_of(folder):
    m = RES_PREFIX.match(folder)
    return RES_NAMES[m.group(1).lower()] if m else folder


def make_item(scene, source, group, rel_dir, path):
    return {
        "scene": scene,
        "source": source,                 # FLUX / QWEN / CHRONO / Original
        "group": group,                   # output folder name (Generated_from_X / Original)
        "res_folder": rel_dir,            # folder name as it is on disk, e.g. 720p_LAMA
        "resolution": resolution_of(rel_dir.split(os.sep)[0]),
        "figure": os.path.splitext(os.path.basename(path))[0],
        "path": path,
    }


def find_images(base, include_originals=True):
    items, loose = [], []
    for scene in SCENES:
        scene_dir = os.path.join(base, scene)
        if not os.path.isdir(scene_dir):
            print(f"[!] Scene folder not found: {scene_dir}")
            continue

        for entry in sorted(os.listdir(scene_dir), key=natural_key):
            top = os.path.join(scene_dir, entry)
            if not os.path.isdir(top):
                continue

            if entry.startswith(GENERATED_PREFIX):
                source = entry[len(GENERATED_PREFIX):]
                for dirpath, dirnames, filenames in os.walk(top):
                    dirnames.sort(key=natural_key)
                    rel = os.path.relpath(dirpath, top)
                    for f in sorted(filenames, key=natural_key):
                        if not is_image(f):
                            continue
                        path = os.path.join(dirpath, f)
                        if rel == ".":
                            loose.append(path)   # no resolution folder above it
                        else:
                            items.append(make_item(scene, source, entry, rel, path))

            elif include_originals and entry.lower() in RES_NAMES:
                for f in sorted(os.listdir(top), key=natural_key):
                    path = os.path.join(top, f)
                    if os.path.isfile(path) and is_image(f):
                        items.append(make_item(scene, ORIGINAL, ORIGINAL, entry, path))

    for p in loose[:5]:
        print(f"[!] Skipping image outside a resolution folder: {p}")
    return items


def print_inventory(items):
    counts = Counter((it["scene"], it["source"], it["resolution"]) for it in items)
    sources = sorted({k[1] for k in counts}, key=lambda s: (s == ORIGINAL, s))
    print(f"\nFound {len(items)} images:")
    print(f"  {'scene':8s} {'source':10s} " + " ".join(f"{r:>6s}" for r in RES_ORDER))
    for scene in SCENES:
        for source in sources:
            row = [counts.get((scene, source, r), 0) for r in RES_ORDER]
            if any(row):
                print(f"  {scene:8s} {source:10s} " + " ".join(f"{n:6d}" for n in row))
    others = {k[2] for k in counts} - set(RES_ORDER)
    if others:
        print(f"  [!] Folders with an unrecognised resolution name: {sorted(others)}")


# ---------------- Writing the results ----------------
def write_txt(path, image_path, dets, conf):
    lines = [f"Path-> {image_path}", ""]
    if not dets:
        lines.append(f"No detections (confidence >= {conf})")
    for d in dets:
        lines += [f"Class-> {d['class_id']}: {d['class_name']}",
                  f"Conf-> {d['conf']:.2f}",
                  ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def detections_from(result, names, item):
    h, w = result.orig_shape
    dets = []
    boxes = result.boxes
    if boxes is not None and len(boxes):
        for c, p, (x1, y1, x2, y2) in zip(boxes.cls.int().tolist(), boxes.conf.tolist(),
                                          boxes.xyxy.tolist()):
            x1, x2 = max(0.0, x1), min(float(w), x2)
            y1, y2 = max(0.0, y1), min(float(h), y2)
            dets.append({
                "scene": item["scene"], "source": item["source"],
                "resolution": item["resolution"], "res_folder": item["res_folder"],
                "figure": item["figure"], "image_path": item["path"],
                "img_w": w, "img_h": h,
                "class_id": int(c), "class_name": names[int(c)], "conf": round(float(p), 4),
                "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                "cx": round((x1 + x2) / 2 / w, 5), "cy": round((y1 + y2) / 2 / h, 5),
                "w": round((x2 - x1) / w, 5), "h": round((y2 - y1) / h, 5),
            })
    dets.sort(key=lambda d: -d["conf"])
    return dets, w, h


def predict(model, paths, args):
    return model.predict(paths, imgsz=args.imgsz, conf=args.conf, device=args.device,
                         verbose=False)


def predict_chunk(model, chunk, args):
    """Predict a batch; if that fails, retry one by one so one bad file can't stop the run."""
    try:
        return predict(model, [it["path"] for it in chunk], args)
    except Exception:
        results = []
        for it in chunk:
            try:
                results.append(predict(model, [it["path"]], args)[0])
            except Exception as e:
                print(f"\n[!] Failed on {it['path']}: {type(e).__name__}: {e}")
                results.append(None)
        return results


# ---------------- Main ----------------
def main():
    default_base = os.environ.get("FLUX_BASE_DIR", os.path.expanduser("[YOUR_PATH]"))
    ap = argparse.ArgumentParser(description="Run YOLO on generated and original images.")
    ap.add_argument("--base", default=default_base, help=f"Dataset folder (default {default_base})")
    ap.add_argument("--out", default="", help="Results folder (default <base>/yolo_results)")
    ap.add_argument("--weights", default="yolo11x.pt",
                    help="YOLO weights; downloaded automatically the first time (default yolo11x.pt)")
    ap.add_argument("--conf", type=float, default=0.25, help="Minimum confidence to keep (default 0.25)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size (default 640)")
    ap.add_argument("--device", default="0", help="GPU number, or 'cpu' (default 0)")
    ap.add_argument("--batch", type=int, default=8, help="Images per batch (default 8)")
    ap.add_argument("--no-originals", action="store_true", help="Skip the original photos")
    ap.add_argument("--dry-run", action="store_true", help="Only list the images found")
    args = ap.parse_args()

    base = os.path.abspath(os.path.expanduser(args.base))
    out = os.path.abspath(os.path.expanduser(args.out)) if args.out else os.path.join(base, "yolo_results")

    items = find_images(base, include_originals=not args.no_originals)
    print_inventory(items)
    if not items:
        return 1
    if args.dry_run:
        print(f"\nDry run only. Results would go to: {out}")
        return 0

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    print(f"\nLoading {args.weights} (ultralytics {ultralytics.__version__}, "
          f"CUDA available: {torch.cuda.is_available()})...")
    model = YOLO(args.weights)
    names = model.names

    os.makedirs(out, exist_ok=True)
    image_rows, det_rows, failed = [], [], []
    t0 = time.time()

    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        for item, result in zip(chunk, predict_chunk(model, chunk, args)):
            if result is None:
                failed.append(item["path"])
                continue

            dets, w, h = detections_from(result, names, item)
            folder = os.path.join(out, item["scene"], item["group"], item["res_folder"], item["figure"])
            os.makedirs(folder, exist_ok=True)
            txt_path = os.path.join(folder, f"{item['figure']}.txt")
            ann_path = os.path.join(folder, f"{item['figure']}_annotated.jpg")

            write_txt(txt_path, item["path"], dets, args.conf)
            cv2.imwrite(ann_path, result.plot(), [cv2.IMWRITE_JPEG_QUALITY, 95])

            det_rows += dets
            image_rows.append({
                "scene": item["scene"], "source": item["source"], "resolution": item["resolution"],
                "res_folder": item["res_folder"], "figure": item["figure"], "image_path": item["path"],
                "img_w": w, "img_h": h, "n_detections": len(dets),
                "txt_path": txt_path, "annotated_path": ann_path,
            })

        done = min(start + args.batch, len(items))
        print(f"\r  {done}/{len(items)} images, {time.time() - t0:.0f}s", end="", flush=True)

    write_csv(os.path.join(out, "images.csv"), IMAGE_FIELDS, image_rows)
    write_csv(os.path.join(out, "detections.csv"), DET_FIELDS, det_rows)
    with open(os.path.join(out, "run_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                f"Weights: {args.weights}\nConfidence threshold: {args.conf}\n"
                f"Image size: {args.imgsz}\nDevice: {args.device}\n"
                f"ultralytics: {ultralytics.__version__}\ntorch: {torch.__version__}\n"
                f"Images processed: {len(image_rows)}\nDetections: {len(det_rows)}\n"
                f"Failed: {len(failed)}\n")

    print(f"\n\nDone: {len(image_rows)} images, {len(det_rows)} detections, "
          f"{len(failed)} failed, in {time.time() - t0:.0f}s.")
    print(f"Results: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
