#!/usr/bin/env python3
"""
Exclude original photos that already contain an object class we are about to add.

YOLO checks every version of each figure: the full-size original directly in
indoor/ or outdoor/ (if there is one), and its 720p, 1080p, 2K and 4K copies.

Only the classes the prompt file will ADD to that figure are checked. With
prompts_all_objects.txt that is the scene's 10 classes (indoor: couch, bed, toilet,
tv, microwave, oven, toaster, sink, refrigerator, hair drier; outdoor: car,
airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking
meter). Anything else YOLO sees (a bird, a person, a chair...) is ignored. Images
that are not in the prompt file get nothing added, so they are not checked or moved.

If any version shows one of the figure's classes, the figure is excluded, and every
version is MOVED (cut, not copied) into an "excluded" subfolder of its own folder:

    indoor/INDOOR_FIG_3.jpg         ->  indoor/excluded/INDOOR_FIG_3.jpg
    indoor/720p/INDOOR_FIG_3.jpg    ->  indoor/720p/excluded/INDOOR_FIG_3.jpg
    indoor/4K/INDOOR_FIG_3.jpg      ->  indoor/4K/excluded/INDOOR_FIG_3.jpg

Excluding whole figures keeps the four resolutions comparable: every resolution
has the same set of photos. Use --per-image to move only the versions where a
class was actually found.

With --also-generated, images already generated from an excluded figure (in any
Generated_from_* folder) are moved too, to indoor/excluded/Generated_from_*/...,
so the YOLO scripts no longer evaluate them. They can't go into an "excluded"
folder inside Generated_from_*, because yolo_detect.py reads every folder in there.

Everything is reversible:  python exclude_originals.py --restore

Usage:
    python exclude_originals.py --dry-run          # preview only: shows what would be excluded, moves nothing
    python exclude_originals.py --weights /path/to/yolov26n.pt
    python exclude_originals.py --conf 0.25 --per-image --also-generated
    python exclude_originals.py --restore          # move everything back

Outputs (in <base>/exclusion_results/):
    exclusion_report.csv   every requested-class detection in an original, with confidence
    figures.csv            one row per figure: kept or excluded, the classes checked, and why
    review/                marked-up COPIES for checking YOLO's decisions: each shows only the
                           boxes that caused an exclusion (the photos themselves are moved)
and <base>/excluded_images.txt, the original images that are currently excluded
(run_all_experiments.sh uses it to tell excluded images apart from missing ones).
"""

import argparse
import csv
import os
import re
import shutil
import sys
import time
from collections import defaultdict

SCENES = ["indoor", "outdoor"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
EXCLUDED = "excluded"
GENERATED_PREFIX = "Generated_from_"
FULL_SIZE = "original"                      # label for the image directly in indoor/ or outdoor/
RES_NAMES = {"720p": "720p", "1080p": "1080p", "2k": "2K", "4k": "4K"}
RES_PREFIX = re.compile(r"(?i)^(720p|1080p|2k|4k)")
VERSION_ORDER = [FULL_SIZE, "4K", "2K", "1080p", "720p"]

# ---------------- Helpers ----------------
def natural_key(text):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def is_image(name):
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def norm_name(name):
    return name.lower().replace("_", " ").strip()


def move(src, dst, log):
    """Move a file, creating the destination folder. Returns True on success."""
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            os.remove(dst)              # an older copy of the same file
        shutil.move(src, dst)
        return True
    except OSError as e:
        log(f"[!] Could not move {src} -> {dst}: {e}")
        return False


def save_review(cv2, path, causes, out_path):
    """A marked-up copy showing only the boxes that caused the exclusion."""
    img = cv2.imread(path)
    if img is None:
        return
    h, w = img.shape[:2]
    thick = max(2, round(min(h, w) / 250))
    scale = max(0.6, min(h, w) / 900)
    for name, conf, (x1, y1, x2, y2) in causes:
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), thick)
        label = f"{name} {conf:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = max(th + base + 2, y1)
        cv2.rectangle(img, (x1, ty - th - base - 2), (x1 + tw + 4, ty), (0, 0, 255), -1)
        cv2.putText(img, label, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, thick // 2), cv2.LINE_AA)
    cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])


# ---------------- Prompt file ----------------
def prompt_classes(path):
    """{figure: {class_id: class_name}} from the "Classes:" / "Class:" lines."""
    figures, current = {}, None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            m = re.match(r"^==== (.+) ====$", s)
            if m:
                current = figures.setdefault(m.group(1), {})
            elif current is not None and (s.startswith("Classes:") or s.startswith("Class:")):
                for cid, cname in re.findall(r"(\d+) \(([^)]+)\)", s):
                    current[int(cid)] = cname
    return {k: v for k, v in figures.items() if v}


# ---------------- Finding the originals ----------------
def find_originals(base):
    """{(scene, figure): [(version, path), ...]} for the full-size and resized originals."""
    figures = defaultdict(list)
    for scene in SCENES:
        scene_dir = os.path.join(base, scene)
        if not os.path.isdir(scene_dir):
            print(f"[!] Scene folder not found: {scene_dir}")
            continue
        for entry in sorted(os.listdir(scene_dir), key=natural_key):
            path = os.path.join(scene_dir, entry)
            if os.path.isfile(path) and is_image(entry):
                figures[(scene, os.path.splitext(entry)[0])].append((FULL_SIZE, path))
            elif os.path.isdir(path) and entry.lower() in RES_NAMES:
                for f in sorted(os.listdir(path), key=natural_key):
                    p = os.path.join(path, f)
                    if os.path.isfile(p) and is_image(f):
                        figures[(scene, os.path.splitext(f)[0])].append((RES_NAMES[entry.lower()], p))
    for versions in figures.values():
        versions.sort(key=lambda v: VERSION_ORDER.index(v[0]) if v[0] in VERSION_ORDER else 99)
    return dict(sorted(figures.items(), key=lambda kv: (kv[0][0], natural_key(kv[0][1]))))


def generated_images(base, scene, figure, resolutions=None):
    """Generated images of one figure, optionally only for some resolutions."""
    found = []
    scene_dir = os.path.join(base, scene)
    if not os.path.isdir(scene_dir):
        return found
    for entry in sorted(os.listdir(scene_dir)):
        top = os.path.join(scene_dir, entry)
        if not (entry.startswith(GENERATED_PREFIX) and os.path.isdir(top)):
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            rel = os.path.relpath(dirpath, top)
            if rel == ".":
                continue
            m = RES_PREFIX.match(rel.split(os.sep)[0])
            res = RES_NAMES[m.group(1).lower()] if m else None
            if resolutions is not None and res not in resolutions:
                continue
            for f in filenames:
                if is_image(f) and os.path.splitext(f)[0] == figure:
                    found.append((entry, rel, os.path.join(dirpath, f)))
    return found


# ---------------- Excluded list (state on disk) ----------------
def write_excluded_list(base):
    """List the originals currently in excluded/ folders, as their usual paths."""
    paths = []
    for scene in SCENES:
        scene_dir = os.path.join(base, scene)
        if not os.path.isdir(scene_dir):
            continue
        top_ex = os.path.join(scene_dir, EXCLUDED)
        if os.path.isdir(top_ex):
            paths += [os.path.join(scene_dir, f) for f in sorted(os.listdir(top_ex), key=natural_key)
                      if os.path.isfile(os.path.join(top_ex, f)) and is_image(f)]
        for entry in sorted(os.listdir(scene_dir), key=natural_key):
            ex = os.path.join(scene_dir, entry, EXCLUDED)
            if entry.lower() in RES_NAMES and os.path.isdir(ex):
                paths += [os.path.join(scene_dir, entry, f) for f in sorted(os.listdir(ex), key=natural_key)
                          if os.path.isfile(os.path.join(ex, f)) and is_image(f)]
    with open(os.path.join(base, "excluded_images.txt"), "w", encoding="utf-8") as f:
        f.write("".join(p + "\n" for p in paths))
    return paths


# ---------------- Restore ----------------
def restore(base):
    moved = skipped = 0
    for scene in SCENES:
        scene_dir = os.path.join(base, scene)
        if not os.path.isdir(scene_dir):
            continue
        folders = [os.path.join(scene_dir, e, EXCLUDED) for e in os.listdir(scene_dir)
                   if e.lower() in RES_NAMES]
        folders.append(os.path.join(scene_dir, EXCLUDED))
        for ex in folders:
            if not os.path.isdir(ex):
                continue
            parent = os.path.dirname(ex)
            for dirpath, dirnames, filenames in os.walk(ex):
                for f in filenames:
                    src = os.path.join(dirpath, f)
                    dst = os.path.join(parent, os.path.relpath(src, ex))
                    if os.path.exists(dst):
                        print(f"[!] Not restored, a file is already there: {dst}")
                        skipped += 1
                        continue
                    if move(src, dst, print):
                        moved += 1
            for dirpath, dirnames, filenames in os.walk(ex, topdown=False):   # deepest first
                try:
                    if not os.listdir(dirpath):
                        os.rmdir(dirpath)
                except OSError:
                    pass
    write_excluded_list(base)
    print(f"Restored {moved} image(s){f', {skipped} skipped' if skipped else ''}.")
    return 1 if skipped else 0


# ---------------- Main ----------------
def main():
    default_base = os.environ.get("FLUX_BASE_DIR", os.path.expanduser("[YOUR_PATH]"))
    ap = argparse.ArgumentParser(description="Exclude originals that already contain a requested class.")
    ap.add_argument("--base", default=default_base, help=f"Dataset folder (default {default_base})")
    ap.add_argument("--prompts", default="", help="Prompt file (default <base>/prompts_all_objects.txt)")
    ap.add_argument("--weights", default="yolo11x.pt", help="YOLO weights (default yolo11x.pt)")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="Minimum confidence for an object to count as present (default 0.25)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size (default 640)")
    ap.add_argument("--device", default="0", help="GPU number, or 'cpu' (default 0)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--per-image", action="store_true",
                    help="Move only the versions where a class was found, not the whole figure")
    ap.add_argument("--also-generated", action="store_true",
                    help="Also move images already generated from excluded figures")
    ap.add_argument("--dry-run", action="store_true", help="Report only; move nothing")
    ap.add_argument("--restore", action="store_true", help="Move all excluded images back")
    args = ap.parse_args()

    base = os.path.abspath(os.path.expanduser(args.base))
    if args.restore:
        return restore(base)

    prompts_path = os.path.expanduser(args.prompts) if args.prompts else os.path.join(base, "prompts_all_objects.txt")
    if not os.path.isabs(prompts_path) and not os.path.isfile(prompts_path):
        prompts_path = os.path.join(base, prompts_path)
    if not os.path.isfile(prompts_path):
        raise SystemExit(f"Prompt file not found: {prompts_path}")

    classes_by_figure = prompt_classes(prompts_path)
    figures = find_originals(base)
    n_images = sum(len(v) for v in figures.values())
    print(f"Prompt file: {prompts_path} ({len(classes_by_figure)} figures)")
    print(f"Originals:   {len(figures)} figures, {n_images} images (full-size + resized versions)")
    if not figures:
        raise SystemExit("No original images found.")

    no_prompt = sorted(f for (_, f) in figures if f not in classes_by_figure)
    if no_prompt:
        print(f"[note] {len(no_prompt)} image name(s) are not in the prompt file, so nothing will be "
              f"added to them; they are not checked or moved: {no_prompt[:5]}")
        figures = {k: v for k, v in figures.items() if k[1] in classes_by_figure}
    if not figures:
        raise SystemExit("None of the original images is in the prompt file.")

    import cv2
    import ultralytics
    from ultralytics import YOLO

    print(f"Loading {args.weights} (ultralytics {ultralytics.__version__})...")
    model = YOLO(args.weights)
    names = model.names

    # Safety: the class numbers must mean the same thing in this model as in the prompts.
    for (scene, figure) in figures:
        wanted = classes_by_figure[figure]
        for cid, cname in wanted.items():
            if cid not in names or norm_name(names[cid]) != norm_name(cname):
                raise SystemExit(f"The YOLO model's class {cid} is '{names.get(cid)}', but the prompt file "
                                 f"says '{cname}'. This model doesn't use the COCO classes, so nothing was moved.")

    out_dir = os.path.join(base, "exclusion_results")
    review_dir = os.path.join(out_dir, "review")
    shutil.rmtree(review_dir, ignore_errors=True)                          # pictures from an earlier run
    shutil.rmtree(os.path.join(out_dir, "annotated"), ignore_errors=True)  # older name of this folder
    os.makedirs(review_dir, exist_ok=True)

    jobs = [(scene, figure, version, path)
            for (scene, figure), versions in figures.items() for version, path in versions]
    hits = defaultdict(list)            # (scene, figure) -> [(version, path, cid, cname, conf)]
    failed = []
    t0 = time.time()

    for start in range(0, len(jobs), args.batch):
        chunk = jobs[start:start + args.batch]
        try:
            results = model.predict([j[3] for j in chunk], imgsz=args.imgsz, conf=args.conf,
                                    device=args.device, verbose=False)
        except Exception:
            results = []
            for j in chunk:
                try:
                    results.append(model.predict([j[3]], imgsz=args.imgsz, conf=args.conf,
                                                 device=args.device, verbose=False)[0])
                except Exception as e:
                    print(f"\n[!] Could not check {j[3]}: {type(e).__name__}: {e}")
                    results.append(None)

        for (scene, figure, version, path), r in zip(chunk, results):
            if r is None:
                failed.append((scene, figure))
                continue
            wanted = classes_by_figure[figure]
            causes = []                 # only requested classes; everything else YOLO saw is ignored
            if r.boxes is not None and len(r.boxes):
                for c, p, box in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(),
                                     r.boxes.xyxy.tolist()):
                    if int(c) in wanted and float(p) >= args.conf:
                        hits[(scene, figure)].append((version, path, int(c), names[int(c)], float(p)))
                        causes.append((names[int(c)], float(p), box))
            if causes:
                save_review(cv2, path, causes, os.path.join(review_dir, f"{scene}__{figure}__{version}.jpg"))
        print(f"\r  checked {min(start + args.batch, len(jobs))}/{len(jobs)} images, "
              f"{time.time() - t0:.0f}s", end="", flush=True)
    print()

    # ---- Decide and move ----
    failed_set = set(failed)
    moved_orig = moved_gen = 0
    rows, report = [], []
    excluded_by_scene = defaultdict(int)

    for (scene, figure), versions in figures.items():
        found = hits.get((scene, figure), [])
        for version, path, cid, cname, conf in found:
            report.append({"scene": scene, "figure": figure, "version": version, "image_path": path,
                           "class_id": cid, "class_name": cname, "conf": round(conf, 4)})

        if (scene, figure) in failed_set and not found:
            status, to_move = "not checked (read error) - kept", []
        elif not found:
            status, to_move = "kept", []
        elif args.per_image:
            hit_versions = {h[0] for h in found}
            status = "excluded (" + ", ".join(v for v, _ in versions if v in hit_versions) + ")"
            to_move = [(v, p) for v, p in versions if v in hit_versions]
        else:
            status, to_move = "excluded", list(versions)

        best = {}
        for version, path, cid, cname, conf in found:
            b = best.setdefault(cname, [0.0, []])
            b[0] = max(b[0], conf)
            b[1].append(version)
        reason = "; ".join(f"{c} {v[0]:.2f} ({', '.join(dict.fromkeys(v[1]))})"
                           for c, v in sorted(best.items(), key=lambda kv: -kv[1][0]))

        n_gen = 0
        if to_move:
            excluded_by_scene[scene] += 1
            if not args.dry_run:
                for version, path in to_move:
                    folder = os.path.dirname(path)
                    if move(path, os.path.join(folder, EXCLUDED, os.path.basename(path)), print):
                        moved_orig += 1
                if args.also_generated:
                    res_filter = None
                    if args.per_image:
                        res_filter = {v for v, _ in to_move if v != FULL_SIZE}
                    for group, rel, gpath in generated_images(base, scene, figure, res_filter):
                        dst = os.path.join(base, scene, EXCLUDED, group, rel, os.path.basename(gpath))
                        if move(gpath, dst, print):
                            n_gen += 1
                    moved_gen += n_gen

        rows.append({"scene": scene, "figure": figure, "status": status,
                     "classes_checked": ", ".join(classes_by_figure[figure].values()),
                     "versions_checked": ", ".join(v for v, _ in versions),
                     "found": reason, "moved_generated": n_gen})

    with open(os.path.join(out_dir, "exclusion_report.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "figure", "version", "image_path", "class_id",
                                          "class_name", "conf"])
        w.writeheader()
        w.writerows(report)
    with open(os.path.join(out_dir, "figures.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "figure", "status", "classes_checked",
                                          "versions_checked", "found", "moved_generated"])
        w.writeheader()
        w.writerows(rows)
    excluded_now = write_excluded_list(base)

    # ---- Summary ----
    print("\n=== Exclusion summary ===")
    if args.dry_run:
        print("DRY RUN (preview): nothing was moved. Run again without --dry-run to move these figures.")
    print(f"Confidence threshold: {args.conf}   Mode: {'per image' if args.per_image else 'whole figure'}")
    print("Classes checked (only the ones the prompt file adds; any other class is ignored):")
    for scene in SCENES:
        sets = {tuple(sorted(classes_by_figure[f].items())) for (s, f) in figures if s == scene}
        if len(sets) == 1:
            print(f"  {scene:8s} " + ", ".join(name for _, name in next(iter(sets))))
        elif sets:
            print(f"  {scene:8s} each figure's own requested classes (see figures.csv)")
    for scene in SCENES:
        total = sum(1 for (s, _) in figures if s == scene)
        if total:
            n_ex = excluded_by_scene[scene]
            print(f"{scene:8s} {total} figures checked, {n_ex} excluded, {total - n_ex} kept")
            if n_ex == total:
                print(f"[!] Every {scene} figure contains a requested class, so no {scene} figures are left.")
    ex_rows = [r for r in rows if r["status"].startswith("excluded")]
    if ex_rows:
        print("\nExcluded figures:")
        for r in ex_rows:
            print(f"  {r['scene']:8s} {r['figure']:16s} {r['found']}")
    for scene, figure in sorted(failed_set):
        print(f"[!] {scene} {figure}: at least one version could not be read, so it was not checked fully.")
    if not args.dry_run:
        print(f"\nMoved (cut, not copied): {moved_orig} original image(s)"
              + (f", {moved_gen} generated image(s)" if args.also_generated else ""))
    print(f"Excluded originals on disk now: {len(excluded_now)} (listed in excluded_images.txt)")
    print("=== End of summary ===")
    print(f"\nReports: {out_dir}")
    print(f"Review pictures (marked-up copies showing only the boxes that caused each exclusion): {review_dir}")
    print("To undo: python exclude_originals.py --restore")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
