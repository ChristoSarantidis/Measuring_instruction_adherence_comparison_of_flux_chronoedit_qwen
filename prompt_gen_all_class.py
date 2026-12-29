import os
import re
import random
from datetime import datetime

# ---------------- Settings ----------------
BASE_DIR = r"PATH"
SCENES = ["indoor", "outdoor"]
RESOLUTIONS = ["720p", "1080p", "2K", "4K"]
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}
OUTPUT_FILE = os.path.join(BASE_DIR, "prompts_all_objects.txt")
SEED = 42  # same seed = same layouts every run

# ---------------- Class groups ----------------
CLASS_GROUPS = {
    "indoor": {
        57: "couch", 59: "bed", 61: "toilet", 62: "tv", 68: "microwave",
        69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 78: "hair drier",
    },
    "outdoor": {
        2: "car", 4: "airplane", 5: "bus", 6: "train", 7: "truck",
        8: "boat", 9: "traffic light", 10: "fire hydrant", 11: "stop sign", 12: "parking meter",
    },
}

# ---------------- Sizes (smaller than before, since 10 objects share the image) ----------------
LARGE = {57, 59, 61, 72, 2, 4, 5, 6, 7, 8}
SMALL = {68, 70, 78, 10, 12}

SIZE_TEXT = {
    "small": "small, roughly 4-7% of the image width",
    "medium": "medium-sized, roughly 7-12% of the image width",
    "large": "large, roughly 12-20% of the image width",
}

# ---------------- Position grid: 5 columns x 2 rows ----------------
COLUMNS = [("far left", 10), ("left", 30), ("center", 50), ("right", 70), ("far right", 90)]
ROWS = [("background", 55), ("foreground", 80)]
GRID = [(f"{r}, {c}", x, y) for r, y in ROWS for c, x in COLUMNS]

# Objects that must go in the sky instead of on the grid
SKY_CLASSES = {4}  # airplane
SKY_POSITION = ("in the sky near the top of the image", 50, 15)


def size_of(class_id):
    if class_id in LARGE:
        return "large"
    if class_id in SMALL:
        return "small"
    return "medium"


def article(word):
    return "An" if word[0].lower() in "aeiou" else "A"


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def assign_positions(objects, rng):
    """Give each object a unique position from the shuffled grid."""
    grid = GRID[:]
    rng.shuffle(grid)
    placed = []
    for class_id, class_name in objects:
        if class_id in SKY_CLASSES:
            pos = SKY_POSITION
        else:
            pos = grid.pop()
        placed.append((class_id, class_name, pos))
    return placed


def build_prompt(scene, placed):
    lines = [
        f"Add the following {len(placed)} objects to this {scene} photo. "
        f"Each object must appear exactly once, at its own position, without overlapping the others:"
    ]
    for i, (class_id, class_name, (pos_name, x, y)) in enumerate(placed, start=1):
        lines.append(
            f"{i}. {article(class_name)} {class_name} - {pos_name} "
            f"(centered around x={x}%, y={y}% of the image) - {SIZE_TEXT[size_of(class_id)]}."
        )
    lines.append(
        "Match the scene's lighting, shadows, perspective, color tones and image quality "
        "so every object looks like a natural part of the original photo. "
        "Objects in the background should look slightly smaller than those in the foreground. "
        "Every object must be fully visible, clearly recognizable and not cut off by the image borders. "
        "Do not change, remove or move anything else in the image, "
        "and keep the original resolution and aspect ratio."
    )
    return lines


def collect_images(scene_dir):
    """Return {image_name: [paths in each resolution folder]}."""
    groups = {}
    for res in RESOLUTIONS:
        res_dir = os.path.join(scene_dir, res)
        if not os.path.isdir(res_dir):
            print(f"[!] Missing folder: {res_dir}")
            continue
        for f in os.listdir(res_dir):
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS:
                groups.setdefault(f, []).append(os.path.join(res_dir, f))
    return dict(sorted(groups.items(), key=lambda kv: natural_key(kv[0])))


def main():
    rng = random.Random(SEED)
    out = [
        "AI MULTI-OBJECT INSERTION PROMPTS",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Base folder: {BASE_DIR}",
        "Each prompt applies to all resolution versions listed under it.",
        "",
    ]
    total = 0

    for scene in SCENES:
        scene_dir = os.path.join(BASE_DIR, scene)
        if not os.path.isdir(scene_dir):
            print(f"[!] Folder not found: {scene_dir}")
            continue

        images = collect_images(scene_dir)
        objects = list(CLASS_GROUPS[scene].items())

        out += ["#" * 70, f"# {scene.upper()}  ({len(images)} images)", "#" * 70, ""]

        for name, paths in images.items():
            placed = assign_positions(objects, rng)
            prompt_lines = build_prompt(scene, placed)

            out.append(f"==== {os.path.splitext(name)[0]} ====")
            out.append(f"Scene: {scene}")
            out.append("Classes: " + ", ".join(f"{cid} ({cname})" for cid, cname, _ in placed))
            out.append("Images:")
            out += [f"  {p}" for p in paths]
            out.append("Prompt:")
            out += [f"  {line}" for line in prompt_lines]
            out.append("")
            total += 1

            print(f"{name:25s} -> {len(placed)} objects")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(out))

    print(f"\n{total} prompts written to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()