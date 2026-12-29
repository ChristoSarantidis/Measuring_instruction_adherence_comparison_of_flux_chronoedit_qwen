import os
import re
import random
from datetime import datetime

# ---------------- Settings ----------------
BASE_DIR = r"PATH"
SCENES = ["indoor", "outdoor"]
RESOLUTIONS = ["720p", "1080p", "2K", "4K"]
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}
OUTPUT_FILE = os.path.join(BASE_DIR, "prompts.txt")
SEED = 42  # same seed = same prompts every run; change it for a new set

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
    "both": {
        0: "person", 15: "cat", 16: "dog", 24: "backpack", 26: "handbag",
        39: "bottle", 41: "cup", 56: "chair", 58: "potted plant", 67: "cell phone",
    },
}

ALLOWED = {
    "indoor": {**CLASS_GROUPS["indoor"], **CLASS_GROUPS["both"]},
    "outdoor": {**CLASS_GROUPS["outdoor"], **CLASS_GROUPS["both"]},
}

# ---------------- Size and placement ----------------
LARGE = {57, 59, 61, 72, 2, 4, 5, 6, 7, 8}
SMALL = {24, 26, 39, 41, 67, 70, 78, 12, 10}

SIZE_TEXT = {
    "small": "small, roughly 5-10% of the image width",
    "medium": "medium-sized, roughly 10-25% of the image width",
    "large": "large, roughly 25-45% of the image width",
}

POSITIONS = [
    "left side", "right side", "center",
    "lower-left area", "lower-right area", "foreground",
]

# Classes that only make sense in a specific spot
FIXED_POSITIONS = {
    4: "upper part of the image, flying in the sky",
}


def size_of(class_id):
    if class_id in LARGE:
        return "large"
    if class_id in SMALL:
        return "small"
    return "medium"


def article(word):
    return "an" if word[0].lower() in "aeiou" else "a"


def natural_key(name):
    """Sort FIG_2 before FIG_10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def build_prompt(class_name, class_id, scene, position):
    size = SIZE_TEXT[size_of(class_id)]
    return (
        f"Add {article(class_name)} {class_name} to this {scene} photo. "
        f"Place it in the {position} of the image. "
        f"The {class_name} should be {size}, with a realistic scale relative to the surroundings. "
        f"Match the scene's lighting, shadows, perspective, color tones and image quality "
        f"so it looks like a natural part of the original photo. "
        f"The {class_name} must be fully visible, clearly recognizable and not cut off by the image borders. "
        f"Do not change, remove or move anything else in the image, "
        f"and keep the original resolution and aspect ratio."
    )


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
    lines = [
        "AI OBJECT INSERTION PROMPTS",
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

        # Shuffle the allowed classes and cycle through them,
        # so classes are spread evenly instead of repeating randomly
        class_pool = list(ALLOWED[scene].items())
        rng.shuffle(class_pool)

        lines.append("#" * 70)
        lines.append(f"# {scene.upper()}  ({len(images)} images)")
        lines.append("#" * 70)
        lines.append("")

        for i, (name, paths) in enumerate(images.items()):
            class_id, class_name = class_pool[i % len(class_pool)]
            position = FIXED_POSITIONS.get(class_id, rng.choice(POSITIONS))
            prompt = build_prompt(class_name, class_id, scene, position)

            lines.append(f"==== {os.path.splitext(name)[0]} ====")
            lines.append(f"Scene: {scene}")
            lines.append(f"Class: {class_id} ({class_name})")
            lines.append("Images:")
            for p in paths:
                lines.append(f"  {p}")
            lines.append("Prompt:")
            lines.append(f"  {prompt}")
            lines.append("")
            total += 1

            print(f"{name:25s} -> {class_id:2d} {class_name}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n{total} prompts written to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()