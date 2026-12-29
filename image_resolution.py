import os
from PIL import Image, ImageOps

# Source folders
SOURCE_DIRS = [
    r"[YOUR_PATH]",
    r"[YOUR_PATH]",
]

# Target resolutions (width, height) for landscape images
RESOLUTIONS = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "2K": (2560, 1440),
    "4K": (3840, 2160),
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".tif", ".webp"}


def fit_size(img_w, img_h, box_w, box_h):
    """Return a new size that fits inside the box while keeping the aspect ratio.
    Portrait images use a rotated box (e.g. 720x1280 instead of 1280x720)."""
    if img_h > img_w:
        box_w, box_h = box_h, box_w
    scale = min(box_w / img_w, box_h / img_h)
    return max(1, round(img_w * scale)), max(1, round(img_h * scale))


def save_image(img, path, ext):
    """Save the image in its original format, handling format quirks."""
    ext = ext.lower()
    if ext in (".jpg", ".jpeg"):
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")  # JPEG has no transparency
        img.save(path, quality=95, optimize=True)
    elif ext == ".webp":
        img.save(path, quality=95)
    else:
        img.save(path)


def process_folder(source_dir):
    if not os.path.isdir(source_dir):
        print(f"[!] Folder not found: {source_dir}")
        return

    # Create the four output subfolders
    for name in RESOLUTIONS:
        os.makedirs(os.path.join(source_dir, name), exist_ok=True)

    # Only take files directly in the folder (ignores the output subfolders)
    files = [
        f for f in os.listdir(source_dir)
        if os.path.isfile(os.path.join(source_dir, f))
        and os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    ]

    print(f"\n{source_dir}: found {len(files)} image(s)")

    for filename in files:
        src_path = os.path.join(source_dir, filename)
        ext = os.path.splitext(filename)[1]
        try:
            with Image.open(src_path) as img:
                img = ImageOps.exif_transpose(img)  # fix phone-photo rotation
                for res_name, (box_w, box_h) in RESOLUTIONS.items():
                    new_size = fit_size(img.width, img.height, box_w, box_h)
                    resized = img.resize(new_size, Image.LANCZOS)
                    out_path = os.path.join(source_dir, res_name, filename)
                    save_image(resized, out_path, ext)
                    print(f"  {filename} -> {res_name} {new_size[0]}x{new_size[1]}")
        except Exception as e:
            print(f"  [!] Failed on {filename}: {e}")


if __name__ == "__main__":
    for folder in SOURCE_DIRS:
        process_folder(folder)
    print("\nDone.")
