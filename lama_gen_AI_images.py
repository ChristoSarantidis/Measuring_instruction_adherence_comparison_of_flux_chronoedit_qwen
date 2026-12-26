import os
import re
import time
from datetime import datetime

import torch
from PIL import Image, ImageOps
from diffusers import FluxKontextPipeline

# ---------------- Settings ----------------
BASE_DIR = r"PATH"
PROMPTS_FILE = os.path.join(BASE_DIR, "prompts_all_objects.txt")
LOG_FILE = os.path.join(BASE_DIR, "generation_log.txt")

OUTPUT_SUFFIX = "_LAMA"          # 720p -> 720p_LAMA, 4K -> 4K_LAMA, etc.
MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"

STEPS = 28                       # more steps = better quality, slower
GUIDANCE = 2.5                   # how strongly the model follows the prompt
BASE_SEED = 1234                 # same seed for all 4 resolutions of a figure
SKIP_EXISTING = True             # lets you stop and resume without redoing work

# GPU memory mode:
#   "none"       -> fastest, needs a GPU with ~24 GB VRAM or more
#   "model"      -> moves parts to RAM when unused, a bit slower
#   "sequential" -> runs on much smaller GPUs, but very slow
OFFLOAD = "model"


# ---------------- Prompt file parser ----------------
def parse_prompts(path):
    """Read prompts_all_objects.txt into a list of
    {name, scene, images: [paths], prompt}."""
    entries, current, section = [], None, None

    with open(path, encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()

            header = re.match(r"^==== (.+) ====$", s)
            if header:
                if current:
                    entries.append(current)
                current = {"name": header.group(1), "scene": "", "images": [], "prompt_lines": []}
                section = None
                continue

            if current is None:
                continue

            if s.startswith("Scene:"):
                current["scene"] = s.split(":", 1)[1].strip()
                section = None
            elif s.startswith("Classes:"):
                section = None
            elif s == "Images:":
                section = "images"
            elif s == "Prompt:":
                section = "prompt"
            elif s == "" or s.startswith("#"):
                section = None
            elif section == "images":
                current["images"].append(s)
            elif section == "prompt":
                current["prompt_lines"].append(s)

    if current:
        entries.append(current)

    for e in entries:
        e["prompt"] = "\n".join(e.pop("prompt_lines"))
    return entries


def output_path_for(img_path):
    """...\\indoor\\720p\\INDOOR_FIG_1.jpg -> ...\\indoor\\720p_LAMA\\INDOOR_FIG_1.jpg"""
    res_dir = os.path.dirname(img_path)
    out_dir = os.path.join(os.path.dirname(res_dir), os.path.basename(res_dir) + OUTPUT_SUFFIX)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, os.path.basename(img_path))


def save_image(img, path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        img.convert("RGB").save(path, quality=95)
    else:
        img.save(path)


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------- Model ----------------
def load_pipeline():
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Install the CUDA build of PyTorch and check your NVIDIA driver.")

    log(f"Loading {MODEL_ID} (first run downloads the model)...")
    pipe = FluxKontextPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)

    if OFFLOAD == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif OFFLOAD == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


def edit_image(pipe, src_path, prompt, seed):
    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        original_size = im.size

        generator = torch.Generator("cpu").manual_seed(seed)
        result = pipe(
            image=im,
            prompt=prompt,
            guidance_scale=GUIDANCE,
            num_inference_steps=STEPS,
            generator=generator,
        ).images[0]

    # The model works at about 1 megapixel, so bring the result
    # back to the exact size of this resolution's original image
    if result.size != original_size:
        result = result.resize(original_size, Image.LANCZOS)
    return result


# ---------------- Main ----------------
def main():
    entries = parse_prompts(PROMPTS_FILE)
    total_images = sum(len(e["images"]) for e in entries)
    log(f"=== Run started: {len(entries)} figures, {total_images} images ===")

    pipe = load_pipeline()
    done = failed = skipped = 0

    for idx, entry in enumerate(entries):
        seed = BASE_SEED + idx
        log(f"--- {entry['name']} ({entry['scene']}), seed {seed} ---")

        for src in entry["images"]:
            dst = output_path_for(src)

            if not os.path.isfile(src):
                log(f"  [!] Missing source: {src}")
                failed += 1
                continue
            if SKIP_EXISTING and os.path.isfile(dst):
                log(f"  [=] Exists, skipped: {dst}")
                skipped += 1
                continue

            try:
                t0 = time.time()
                result = edit_image(pipe, src, entry["prompt"], seed)
                save_image(result, dst)
                done += 1
                log(f"  [OK] {dst}  ({time.time() - t0:.0f}s)")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                failed += 1
                log(f"  [!] Out of GPU memory on {src}. Try OFFLOAD = 'sequential'.")
            except Exception as e:
                failed += 1
                log(f"  [!] Failed on {src}: {e}")

    log(f"=== Finished: {done} generated, {skipped} skipped, {failed} failed ===")


if __name__ == "__main__":
    main()