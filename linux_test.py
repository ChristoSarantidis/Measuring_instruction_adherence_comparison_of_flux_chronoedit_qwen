#!/usr/bin/env python3
"""
FLUX.1-Kontext batch image editing - Linux / multi-GPU version.

Usage (single GPU):
    python flux_gen_linux.py

Usage (all 4 GPUs in parallel, one process each):
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python flux_gen_linux.py \
            --shard $i --num-shards 4 > ~/flux_gpu$i.log 2>&1 &
    done
    wait
"""

import argparse
import os
import re
import time
from datetime import datetime

import torch
from PIL import Image, ImageOps
from diffusers import FluxKontextPipeline

# ---------------- Settings ----------------
# Override with:  export FLUX_BASE_DIR=/path/to/dataset
BASE_DIR = os.environ.get("FLUX_BASE_DIR", os.path.expanduser("PATH"))
PROMPTS_FILE = os.path.join(BASE_DIR, "prompts_all_objects.txt")

OUTPUT_SUFFIX = "_LAMA"
MODEL_ID = "black-forest-labs/FLUX.1-Kontext-dev"

STEPS = 28
GUIDANCE = 2.5
BASE_SEED = 1234
SKIP_EXISTING = True

# "none"       -> whole pipeline on GPU. Needs ~32 GB. Too big for one A5000.
# "model"      -> one component on GPU at a time. Peak ~24 GB. Tight but usually OK.
# "sequential" -> layer by layer. Fits anywhere, several times slower.
OFFLOAD = os.environ.get("FLUX_OFFLOAD", "model")

# Prefix seen in prompts_all_objects.txt that should be rewritten to BASE_DIR.
# Matches both C:/... and C:\... forms.
WINDOWS_PREFIX = r"PATHt"


# ---------------- Path handling ----------------
def to_local(path):
    """Rewrite a Windows path from the prompts file into a Linux path under BASE_DIR."""
    p = path.strip().replace("\\", "/")
    prefix = WINDOWS_PREFIX.replace("\\", "/").rstrip("/")
    if p.lower().startswith(prefix.lower()):
        p = p[len(prefix):].lstrip("/")
        return os.path.join(BASE_DIR, p)
    if os.path.isabs(p):
        return p
    return os.path.join(BASE_DIR, p)


def output_path_for(img_path):
    """.../indoor/720p/FIG_1.jpg -> .../indoor/720p_LAMA/FIG_1.jpg"""
    res_dir = os.path.dirname(img_path)
    out_dir = os.path.join(os.path.dirname(res_dir), os.path.basename(res_dir) + OUTPUT_SUFFIX)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, os.path.basename(img_path))


# ---------------- Prompt file parser ----------------
def parse_prompts(path):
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
                current["images"].append(to_local(s))
            elif section == "prompt":
                current["prompt_lines"].append(s)

    if current:
        entries.append(current)

    for e in entries:
        e["prompt"] = "\n".join(e.pop("prompt_lines"))
    return entries


# ---------------- Utilities ----------------
def save_image(img, path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        img.convert("RGB").save(path, quality=95)
    else:
        img.save(path)


def make_logger(log_file):
    def log(msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


# ---------------- Model ----------------
def load_pipeline(log):
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")

    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f"GPU: {name} ({vram:.1f} GB), offload mode: {OFFLOAD}")
    log(f"Loading {MODEL_ID} (first run downloads ~32 GB)...")

    pipe = FluxKontextPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)

    if OFFLOAD == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif OFFLOAD == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    pipe.set_progress_bar_config(disable=True)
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

    if result.size != original_size:
        result = result.resize(original_size, Image.LANCZOS)
    return result


# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0,
                    help="Index of this worker (0-based).")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="Total number of parallel workers.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Check paths and exit without loading the model.")
    args = ap.parse_args()

    log_file = os.path.join(BASE_DIR, f"generation_log_shard{args.shard}.txt")
    log = make_logger(log_file)

    if not os.path.isfile(PROMPTS_FILE):
        raise SystemExit(f"Prompts file not found: {PROMPTS_FILE}\n"
                         f"Set FLUX_BASE_DIR to the directory containing it.")

    entries = parse_prompts(PROMPTS_FILE)

    # Flatten to a work list, then take every Nth item for this shard.
    jobs = []
    for idx, entry in enumerate(entries):
        for src in entry["images"]:
            jobs.append((src, entry["prompt"], BASE_SEED + idx, entry["name"]))
    mine = jobs[args.shard::args.num_shards]

    log(f"=== Shard {args.shard}/{args.num_shards}: {len(mine)} of {len(jobs)} images ===")

    if args.dry_run:
        missing = [j[0] for j in mine if not os.path.isfile(j[0])]
        log(f"Dry run: {len(mine) - len(missing)} found, {len(missing)} missing.")
        for m in missing[:10]:
            log(f"  missing: {m}")
        return

    pipe = load_pipeline(log)
    done = failed = skipped = 0

    for src, prompt, seed, name in mine:
        dst = output_path_for(src)

        if not os.path.isfile(src):
            log(f"  [!] Missing source: {src}")
            failed += 1
            continue
        if SKIP_EXISTING and os.path.isfile(dst):
            skipped += 1
            continue

        try:
            t0 = time.time()
            result = edit_image(pipe, src, prompt, seed)
            save_image(result, dst)
            done += 1
            log(f"  [OK] {name}: {os.path.basename(dst)} ({time.time() - t0:.0f}s)")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            failed += 1
            log(f"  [!] OOM on {src}. Try FLUX_OFFLOAD=sequential.")
        except Exception as e:
            failed += 1
            log(f"  [!] Failed on {src}: {e}")

    log(f"=== Shard {args.shard} finished: {done} generated, {skipped} skipped, {failed} failed ===")


if __name__ == "__main__":
    main()