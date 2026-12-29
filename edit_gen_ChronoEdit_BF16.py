#!/usr/bin/env python3
"""
ChronoEdit-14B in FULL PRECISION (bfloat16, the format the weights are published in):
no 4-bit or 8-bit compression anywhere. Same prompts file, images, seeds and
settings as your earlier runs; one worker per free GPU.

    python edit_gen_ChronoEdit_BF16.py --dry-run     # check paths and progress, load nothing
    python edit_gen_ChronoEdit_BF16.py --limit 1     # quick test, 1 image per GPU
    python edit_gen_ChronoEdit_BF16.py               # full run (resumes if stopped)

Outputs go straight into the layout yolo_detect.py reads, so nothing needs moving:
    indoor/720p/INDOOR_FIG_1.jpg  ->  indoor/Generated_from_CHRONO_BF16/720p/INDOOR_FIG_1.jpg

The full model does not fit on one 24 GB card, so it is streamed from RAM layer by
layer (sequential offload). This is slower than the compressed runs, but every
weight is used at full precision.

Options: --gpus 0,2 | --steps N | --guidance G | --limit N | --repo ID
Environment: FLUX_BASE_DIR (default [YOUR_PATH]).
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime

# ---------------- Settings ----------------
BASE_DIR = os.environ.get("FLUX_BASE_DIR", os.path.expanduser("[YOUR_PATH]"))
PROMPTS_FILE = os.path.join(BASE_DIR, "prompts_all_objects.txt")

BASE_SEED = 1234        # same seeds as your earlier runs
SKIP_EXISTING = True

MODEL = {
    "label": "ChronoEdit-14B",
    "short": "chronoedit",
    "repo": "nvidia/ChronoEdit-14B-Diffusers",
    "pipeline": "ChronoEditPipeline",
    "group": "Generated_from_CHRONO_BF16",
    "steps": 50,                  # official example and pipeline default
    "guidance": 5.0,              # official example and pipeline default
    # The repo's model_index.json names the generic Wan transformer; the official
    # example loads these classes instead (the Wan one gives ghost images).
    "classes": {
        "transformer": ("diffusers", "ChronoEditTransformer3DModel"),
        "image_encoder": ("transformers", "CLIPVisionModel"),
    },
    "float32": ["vae", "image_encoder"],   # as in the official example
    "frames": 5,                  # plain editing mode; the last frame is the result
    "max_area": 720 * 1280,       # official example
    "text_limit": 512,            # its text encoder reads up to 512 tokens
    "tokenizer": "tokenizer",
}


def chrono_size(width, height, max_area, mod):
    """Output size exactly as computed in ChronoEdit's official example."""
    aspect = height / width
    h = round(math.sqrt(max_area * aspect)) // mod * mod
    w = round(math.sqrt(max_area / aspect)) // mod * mod
    return max(mod, w), max(mod, h)


def call_kwargs(im, prompt, steps, guidance, mod=16):
    from PIL import Image

    w, h = chrono_size(*im.size, MODEL["max_area"], mod)
    ref = im.resize((w, h), Image.Resampling.LANCZOS)
    return dict(image=ref, prompt=prompt, height=h, width=w,
                num_frames=MODEL["frames"], num_inference_steps=steps,
                guidance_scale=guidance, max_sequence_length=MODEL["text_limit"],
                enable_temporal_reasoning=False, num_temporal_reasoning_steps=0)


# ---------------- Paths ----------------
def output_path_for(img_path, create=True):
    """.../indoor/720p/FIG_1.jpg -> .../indoor/<OUTPUT_GROUP>/720p/FIG_1.jpg"""
    res_dir = os.path.dirname(img_path)
    scene_dir = os.path.dirname(res_dir)
    out_dir = os.path.join(scene_dir, MODEL["group"], os.path.basename(res_dir))
    if create:
        os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, os.path.basename(img_path))


def to_local(path):
    p = path.strip().replace("\\", "/")
    m = re.search(r"(?i)^[a-z]:/.*?/dataset/(.*)$", p)
    if m:
        return os.path.join(BASE_DIR, m.group(1))
    if os.path.isabs(p):
        return p
    return os.path.join(BASE_DIR, p)


# ---------------- Prompt file ----------------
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


def build_jobs():
    jobs = []
    for idx, entry in enumerate(parse_prompts(PROMPTS_FILE)):
        for src in entry["images"]:
            jobs.append((src, entry["prompt"], BASE_SEED + idx, entry["name"]))
    return jobs


# ---------------- GPUs and logging ----------------
def list_gpus(free_threshold_gb):
    """Ask nvidia-smi which GPUs exist and how busy they are (no torch in the launcher)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return []

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        idx, used, total = int(parts[0]), float(parts[1]), float(parts[2])
        gpus.append({"index": idx, "used_gb": used / 1024, "total_gb": total / 1024,
                     "free": (used / 1024) <= free_threshold_gb})
    return gpus


def make_logger(log_file):
    def log(msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
    return log


def save_image(img, path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        img.convert("RGB").save(path, quality=95)
    else:
        img.save(path)


# ---------------- Model loading (worker only) ----------------
def component_class(repo, sub):
    """The class for one component: the one set in MODEL if any, otherwise model_index.json's."""
    import importlib

    if sub in MODEL.get("classes", {}):
        library, class_name = MODEL["classes"][sub]
    else:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(repo, "model_index.json"), encoding="utf-8") as f:
            library, class_name = json.load(f)[sub]
    return getattr(importlib.import_module(library), class_name)


def load_plain(repo, sub, dtype):
    """Load one component uncompressed, in the given precision."""
    return component_class(repo, sub).from_pretrained(repo, subfolder=sub, torch_dtype=dtype)


def load_pipeline(log, repo):
    import torch
    import diffusers

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to this worker.")
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f"{torch.cuda.get_device_name(0)} ({total:.1f} GB) | {repo} | "
        f"full precision, no compression, sequential offload")

    extra = {}
    for sub in MODEL.get("float32", []):
        log(f"loading {sub} (float32)...")
        extra[sub] = load_plain(repo, sub, torch.float32)
    for sub in MODEL.get("classes", {}):
        if sub not in extra:
            log(f"loading {sub} (bfloat16)...")
            extra[sub] = load_plain(repo, sub, torch.bfloat16)

    log("assembling pipeline (bfloat16)...")
    pipe = getattr(diffusers, MODEL["pipeline"]).from_pretrained(
        repo, torch_dtype=torch.bfloat16, **extra)

    # Record exactly what was loaded, so the log proves nothing is compressed.
    for name, part in pipe.components.items():
        if isinstance(part, torch.nn.Module):
            params = list(part.parameters())
            dtypes = sorted({str(p.dtype).replace("torch.", "") for p in params})
            quantized = bool(getattr(part, "is_quantized", False) or
                             getattr(part, "quantization_config", None) is not None)
            billions = sum(p.numel() for p in params) / 1e9
            log(f"  {name}: {type(part).__name__}, {billions:.2f}B params, "
                f"{'/'.join(dtypes)}{', QUANTIZED' if quantized else ''}")

    pipe.enable_sequential_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    log("ready")
    return pipe


# ---------------- Generation (worker only) ----------------
class PipeCaller:
    """Calls the pipeline with only the arguments this diffusers version accepts."""

    def __init__(self, pipe, log):
        import inspect
        self.pipe, self.log = pipe, log
        params = inspect.signature(pipe.__call__).parameters
        takes_any = any(p.kind == p.VAR_KEYWORD for p in params.values())
        self.accepted = None if takes_any else set(params)
        if self.accepted is not None:
            for key in ("image", "prompt"):
                if key not in self.accepted:
                    raise SystemExit(f"{type(pipe).__name__} has no '{key}' argument in this "
                                     f"diffusers version. Stopping instead of running without it.")
        self.warned = False
        self.drop_max_seq = False
        # Size multiple used by ChronoEdit's official example (16 for Wan-based models).
        try:
            self.mod = int(pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1])
        except Exception:
            self.mod = 16

    def __call__(self, kwargs, seed):
        kwargs = dict(kwargs)
        if self.accepted is not None:
            dropped = sorted(k for k in kwargs if k not in self.accepted)
            if dropped and not self.warned:
                self.log(f"note: this pipeline version ignores {dropped}")
                self.warned = True
            kwargs = {k: v for k, v in kwargs.items() if k in self.accepted}
        if self.drop_max_seq:
            kwargs.pop("max_sequence_length", None)

        try:
            return self._run(kwargs, seed)
        except ValueError as e:
            if "max_sequence_length" in kwargs and "max_sequence_length" in str(e):
                self.log(f"note: {e} -> using the pipeline's default prompt length")
                self.drop_max_seq = True
                kwargs.pop("max_sequence_length")
                return self._run(kwargs, seed)
            raise

    def _run(self, kwargs, seed):
        import torch
        generator = torch.Generator("cpu").manual_seed(seed)
        return result_image(self.pipe(generator=generator, **kwargs))


def result_image(out):
    """The edited picture as a PIL image, from an image pipeline or a video pipeline."""
    import numpy as np
    from PIL import Image

    if getattr(out, "images", None) is not None:
        img = out.images[0]
    else:
        # Video pipelines (ChronoEdit): frames go from your photo to the edit,
        # so the last frame is the edited image - as in the official example.
        img = out.frames[0][-1]

    if isinstance(img, Image.Image):
        return img
    if hasattr(img, "detach"):                       # torch tensor
        img = img.detach().float().cpu().numpy()
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = arr.transpose(1, 2, 0)                 # channels-first -> channels-last
    if arr.dtype != np.uint8:
        arr = (arr * 255).clip(0, 255).astype("uint8")   # same conversion as the example
    return Image.fromarray(arr)


def count_tokens(pipe, prompt):
    """Prompt length in the tokenizer that has the length limit, or None."""
    try:
        return len(getattr(pipe, MODEL["tokenizer"])(prompt).input_ids)
    except Exception:
        return None


def edit_image(caller, src_path, prompt, seed, steps, guidance):
    from PIL import Image, ImageOps

    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    original_size = im.size

    result = caller(call_kwargs(im, prompt, steps, guidance, caller.mod), seed)

    if result.size != original_size:
        result = result.resize(original_size, Image.Resampling.LANCZOS)
    return result


def run_worker(args):
    import torch

    repo = args.repo or MODEL["repo"]
    steps = args.steps or MODEL["steps"]
    guidance = args.guidance if args.guidance is not None else MODEL["guidance"]
    log = make_logger(os.path.join(BASE_DIR, f"generation_log_{MODEL['short']}_bf16_shard{args.shard}.txt"))

    jobs = build_jobs()
    mine = jobs[args.shard::args.num_shards]
    if args.limit:
        mine = mine[:args.limit]

    log(f"{MODEL['label']} (full precision) | shard {args.shard}/{args.num_shards}: "
        f"{len(mine)} of {len(jobs)} images | steps {steps}, guidance {guidance}")

    pipe = load_pipeline(log, repo)
    caller = PipeCaller(pipe, log)
    done = failed = skipped = 0
    times = []
    checked = set()

    for src, prompt, seed, name in mine:
        dst = output_path_for(src)

        if not os.path.isfile(src):
            log(f"  [!] missing source: {src}")
            failed += 1
            continue
        if SKIP_EXISTING and os.path.isfile(dst):
            skipped += 1
            continue

        limit = MODEL.get("text_limit")
        if limit and name not in checked:
            checked.add(name)
            n = count_tokens(pipe, prompt)
            if n and n > limit:
                log(f"  note: the {name} prompt is {n} tokens; this model reads the first {limit}")

        try:
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            result = edit_image(caller, src, prompt, seed, steps, guidance)
            save_image(result, dst)
            dt = time.time() - t0
            times.append(dt)
            done += 1
            peak = torch.cuda.max_memory_allocated() / 1e9
            log(f"  [OK] {name}: {os.path.basename(dst)} ({dt:.0f}s, peak {peak:.1f} GB)")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            failed += 1
            log(f"  [!] OOM on {os.path.basename(src)} - send me this log")
        except Exception as e:
            failed += 1
            log(f"  [!] failed on {os.path.basename(src)}: {type(e).__name__}: {e}")

    avg = f", {sum(times)/len(times):.0f}s avg" if times else ""
    log(f"done: {done} generated, {skipped} skipped, {failed} failed{avg}")
    return 1 if failed and not done else 0


# ---------------- Download (separate process, before the workers) ----------------
def run_download(repo):
    try:
        from diffusers import DiffusionPipeline
        if hasattr(DiffusionPipeline, "download"):
            path = DiffusionPipeline.download(repo)
        else:
            from huggingface_hub import snapshot_download
            path = snapshot_download(
                repo, allow_patterns=["model_index.json", "*/*"],
                ignore_patterns=["*.bin", "*.pt", "*.ckpt", "*.onnx*", "*.msgpack", "*.h5"])
    except Exception as e:
        text = str(e)
        print(f"\nDownload failed: {type(e).__name__}: {text[:600]}")
        if any(k in text.lower() for k in ("gated", "401", "403", "restricted", "access")):
            print(f"\nThis model requires accepting its license first:\n"
                  f"  1. Open https://huggingface.co/{repo} in a browser and agree to the terms.\n"
                  f"  2. Check the server is logged in:  hf auth whoami\n"
                  f"  3. Run this script again.")
        return 1
    print(f"Model files ready: {path}")
    return 0


# ---------------- Launcher ----------------
def choose_gpus(args):
    gpus = list_gpus(args.free_threshold)
    if not gpus:
        print("Could not query nvidia-smi. Is the driver installed?")
        return []

    print(f"\nFound {len(gpus)} GPU(s):")
    for g in gpus:
        state = "free" if g["free"] else "BUSY"
        print(f"  GPU {g['index']}: {g['used_gb']:.1f} / {g['total_gb']:.0f} GB used  [{state}]")

    if args.gpus == "all":
        return [g["index"] for g in gpus]
    if args.gpus:
        want = {int(x) for x in args.gpus.split(",") if x.strip() != ""}
        unknown = want - {g["index"] for g in gpus}
        if unknown:
            print(f"\nNo such GPU: {sorted(unknown)}")
            return []
        return sorted(want)

    busy = [g["index"] for g in gpus if not g["free"]]
    if busy:
        print(f"\nSkipping busy GPU(s) {busy} - someone else may be using them.")
        print("Use --gpus all to override, or --gpus 0,1 to pick your own.")
    return [g["index"] for g in gpus if g["free"]]


def count_done(jobs):
    return sum(1 for j in jobs if os.path.isfile(output_path_for(j[0], create=False)))


def launch(args, jobs):
    repo = args.repo or MODEL["repo"]
    script = os.path.abspath(__file__)

    print(f"\n========== {MODEL['label']}, full precision  ({repo})  ->  {MODEL['group']} ==========")
    todo = [j for j in jobs if os.path.isfile(j[0])
            and not os.path.isfile(output_path_for(j[0], create=False))]
    if not todo:
        print("All outputs already exist. Nothing to do.")
        return 0
    print(f"{len(todo)} of {len(jobs)} images still to generate.")

    if not args.skip_download:
        print("\nChecking model files (downloads only the first time)...\n")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        if subprocess.call([sys.executable, script, "--download-only", "--repo", repo], env=env) != 0:
            return 1

    chosen = choose_gpus(args)
    if not chosen:
        print("\nNo usable GPUs. Nothing launched.")
        return 1

    n = len(chosen)
    print(f"\nLaunching {n} worker(s) on GPU(s) {chosen}.")
    procs = []
    for shard, gpu in enumerate(chosen):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, script, "--worker", "--shard", str(shard), "--num-shards", str(n)]
        if args.repo:
            cmd += ["--repo", args.repo]
        if args.steps:
            cmd += ["--steps", str(args.steps)]
        if args.guidance is not None:
            cmd += ["--guidance", str(args.guidance)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]

        logpath = os.path.join(BASE_DIR, f"worker_{MODEL['short']}_bf16_gpu{gpu}.log")
        logf = open(logpath, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        procs.append({"proc": p, "gpu": gpu, "log": logf, "path": logpath})
        print(f"  GPU {gpu}: pid {p.pid}")

    print("\nRunning. Follow one worker with:")
    print(f"  tail -f {procs[0]['path']}")
    print("Ctrl+C stops everything; rerun to resume where it left off.\n")

    t0 = time.time()
    try:
        while any(w["proc"].poll() is None for w in procs):
            time.sleep(5)
            alive = sum(1 for w in procs if w["proc"].poll() is None)
            mins = (time.time() - t0) / 60
            print(f"\r  {alive}/{n} workers running, {mins:.1f} min elapsed   ", end="", flush=True)
    except KeyboardInterrupt:
        print("\n\nStopping workers...")
        for w in procs:
            if w["proc"].poll() is None:
                w["proc"].send_signal(signal.SIGINT)
        for w in procs:
            try:
                w["proc"].wait(timeout=30)
            except subprocess.TimeoutExpired:
                w["proc"].kill()
        print("Stopped. Rerun to resume - finished images are skipped.")
        return 130
    finally:
        for w in procs:
            w["log"].close()

    print(f"\n\nAll workers finished in {(time.time() - t0)/60:.1f} min.\n")
    for w in procs:
        code = w["proc"].returncode
        tail = ""
        try:
            with open(w["path"], encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if "done:" in ln]
                tail = lines[-1].split("done:")[-1].strip() if lines else ""
        except OSError:
            pass
        status = "ok" if code == 0 else f"exit {code}"
        print(f"  GPU {w['gpu']}: {status}  {tail}")

    produced = count_done(jobs)
    print(f"\n{produced} of {len(jobs)} {MODEL['label']} full-precision outputs now on disk.")
    return 0 if produced == len(jobs) else 1


def run_launcher(args):
    if not os.path.isfile(PROMPTS_FILE):
        raise SystemExit(f"Prompts file not found: {PROMPTS_FILE}\n"
                         f"Set FLUX_BASE_DIR to the directory containing it.")

    jobs = build_jobs()
    missing = [j[0] for j in jobs if not os.path.isfile(j[0])]
    print(f"\n{len(jobs)} images listed, {len(jobs) - len(missing)} found on disk.")
    for m in missing[:5]:
        print(f"  missing: {m}")
    if len(missing) > 5:
        print(f"  ... and {len(missing) - 5} more")

    print(f"\n{MODEL['label']}, full precision -> {MODEL['group']}: {count_done(jobs)}/{len(jobs)} done")

    if args.dry_run:
        print("\nDry run only - nothing launched.")
        return 0
    if not jobs or len(missing) == len(jobs):
        print("\nNothing to do.")
        return 1
    return launch(args, jobs)


# ---------------- Entry point ----------------
def main():
    ap = argparse.ArgumentParser(description=f"{MODEL['label']} in full precision, across all free GPUs.")
    ap.add_argument("--gpus", default="",
                    help="'all', or a comma list like 0,2. Default: every free GPU.")
    ap.add_argument("--steps", type=int, default=0, help=f"Default: {MODEL['steps']}.")
    ap.add_argument("--guidance", type=float, default=None, help=f"Default: {MODEL['guidance']}.")
    ap.add_argument("--repo", default="", help=f"Hugging Face repo (default {MODEL['repo']}).")
    ap.add_argument("--limit", type=int, default=0, help="Stop each worker after N images.")
    ap.add_argument("--free-threshold", type=float, default=2.0,
                    help="GB a GPU may already use and still count as free.")
    ap.add_argument("--skip-download", action="store_true",
                    help="Don't check the model files before launching.")
    ap.add_argument("--dry-run", action="store_true")

    # Internal: used when the launcher starts child processes.
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--download-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)

    args = ap.parse_args()

    if args.download_only:
        return run_download(args.repo)
    if args.worker:
        return run_worker(args)
    return run_launcher(args)


if __name__ == "__main__":
    sys.exit(main())
