#!/usr/bin/env python3
"""
Batch image editing with FLUX.1-Kontext, Qwen-Image-Edit or ChronoEdit-14B.
Same prompts file, same images, same seeds, same sharding: one worker per free GPU.

    python edit_gen_auto.py --model chronoedit
    python edit_gen_auto.py --model qwen
    python edit_gen_auto.py --model kontext        # your original FLUX.1-Kontext run
    python edit_gen_auto.py --model qwen,chronoedit    # one after the other

Each model writes to its own folder next to the source folder:
    indoor/720p/X.jpg  ->  indoor/720p_LAMA/X.jpg    kontext (unchanged)
                       ->  indoor/720p_QWEN/X.jpg    qwen
                       ->  indoor/720p_CHRONO/X.jpg  chronoedit

Useful options:
    --dry-run            check paths and show progress per model; loads nothing
    --limit 1            stop each worker after N images (quick test)
    --gpus 0,2           use only these GPUs (default: every free GPU; 'all' = every GPU)
    --steps N            override the model's default number of steps
    --guidance G         override the model's default guidance
    --quant nf4|int8|none        default nf4
    --offload auto|none|model|sequential
    --repo ID            use another Hugging Face repo for the chosen model

Environment: FLUX_BASE_DIR (default [YOUR_PATH]), FLUX_QUANT, FLUX_OFFLOAD.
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

BASE_SEED = 1234
SKIP_EXISTING = True

# Qwen gets the source photo resized to about 1 megapixel (same aspect ratio),
# which is also what FLUX.1-Kontext does internally. ChronoEdit uses its own
# official size (about 720x1280). Every result is resized back to the original
# size afterwards, as before.
TARGET_AREA = 1024 * 1024

MODELS = {
    "kontext": {
        "label": "FLUX.1-Kontext [dev]",
        "repo": "black-forest-labs/FLUX.1-Kontext-dev",
        "pipeline": "FluxKontextPipeline",
        "suffix": "_LAMA",            # keeps your existing outputs where they are
        "steps": 28,
        "guidance": 2.5,
        "quantize": ["transformer", "text_encoder_2"],
    },
    "qwen": {
        "label": "Qwen-Image-Edit-2511",
        "repo": "Qwen/Qwen-Image-Edit-2511",
        "pipeline": "QwenImageEditPlusPipeline",
        "suffix": "_QWEN",
        "steps": 40,
        "guidance": 4.0,              # true CFG scale, as on the model card
        "quantize": ["transformer"],
        # The 7B vision-language text encoder stays in bf16 when offloading
        # (it fits on its own); it is only quantized if everything must stay on the GPU.
        "quantize_if_resident": ["text_encoder"],
        # A small layer that is sensitive to 4-bit; keeping it in bf16 costs almost nothing.
        "keep_full_precision": {"transformer": ["transformer_blocks.0.img_mod"]},
    },
    "chronoedit": {
        "label": "ChronoEdit-14B",
        "repo": "nvidia/ChronoEdit-14B-Diffusers",
        "pipeline": "ChronoEditPipeline",
        "suffix": "_CHRONO",
        "steps": 50,                  # official example and pipeline default
        "guidance": 5.0,              # official example and pipeline default
        "quantize": ["transformer"],  # 14B: 4-bit, like the other two models
        "quantize_if_resident": ["text_encoder"],
        "float32": ["vae", "image_encoder"],   # as in the official example
        # The repo's model_index.json names the generic Wan transformer, which gives ghost
        # images; the official example loads these classes instead.
        "classes": {
            "transformer": ("diffusers", "ChronoEditTransformer3DModel"),
            "image_encoder": ("transformers", "CLIPVisionModel"),
        },
        # ChronoEdit makes a tiny video from your photo to the edited photo;
        # 5 frames is the plain editing mode, and the last frame is the result.
        "frames": 5,
        "max_area": 720 * 1280,       # official example
        "text_limit": 512,            # its text encoder reads up to 512 tokens
    },
}


# ---------------- Path handling ----------------
def to_local(path):
    p = path.strip().replace("\\", "/")
    m = re.search(r"(?i)^[a-z]:/.*?/dataset/(.*)$", p)
    if m:
        return os.path.join(BASE_DIR, m.group(1))
    if os.path.isabs(p):
        return p
    return os.path.join(BASE_DIR, p)


def output_path_for(img_path, suffix, create=True):
    """.../indoor/720p/FIG_1.jpg -> .../indoor/720p<suffix>/FIG_1.jpg"""
    res_dir = os.path.dirname(img_path)
    out_dir = os.path.join(os.path.dirname(res_dir), os.path.basename(res_dir) + suffix)
    if create:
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


def build_jobs():
    jobs = []
    for idx, entry in enumerate(parse_prompts(PROMPTS_FILE)):
        for src in entry["images"]:
            jobs.append((src, entry["prompt"], BASE_SEED + idx, entry["name"]))
    return jobs


# ---------------- GPU discovery ----------------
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


# ---------------- Utilities ----------------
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


def fit_to_area(width, height, area=TARGET_AREA, multiple=32):
    """Same aspect ratio, about `area` pixels, both sides a multiple of 32."""
    ratio = width / height
    w = math.sqrt(area * ratio)
    h = w / ratio
    w = max(multiple, int(round(w / multiple)) * multiple)
    h = max(multiple, int(round(h / multiple)) * multiple)
    return w, h


def resolve_offload(model, quant, offload):
    if offload != "auto":
        return offload
    if quant == "none":
        return "sequential"   # full bf16 never fits in 24 GB
    if model == "kontext":
        return "none"         # nf4 Kontext fits whole (peak 14 GB in your run)
    return "model"            # one component on the GPU at a time, the rest in RAM


# ---------------- Model loading (worker only) ----------------
def component_class(repo, sub, spec):
    """The class for one component: the one set in MODELS if any, otherwise model_index.json's."""
    import importlib

    if sub in spec.get("classes", {}):
        library, class_name = spec["classes"][sub]
    else:
        from huggingface_hub import hf_hub_download
        with open(hf_hub_download(repo, "model_index.json"), encoding="utf-8") as f:
            library, class_name = json.load(f)[sub]
    return library, getattr(importlib.import_module(library), class_name)


def load_plain(repo, sub, dtype, spec):
    """Load one pipeline component without quantization, in the given precision."""
    _, cls = component_class(repo, sub, spec)
    return cls.from_pretrained(repo, subfolder=sub, torch_dtype=dtype)


def load_quantized(repo, sub, quant, spec):
    """Load one pipeline component with bitsandbytes, using the class named in model_index.json."""
    import torch

    library, cls = component_class(repo, sub, spec)

    if library == "diffusers":
        from diffusers import BitsAndBytesConfig
    else:
        from transformers import BitsAndBytesConfig

    if quant == "nf4":
        cfg = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                   bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        cfg = dict(load_in_8bit=True)
    skip = spec.get("keep_full_precision", {}).get(sub)
    if skip and quant == "nf4":
        cfg["llm_int8_skip_modules"] = skip

    return cls.from_pretrained(repo, subfolder=sub,
                               quantization_config=BitsAndBytesConfig(**cfg),
                               torch_dtype=torch.bfloat16)


def load_pipeline(log, model, repo, quant, offload):
    import torch
    import diffusers

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to this worker.")

    spec = MODELS[model]
    mode = resolve_offload(model, quant, offload)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f"{torch.cuda.get_device_name(0)} ({total:.1f} GB) | {repo} | quant {quant}, offload {mode}")

    names = []
    if quant != "none":
        names = list(spec["quantize"])
        if mode == "none":
            names += spec.get("quantize_if_resident", [])

    extra = {}
    for sub in names:
        log(f"loading {sub} ({quant})...")
        part = load_quantized(repo, sub, quant, spec)
        if mode != "none":
            # Park it in RAM so the next part has room on the GPU;
            # offloading brings it back to the GPU when it is needed.
            try:
                part.to("cpu")
            except Exception as e:
                log(f"  could not move {sub} to RAM ({e}); continuing")
            torch.cuda.empty_cache()
        extra[sub] = part

    for sub in spec.get("float32", []):
        log(f"loading {sub} (float32)...")
        extra[sub] = load_plain(repo, sub, torch.float32, spec)
    for sub in spec.get("classes", {}):          # never fall back to model_index.json's class
        if sub not in extra:
            log(f"loading {sub} (bfloat16)...")
            extra[sub] = load_plain(repo, sub, torch.bfloat16, spec)

    log("assembling pipeline...")
    pipe_cls = getattr(diffusers, spec["pipeline"])
    pipe = pipe_cls.from_pretrained(repo, torch_dtype=torch.bfloat16, **extra)

    if mode == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif mode == "model":
        pipe.enable_model_cpu_offload()
    else:
        try:
            pipe.to("cuda")
        except Exception as e:
            log(f"could not move pipeline to GPU ({e}); using model offload")
            pipe.enable_model_cpu_offload()

    pipe.set_progress_bar_config(disable=True)
    log(f"ready ({torch.cuda.memory_allocated()/1e9:.1f} GB resident)")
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


def chrono_size(width, height, max_area, mod):
    """Output size exactly as computed in ChronoEdit's official example."""
    aspect = height / width
    h = round(math.sqrt(max_area * aspect)) // mod * mod
    w = round(math.sqrt(max_area / aspect)) // mod * mod
    return max(mod, w), max(mod, h)


def call_kwargs(model, im, prompt, steps, guidance, mod=16):
    from PIL import Image

    if model == "kontext":
        # Exactly as in flux_gen_auto.py; the pipeline picks its own ~1 MP size.
        return dict(image=im, prompt=prompt, guidance_scale=guidance,
                    num_inference_steps=steps, max_sequence_length=512)

    if model == "chronoedit":
        spec = MODELS["chronoedit"]
        w, h = chrono_size(*im.size, spec["max_area"], mod)
        ref = im.resize((w, h), Image.Resampling.LANCZOS)
        return dict(image=ref, prompt=prompt, height=h, width=w,
                    num_frames=spec["frames"], num_inference_steps=steps,
                    guidance_scale=guidance, max_sequence_length=spec["text_limit"],
                    enable_temporal_reasoning=False, num_temporal_reasoning_steps=0)

    # qwen
    w, h = fit_to_area(*im.size)
    ref = im.resize((w, h), Image.Resampling.LANCZOS)
    # 1024 is Qwen's maximum prompt length, so your long prompts are read in full.
    return dict(image=[ref], prompt=prompt, num_inference_steps=steps, height=h, width=w,
                negative_prompt=" ", true_cfg_scale=guidance,
                guidance_scale=1.0, max_sequence_length=1024)


def count_tokens(pipe, prompt):
    """Prompt length in the pipeline's own tokenizer, or None if it can't be measured."""
    try:
        return len(pipe.tokenizer(prompt).input_ids)
    except Exception:
        return None


def edit_image(caller, model, src_path, prompt, seed, steps, guidance):
    from PIL import Image, ImageOps

    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    original_size = im.size

    result = caller(call_kwargs(model, im, prompt, steps, guidance, caller.mod), seed)

    if result.size != original_size:
        result = result.resize(original_size, Image.Resampling.LANCZOS)
    return result


def run_worker(args):
    import torch

    spec = MODELS[args.model]
    repo = args.repo or spec["repo"]
    steps = args.steps or spec["steps"]
    guidance = args.guidance if args.guidance is not None else spec["guidance"]
    log = make_logger(os.path.join(BASE_DIR, f"generation_log_{args.model}_shard{args.shard}.txt"))

    jobs = build_jobs()
    mine = jobs[args.shard::args.num_shards]
    if args.limit:
        mine = mine[:args.limit]

    log(f"{spec['label']} | shard {args.shard}/{args.num_shards}: {len(mine)} of {len(jobs)} "
        f"images | steps {steps}, guidance {guidance}")

    pipe = load_pipeline(log, args.model, repo, args.quant, args.offload)
    caller = PipeCaller(pipe, log)
    done = failed = skipped = 0
    times = []
    checked = set()

    for src, prompt, seed, name in mine:
        dst = output_path_for(src, spec["suffix"])

        if not os.path.isfile(src):
            log(f"  [!] missing source: {src}")
            failed += 1
            continue
        if SKIP_EXISTING and os.path.isfile(dst):
            skipped += 1
            continue

        limit = spec.get("text_limit")
        if limit and name not in checked:
            checked.add(name)
            n = count_tokens(pipe, prompt)
            if n and n > limit:
                log(f"  note: the {name} prompt is {n} tokens; this model reads the first {limit}")

        try:
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            result = edit_image(caller, args.model, src, prompt, seed, steps, guidance)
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


def count_done(jobs, suffix):
    return sum(1 for j in jobs if os.path.isfile(output_path_for(j[0], suffix, create=False)))


def launch_model(model, args, jobs):
    spec = MODELS[model]
    repo = args.repo or spec["repo"]
    script = os.path.abspath(__file__)

    print(f"\n========== {spec['label']}  ({repo})  ->  *{spec['suffix']} ==========")
    todo = [j for j in jobs if os.path.isfile(j[0])
            and not os.path.isfile(output_path_for(j[0], spec["suffix"], create=False))]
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
        cmd = [sys.executable, script, "--worker", "--model", model,
               "--shard", str(shard), "--num-shards", str(n),
               "--quant", args.quant, "--offload", args.offload]
        if args.repo:
            cmd += ["--repo", args.repo]
        if args.steps:
            cmd += ["--steps", str(args.steps)]
        if args.guidance is not None:
            cmd += ["--guidance", str(args.guidance)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]

        logpath = os.path.join(BASE_DIR, f"worker_{model}_gpu{gpu}.log")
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

    produced = count_done(jobs, spec["suffix"])
    print(f"\n{produced} of {len(jobs)} {spec['label']} outputs now on disk.")
    return 0 if produced == len(jobs) else 1


def run_launcher(args, models):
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

    print("\nOutputs per model:")
    for key, spec in MODELS.items():
        print(f"  {key:10s} {spec['label']:22s} *{spec['suffix']:8s} "
              f"{count_done(jobs, spec['suffix'])}/{len(jobs)}")

    if args.dry_run:
        print("\nDry run only - nothing launched.")
        return 0
    if not jobs or len(missing) == len(jobs):
        print("\nNothing to do.")
        return 1

    worst = 0
    for model in models:
        rc = launch_model(model, args, jobs)
        if rc == 130:
            return rc
        worst = max(worst, rc)
    return worst


# ---------------- Entry point ----------------
def main():
    ap = argparse.ArgumentParser(description="Batch image editing across all available GPUs.")
    ap.add_argument("--model", default="",
                    help="kontext, qwen, chronoedit, or a comma list such as qwen,chronoedit")
    ap.add_argument("--gpus", default="",
                    help="'all', or a comma list like 0,2. Default: every free GPU.")
    ap.add_argument("--quant", default=os.environ.get("FLUX_QUANT", "nf4"),
                    choices=["nf4", "int8", "none"])
    ap.add_argument("--offload", default=os.environ.get("FLUX_OFFLOAD", "auto"),
                    choices=["auto", "none", "model", "sequential"])
    ap.add_argument("--steps", type=int, default=0, help="Default: the model's own.")
    ap.add_argument("--guidance", type=float, default=None, help="Default: the model's own.")
    ap.add_argument("--repo", default="", help="Override the Hugging Face repo (one model only).")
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

    models = [m.strip().lower() for m in args.model.split(",") if m.strip()]
    if not models and not args.dry_run:
        ap.error("choose a model: --model chronoedit, --model qwen or --model kontext")
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        ap.error(f"unknown model(s) {unknown}; choose from {list(MODELS)}")
    if args.repo and len(models) > 1:
        ap.error("--repo can only be used with a single --model")

    if args.worker:
        args.model = models[0]
        return run_worker(args)
    return run_launcher(args, models)


if __name__ == "__main__":
    sys.exit(main())
