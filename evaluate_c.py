"""C1-C7 evaluation. Upload this standalone script to the PairCustomization root.

python evaluate_c.py
python evaluate_c.py --experiments C1 C2
python evaluate_c.py --layout-only --output-dir test_outputs/C/RUN

Matching completed A1/A2/A3 runs are discovered automatically. Explicitly select
them with --a1-dir/--a2-dir/--a3-dir. Missing controls are generated, never omitted.
"""

import argparse
from datetime import datetime
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
SEED, INV_SEED, STEPS, SIZE = 1234123, 7865, 50, 1024
STYLES = {
    "B1": dict(folder="01_B1_digital_art", text="in digital art style",
               weight="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors"),
    "B2": dict(folder="02_B2_vintage_poster", text="in vintage poster style",
               weight="example_loras/tram_poster_style/pytorch_lora_weights.safetensors"),
    "B3": dict(folder="03_B3_ink_painting", text="in traditional Chinese ink painting",
               weight="example_loras/wash_drawing_style/pytorch_lora_weights.safetensors"),
}
A1_PROMPTS = [
    ("A1-1_dog", "A photo of a dog"), ("A1-2_cat", "A photo of a cat"),
    ("A1-3_horse", "A photo of a horse"),
    ("A1-4_dog_beach", "A photo of a dog sitting on a beach at sunset"),
    ("A1-5_valley", "A photo of a valley"),
]
REAL = {
    "A3-1_official_man": ("data/man_painting_style/real/image.png", "A professional headshot of a man"),
    "A3-4_cat": ("data/realimage/cat.jpg", "A photo of a tabby cat sitting on a paved path outdoors"),
    "A3-5_scenery": ("data/realimage/scenery.jpg", "A photo of snow-capped mountains, a pine forest and a grassy meadow with white yurts and grazing horses"),
    "A3-6_man": ("data/realimage/man.jpg", "A portrait photo of a man wearing dark clothing against a gray background"),
}
EXPERIMENTS = {
    "C1": ("B1", "Base / text-only / official / trained", ["Base SDXL", "Text-only style", "Official LoRA", "B1 trained LoRA"]),
    "C2": ("B1", "Digital art + painting", ["Official + official", "B1 trained + official"]),
    "C3": ("B1", "Real-image digital art", ["Input to inversion", "Official LoRA", "B1 trained LoRA"]),
    "C4": ("B2", "Generated vintage poster", ["Base SDXL", "B2 vintage poster"]),
    "C5": ("B2", "Real-image vintage poster", ["Input to inversion", "B2 vintage poster"]),
    "C6": ("B3", "Generated ink painting", ["Base SDXL", "B3 ink painting"]),
    "C7": ("B3", "Real-image ink painting", ["Input to inversion", "B3 ink painting"]),
}


def resolve(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def make_plan(selected):
    """Serializable plan: each cell is an actual image, with explicit generation settings."""
    rows = {name: [] for name in selected}

    def add(exp, key, prompt, specs):
        style, _, _ = EXPERIMENTS[exp]
        cells = []
        for variant, method, weight in specs:
            cells.append(dict(file=f"{STYLES[style]['folder']}/{exp}/{variant}/{key}.png",
                              method=method, weight=weight))
        rows[exp].append(dict(id=key, prompt=prompt, cells=cells))

    if "C1" in rows:
        for key, prompt in A1_PROMPTS:
            add("C1", key, prompt, [("01_base", "base", None), ("02_text_only", "text", None),
                                  ("03_official", "style", "official_art"), ("04_trained", "style", "B1")])
    if "C2" in rows:
        for key, prompt in [("A2-1_dog", "A photo of a dog"), ("A2-4_school", "A photo of a school")]:
            add("C2", key, prompt, [("01_official_mix", "mixed", "official_art"),
                                   ("02_trained_mix", "mixed", "B1")])
    for exp, keys, weight, official in [
        ("C3", ["A3-1_official_man", "A3-5_scenery"], "B1", True),
        ("C5", ["A3-4_cat", "A3-5_scenery"], "B2", False),
        ("C7", ["A3-6_man", "A3-5_scenery"], "B3", False),
    ]:
        if exp in rows:
            for key in keys:
                specs = [("01_input", "input", None)]
                if official:
                    specs.append(("02_official", "edit", "official_art"))
                specs.append(("03_trained" if official else "02_trained", "edit", weight))
                add(exp, key, REAL[key][1], specs)
    for exp, weight, prompts in [
        ("C4", "B2", [("cat", "A photo of a cat"), ("horse", "A photo of a horse"), ("school", "A photo of a school")]),
        ("C6", "B3", [("woman", "A portrait photo of a woman"), ("horse", "A photo of a horse"), ("school", "A photo of a school")]),
    ]:
        if exp in rows:
            for key, prompt in prompts:
                add(exp, key, prompt, [("01_base", "base", None), ("02_trained", "style", weight)])
    return rows


def get_font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap(draw, text, font, width):
    lines, current = [], ""
    for word in text.split():
        candidate = (current + " " + word).strip()
        if current and draw.textlength(candidate, font=font) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    return lines + [current]


def draw_sheet(output, exp, rows, tile):
    _, title, columns = EXPERIMENTS[exp]
    margin, gap, header = 24, 16, 150
    width = margin * 2 + len(columns) * tile + (len(columns) - 1) * gap
    small, large = get_font(18), get_font(28)
    measuring = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    labels = [wrap(measuring, row["id"] + " | " + row["prompt"], small, width - margin * 2) for row in rows]
    heights = [len(lines) * 24 + 20 + tile + gap for lines in labels]
    sheet = Image.new("RGB", (width, header + sum(heights) + margin), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 12), exp + " | " + title, font=large, fill="#12385e")
    if exp in ["C3", "C5", "C7"]:
        caption = "Real image | DDIM | seed 7865 | 50 / 50 steps | CFG 5 | style 4 | start 1000"
    elif exp == "C2":
        caption = "Text to image | seed 1234123 | 50 steps | CFG 7.5 | styles 4.5 + 4.5"
    else:
        caption = "Text to image | seed 1234123 | 50 steps | CFG 5 | style 4"
    for i, line in enumerate(wrap(draw, caption, small, width - margin * 2)):
        draw.text((margin, 50 + i * 23), line, font=small, fill="#555555")
    for col, name in enumerate(columns):
        draw.text((margin + col * (tile + gap), 110), name, font=small, fill="#12385e")
    y = header
    for row, lines, height in zip(rows, labels, heights):
        for i, line in enumerate(lines):
            draw.text((margin, y + i * 24), line, font=small, fill="#12385e")
        for col, cell in enumerate(row["cells"]):
            path = output / cell["file"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing result for layout: {path}")
            with Image.open(path) as original:
                img = ImageOps.contain(original.convert("RGB"), (tile, tile))
            x, top = margin + col * (tile + gap), y + len(lines) * 24 + 12
            draw.rectangle((x, top, x + tile - 1, top + tile - 1), fill="#eeeeee")
            sheet.paste(img, (x + (tile - img.width) // 2, top + (tile - img.height) // 2))
        y += height
    return sheet


def build_layout(output, tile):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    for exp, rows in meta["experiments"].items():
        target = output / STYLES[EXPERIMENTS[exp][0]]["folder"] / "comparisons"
        target.mkdir(parents=True, exist_ok=True)
        draw_sheet(output, exp, rows, tile).save(target / f"{exp}_all.png")
        for row in rows:
            draw_sheet(output, exp, [row], tile).save(target / f"{exp}_{row['id']}.png")
    print(f"Style-specific comparison sheets saved under: {output}", flush=True)


def choose_source(root, kind, explicit, resize_mode, expected_weights=None):
    """Only reuse outputs from the earlier scripts when their recorded settings match."""
    candidates = [resolve(root, explicit)] if explicit else sorted(
        (root / "test_outputs" / kind).glob("*/run_config.json"), reverse=True)
    for candidate in candidates:
        folder = candidate if explicit else candidate.parent
        try:
            meta = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
            expected = dict(model=MODEL, vae=VAE, seed=INV_SEED if kind == "A3" else SEED,
                            steps=STEPS, cfg=7.5 if kind == "A2" else 5.0, status="complete")
            if kind == "A3":
                expected.update(size=[SIZE, SIZE], preprocessing=resize_mode, scheduler="DDIM", edit_precision="float16")
                if meta.get("renoise") != dict(num_renoise_steps=1, inversion_max_step=1, perform_noise_correction=False):
                    raise ValueError("ReNoise settings differ")
                if meta.get("styles", {}).get("digital_art", {}).get("scale") != 4.0 or meta.get("styles", {}).get("digital_art", {}).get("start") != 1000:
                    raise ValueError("A3 digital art settings differ")
            else:
                expected.update(width=SIZE, height=SIZE, precision="float16")
                if not meta.get("scheduler_class") or not meta.get("scheduler_config"):
                    raise ValueError("Missing scheduler metadata")
                if not (folder / "initial_latents.pt").is_file():
                    raise ValueError("Missing saved initial noise")
                if kind == "A1" and meta.get("style_guidance") != 4.0:
                    raise ValueError("A1 style guidance differs")
                if kind == "A2" and meta.get("mixed_style_guidance") != [4.5, 4.5]:
                    raise ValueError("A2 mixed guidance differs")
                if kind == "A2" and meta.get("mixed_start_LoRA_step") != 800:
                    raise ValueError("A2 mixed threshold differs")
                if meta.get("adapter_scale") != 1.0:
                    raise ValueError("Adapter scale differs")
            for key, value in expected.items():
                if meta.get(key) != value:
                    raise ValueError(f"{key}: expected {value!r}, found {meta.get(key)!r}")
            if expected_weights:
                recorded = ({"official_art": meta.get("lora_path")} if kind == "A1" else
                            {"official_art": meta.get("art_lora"), "official_painting": meta.get("painting_lora")} if kind == "A2" else
                            {"official_art": meta.get("weights", {}).get("digital_art")})
                for key, value in recorded.items():
                    if not value or resolve(root, value) != expected_weights[key]:
                        raise ValueError(f"Recorded {key} path differs from the selected official weight")
            print(f"Matched {kind} source: {folder}", flush=True)
            return folder, meta
        except (OSError, ValueError, KeyError) as error:
            if explicit:
                raise ValueError(f"Cannot reuse explicitly selected {kind} run {folder}: {error}") from error
            print(f"Skipping incompatible {kind} run {folder}: {error}", flush=True)
    return None


def run(args, root, output, plan):
    cache = resolve(root, args.cache_dir)
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache)
    sys.path.insert(0, str(root))
    os.chdir(root)
    import numpy as np
    import torch
    import diffusers
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline, DDIMScheduler
    from modules import (StableDiffusionXLPipelineLoraGuidance,
                         StableDiffusionXLImg2ImgPipelineLoraGuidance,
                         ReNoiseGetPipes, ReNoiseRunConfig, ReNoiseinvert)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Start the server in GPU mode.")
    weights = {key: resolve(root, getattr(args, key.lower() + "_weight")) for key in STYLES}
    weights.update(official_art=resolve(root, args.official_art), official_painting=resolve(root, args.official_painting))
    jobs = [(exp, row, cell) for exp, rows in plan.items() for row in rows for cell in row["cells"]]
    needed_weights = {cell["weight"] for _, _, cell in jobs if cell["weight"]}
    if "C2" in plan:
        needed_weights.add("official_painting")
    for key in needed_weights:
        if not weights[key].is_file():
            raise FileNotFoundError(f"Missing {key} style weight: {weights[key]}")
    real_ids = sorted({row["id"] for _, row, cell in jobs if cell["method"] == "edit"})
    for key in real_ids:
        if not (root / REAL[key][0]).is_file():
            raise FileNotFoundError(root / REAL[key][0])
    kinds = (["A1"] if any(x in plan for x in ["C1", "C4", "C6"]) else [])
    kinds += (["A2"] if "C2" in plan else []) + (["A3"] if real_ids else [])
    sources = {kind: choose_source(root, kind, getattr(args, kind.lower() + "_dir"), args.resize_mode, weights) for kind in kinds}
    output.mkdir(parents=True, exist_ok=False)
    common = output / "00_shared"
    for folder in ["inputs", "inversion_latents", "initial_noise"]:
        (common / folder).mkdir(parents=True)
    for _, _, cell in jobs:
        (output / cell["file"]).parent.mkdir(parents=True, exist_ok=True)
    meta = dict(status="running", model=MODEL, vae=VAE, seed=SEED, inversion_seed=INV_SEED,
                size=[SIZE, SIZE], steps=STEPS, precision="float16", resize_mode=args.resize_mode,
                styles={key: {**val, "weight": str(weights[key])} for key, val in STYLES.items()},
                experiments=plan, sources={key: str(val[0]) if val else None for key, val in sources.items()},
                source_settings={key: val[1] for key, val in sources.items() if val},
                weights={key: str(value) for key, value in weights.items()},
                settings=dict(text_cfg=5.0, style_guidance=4.0, adapter_scale=1.0,
                              mixed_cfg=7.5, mixed_guidance=[4.5, 4.5], mixed_start=800,
                              edit_cfg=5.0, edit_start=1000, negative_prompt="same as content prompt",
                              strength=1.0, denoising_start=0.0, inversion_steps=50,
                              renoise_steps=1, inversion_max_step=1, noise_correction=False),
                generated=0, reused=0, copied_inputs=0,
                noise="Saved CPU initial noise clones for text-to-image; same inversion latent clones for real-image edits.",
                versions={name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]})

    def save():
        (output / "run_config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def seed(value):
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    def copy_result(source, cell):
        shutil.copy2(source, output / cell["file"])
        cell["copied_from"] = str(source)
        meta["reused"] += 1

    # Copy compatible A1/A2 outputs. Verify prompts rather than relying on filenames alone.
    for exp, row, cell in jobs:
        kind = "A2" if exp == "C2" else "A1"
        source = sources.get(kind)
        if not source:
            continue
        folder, info = source
        entries = [x for x in info["prompts"] if x["prompt"] == row["prompt"]]
        if not entries:
            continue
        source_group = None
        if exp == "C2" and cell["weight"] == "official_art":
            source_group = "04_both_styles"
        elif cell["method"] == "base":
            source_group = "01_base_sdxl"
        elif exp == "C1" and cell["method"] == "text":
            source_group = "02_text_only_style"
        elif exp == "C1" and cell["weight"] == "official_art":
            source_group = "03_official_lora"
        if source_group:
            candidate = folder / source_group / (entries[0]["id"] + ".png")
            if candidate.is_file():
                copy_result(candidate, cell)

    # Prepare the exact real-image inputs; reuse A3 latent only if pixels AND prompt match.
    pending_inversions = []
    a3_source = sources.get("A3")
    for key in real_ids:
        path, prompt = REAL[key]
        with Image.open(root / path) as original:
            img = ImageOps.exif_transpose(original).convert("RGB")
            img = (img.resize((SIZE, SIZE), Image.Resampling.LANCZOS) if args.resize_mode == "resize"
                   else ImageOps.fit(img, (SIZE, SIZE), Image.Resampling.LANCZOS))
        img.save(common / "inputs" / (key + ".png"))
        latent_file = common / "inversion_latents" / (key + ".pt")
        matched = False
        if a3_source:
            folder, info = a3_source
            entries = [x for x in info["cases"] if x["id"] == key and x["prompt"] == prompt]
            prepared = folder / "02_inputs" / (key + ".png")
            latent = folder / "03_inversion_latents" / (key + ".pt")
            if entries and prepared.is_file() and latent.is_file():
                with Image.open(prepared) as previous:
                    matched = previous.convert("RGB").size == img.size and previous.convert("RGB").tobytes() == img.tobytes()
                if matched:
                    shutil.copy2(latent, latent_file)
                    meta.setdefault("inversion_sources", {})[key] = str(latent)
        if not matched:
            pending_inversions.append(key)
        for exp, row, cell in jobs:
            if row["id"] != key:
                continue
            if cell["method"] == "input":
                shutil.copy2(common / "inputs" / (key + ".png"), output / cell["file"])
                meta["copied_inputs"] += 1
            elif matched and cell["method"] == "edit" and cell["weight"] == "official_art":
                candidate = a3_source[0] / "04_digital_art" / (key + ".png")
                if candidate.is_file():
                    copy_result(candidate, cell)
    save()

    if pending_inversions:
        seed(INV_SEED)
        inversion, unused = ReNoiseGetPipes("SDXL", "DDIM", device="cuda")
        del unused
        free()
        config = ReNoiseRunConfig(model_type="SDXL", num_inference_steps=STEPS,
                                 num_inversion_steps=STEPS, num_renoise_steps=1,
                                 scheduler_type="DDIM", perform_noise_correction=False,
                                 inversion_max_step=1, seed=INV_SEED)
        for key in pending_inversions:
            seed(INV_SEED)
            print(f"Inverting {key}", flush=True)
            with Image.open(common / "inputs" / (key + ".png")) as img:
                result = ReNoiseinvert(img.convert("RGB"), REAL[key][1], config,
                                       pipe_inversion=inversion, pipe_inference=None,
                                       do_reconstruction=False, edit_cfg=5.0)
            torch.save(result[1].detach().cpu().clone(), common / "inversion_latents" / (key + ".pt"))
            del result
            meta.setdefault("inversion_sources", {})[key] = "generated"
            save()
        del inversion
        free()

    options = dict(cache_dir=str(cache), torch_dtype=torch.float16)

    def load_pipe(cls):
        vae = AutoencoderKL.from_pretrained(VAE, **options)
        return cls.from_pretrained(MODEL, vae=vae, **options).to("cuda")

    def scheduler_for(pipe, kind):
        source = sources.get(kind)
        if source:
            info = source[1]
            if kind == "A3":
                cfg = info.get("editing_scheduler_configs", {}).get("digital_art", dict(pipe.scheduler.config))
                pipe.scheduler = DDIMScheduler.from_config(cfg)
            else:
                cls = getattr(diffusers, info["scheduler_class"])
                pipe.scheduler = cls.from_config(info["scheduler_config"])
        elif kind == "A3":
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        meta.setdefault("schedulers", {})[kind] = dict(name=type(pipe.scheduler).__name__, config=dict(pipe.scheduler.config))

    noise_cache = {}

    def noise(kind, pipe):
        if kind not in noise_cache:
            source = sources.get(kind)
            shape = (1, pipe.unet.config.in_channels, SIZE // pipe.vae_scale_factor, SIZE // pipe.vae_scale_factor)
            value = (torch.load(source[0] / "initial_latents.pt", map_location="cpu", weights_only=True) if source
                     else torch.randn(shape, generator=torch.Generator("cpu").manual_seed(SEED), dtype=torch.float16))
            if tuple(value.shape) != shape or value.dtype != torch.float16:
                raise ValueError(f"Incompatible {kind} saved noise: {value.shape}, {value.dtype}")
            noise_cache[kind] = value
            torch.save(value, common / "initial_noise" / (kind + ".pt"))
        return noise_cache[kind].clone().to("cuda")

    def missing(methods):
        return [(exp, row, cell) for exp, row, cell in jobs
                if cell["method"] in methods and not (output / cell["file"]).is_file()]

    # Base and text-only controls use the native SDXL pipeline, with no LoRA loaded.
    baseline_cache = {}
    for exp, row, cell in jobs:
        if cell["method"] == "base" and (output / cell["file"]).is_file():
            baseline_cache[row["prompt"]] = output / cell["file"]
    controls = missing({"base", "text"})
    if controls:
        pipe = load_pipe(StableDiffusionXLPipeline)
        scheduler_for(pipe, "A1")
        for exp, row, cell in controls:
            if cell["method"] == "base" and row["prompt"] in baseline_cache:
                copy_result(baseline_cache[row["prompt"]], cell)
                continue
            seed(SEED)
            text = row["prompt"] + (" in digital art style" if cell["method"] == "text" else "")
            print(f"Generating {exp}/{row['id']}/{cell['method']}", flush=True)
            with torch.inference_mode():
                img = pipe(prompt=text, height=SIZE, width=SIZE, num_inference_steps=STEPS,
                           guidance_scale=5.0, latents=noise("A1", pipe)).images[0]
            img.save(output / cell["file"])
            if cell["method"] == "base":
                baseline_cache[row["prompt"]] = output / cell["file"]
            meta["generated"] += 1
            save()
        del pipe
        free()

    # Fresh pipelines per weight avoid leaving another style adapter active.
    for weight in ["official_art", "B1", "B2", "B3"]:
        subset = [job for job in missing({"style"}) if job[2]["weight"] == weight]
        if not subset:
            continue
        pipe = load_pipe(StableDiffusionXLPipelineLoraGuidance)
        scheduler_for(pipe, "A1")
        pipe.load_lora_weights(str(weights[weight]), adapter_name="style_weights")
        for exp, row, cell in subset:
            pipe.set_adapters(["style_weights"], 1.0)
            seed(SEED)
            text = STYLES[weight]["text"] if weight in STYLES else STYLES["B1"]["text"]
            print(f"Generating {exp}/{row['id']}/{weight}", flush=True)
            with torch.inference_mode():
                img = pipe(prompt=row["prompt"], lora_prompt_add_on=text, height=SIZE, width=SIZE,
                           num_inference_steps=STEPS, guidance_scale=5.0, lora_guidance_scale=4.0,
                           lora_name="style_weights", latents=noise("A1", pipe)).images[0]
            img.save(output / cell["file"])
            meta["generated"] += 1
            save()
        del pipe
        free()

    for weight in ["official_art", "B1"]:
        subset = [job for job in missing({"mixed"}) if job[2]["weight"] == weight]
        if not subset:
            continue
        pipe = load_pipe(StableDiffusionXLPipelineLoraGuidance)
        scheduler_for(pipe, "A2")
        names = ["style_weights_digital_art", "style_weights_painting"]
        pipe.load_lora_weights(str(weights[weight]), adapter_name=names[0])
        pipe.load_lora_weights(str(weights["official_painting"]), adapter_name=names[1])
        for exp, row, cell in subset:
            pipe.set_adapters(names, [0.0, 0.0])
            seed(SEED)
            print(f"Generating {exp}/{row['id']}/{weight} mixed", flush=True)
            with torch.inference_mode():
                img = pipe(prompt=row["prompt"], lora_prompt_add_on=["in digital art style", "in painting style"],
                           height=SIZE, width=SIZE, num_inference_steps=STEPS, guidance_scale=7.5,
                           lora_guidance_scale=[4.5, 4.5], start_LoRA_step=800,
                           lora_name=names, latents=noise("A2", pipe)).images[0]
            img.save(output / cell["file"])
            meta["generated"] += 1
            save()
        del pipe
        free()

    for weight in ["official_art", "B1", "B2", "B3"]:
        subset = [job for job in missing({"edit"}) if job[2]["weight"] == weight]
        if not subset:
            continue
        pipe = load_pipe(StableDiffusionXLImg2ImgPipelineLoraGuidance)
        scheduler_for(pipe, "A3")
        pipe.load_lora_weights(str(weights[weight]), adapter_name="style_weights")
        for exp, row, cell in subset:
            pipe.set_adapters(["style_weights"], 1.0)
            seed(INV_SEED)
            latent = torch.load(common / "inversion_latents" / (row["id"] + ".pt"), map_location="cpu", weights_only=True)
            text = STYLES[weight]["text"] if weight in STYLES else STYLES["B1"]["text"]
            print(f"Editing {exp}/{row['id']}/{weight}", flush=True)
            with torch.inference_mode():
                img = pipe(prompt=row["prompt"], negative_prompt=row["prompt"], lora_prompt_add_on=text,
                           num_inference_steps=STEPS, strength=1.0, denoising_start=0.0,
                           guidance_scale=5.0, lora_guidance_scale=4.0, start_LoRA_step=1000,
                           lora_name="style_weights", image=latent.clone().to(device="cuda", dtype=torch.float16)).images[0]
            img.save(output / cell["file"])
            del latent
            meta["generated"] += 1
            save()
        del pipe
        free()
    if missing({"base", "text", "style", "mixed", "edit", "input"}):
        raise RuntimeError("Some planned outputs are missing; see run_config.json")
    meta["status"] = "complete"
    save()
    print(f"Generated {meta['generated']} | reused/copied results {meta['reused']} | inputs {meta['copied_inputs']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir")
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    for key, style in STYLES.items():
        parser.add_argument("--" + key.lower() + "-weight", default=style["weight"])
    parser.add_argument("--official-art", default="example_loras/lora-dog-digital-art-style.safetensors")
    parser.add_argument("--official-painting", default="example_loras/lora-man-painting-style.safetensors")
    for kind in ["a1", "a2", "a3"]:
        parser.add_argument("--" + kind + "-dir", help="Completed A run folder; auto-discover if omitted")
    parser.add_argument("--resize-mode", choices=["resize", "center-crop"], default="resize")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--layout-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without loading models or writing files")
    args = parser.parse_args()
    if args.tile_size < 384:
        parser.error("--tile-size must be at least 384")
    if args.layout_only and not args.output_dir:
        parser.error("--layout-only requires --output-dir")
    root = Path(args.project_root).expanduser().resolve()
    plan = make_plan(list(dict.fromkeys(args.experiments)))
    if args.dry_run:
        print(json.dumps(dict(styles=STYLES, experiments=plan), ensure_ascii=False, indent=2))
        return
    output = resolve(root, args.output_dir) if args.output_dir else root / "test_outputs" / "C" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not args.layout_only:
        if not (root / "modules").is_dir():
            parser.error("Run inside PairCustomization, or pass --project-root")
        run(args, root, output, plan)
    build_layout(output, args.tile_size)
    print(f"Finished: {output}")


if __name__ == "__main__":
    main()
