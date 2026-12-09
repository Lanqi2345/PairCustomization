"""Z1 school prompts: reuse four A2 school images and generate eight new images.

Place this file in the PairCustomization root and run: python evaluate_z1.py
Rebuild layouts only: python evaluate_z1.py --layout-only --output-dir RUN_FOLDER
"""

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
import shutil
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps


PROMPTS = [
    ("Z1-1_school", "A photo of a school"),
    ("Z1-2_classroom", "A photo of an empty school classroom with rows of desks, windows on both sides, viewed from the back of the room"),
    ("Z1-3_building", "A photo of a school building viewed from the front, with a central entrance and a lawn"),
]
ART_NAME = "style_weights_digital_art"
PAINT_NAME = "style_weights_painting"
ART_PROMPT = "in digital art style"
PAINT_PROMPT = "in painting style"
GROUPS = [
    ("01_base_sdxl", "Base SDXL"),
    ("02_digital_art", "Digital art | 5.5"),
    ("03_painting", "Painting | 5.5"),
    ("04_both_styles", "Mixed styles | 4.5 + 4.5"),
]


def get_font(size):
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def wrap_text(draw, text, selected_font, max_width):
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), candidate, font=selected_font)[2] > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    return lines + ([current] if current else [])


def draw_grid(columns, rows, caption, tile_size):
    """Rows are (label, image_paths); contain preserves the entire image."""
    margin, gap, heading, row_heading = 24, 16, 140, 80
    width = 2 * margin + len(columns) * tile_size + (len(columns) - 1) * gap
    height = heading + len(rows) * (row_heading + tile_size + gap) + margin
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    title_font, label_font, small_font = get_font(30), get_font(23), get_font(18)
    draw.text((margin, 12), "Z1 | School prompt comparison", font=title_font, fill="#12385e")
    draw.text((margin, 55), caption, font=small_font, fill="#555555")
    for col, title in enumerate(columns):
        x = margin + col * (tile_size + gap)
        for line_idx, line in enumerate(wrap_text(draw, title, label_font, tile_size)):
            draw.text((x, 90 + line_idx * 28), line, font=label_font, fill="#12385e")
    for row_index, (label, paths) in enumerate(rows):
        if len(paths) != len(columns):
            raise ValueError("Comparison row has the wrong number of images.")
        y = heading + row_index * (row_heading + tile_size + gap)
        for line_idx, line in enumerate(wrap_text(draw, label, label_font, width - 2 * margin)):
            draw.text((margin, y + 8 + line_idx * 28), line, font=label_font, fill="#12385e")
        for col, path in enumerate(paths):
            if not path.is_file():
                raise FileNotFoundError(f"Missing result; cannot build layout: {path}")
            with Image.open(path) as original:
                tile = ImageOps.contain(original.convert("RGB"), (tile_size, tile_size))
            x, image_y = margin + col * (tile_size + gap), y + row_heading
            draw.rectangle((x, image_y, x + tile_size - 1, image_y + tile_size - 1), fill="#eeeeee")
            sheet.paste(tile, (x + (tile_size - tile.width) // 2,
                               image_y + (tile_size - tile.height) // 2))
    return sheet


def build_layout(output_dir, tile_size):
    meta = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    caption = (f"Seed {meta['seed']} | {meta['steps']} steps | CFG {meta['cfg']} | "
               f"{meta['width']} x {meta['height']} | {meta['precision']}")
    layout_dir = output_dir / "05_comparisons"
    layout_dir.mkdir(exist_ok=True)
    rows = []
    for item in meta["prompts"]:
        paths = [output_dir / folder / f"{item['id']}.png" for folder, _ in GROUPS]
        row = (f"{item['id']} | {item['prompt']}", paths)
        rows.append(row)
        draw_grid([title for _, title in GROUPS], [row], caption, tile_size).save(
            layout_dir / f"{item['id']}_comparison.png")
    draw_grid([title for _, title in GROUPS], rows, caption, tile_size).save(
        layout_dir / "Z1_all_comparison.png")
    print(f"Comparison sheets saved: {layout_dir}", flush=True)


def select_a2(args, root):
    """Reuse only a completed A2 run with matching conditions and saved noise."""
    explicit = args.a2_dir is not None
    candidates = [(root / args.a2_dir).resolve()] if explicit else sorted(
        (root / "test_outputs/A2").glob("*/run_config.json"), reverse=True)
    reasons = []
    for candidate in candidates:
        folder = candidate if explicit else candidate.parent
        try:
            info = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
            expected = dict(status="complete", model=args.model, vae=args.vae, seed=args.seed,
                            steps=args.steps, cfg=args.cfg, width=args.width, height=args.height,
                            precision="float16", digital_art_prompt=ART_PROMPT, painting_prompt=PAINT_PROMPT,
                            single_style_guidance=5.5, mixed_style_guidance=[4.5, 4.5],
                            mixed_start_LoRA_step=800, adapter_scale=1.0)
            for key, value in expected.items():
                if info.get(key) != value:
                    raise ValueError(f"A2 setting differs: {key}")
            # Legacy A2 metadata records weight paths, not historical file hashes.
            # Compare project-relative paths so server results remain portable.
            for key, value in [("art_lora",args.art_lora),("painting_lora",args.painting_lora)]:
                recorded = str(info[key]).replace(chr(92), "/")
                selected = str((root / value).resolve()).replace(chr(92), "/")
                def key_path(path):
                    return path.split("/example_loras/",1)[-1] if "/example_loras/" in path else path
                if key_path(recorded) != key_path(selected):
                    raise ValueError(f"A2 weight path differs: {key}")
            school = next(item for item in info["prompts"] if item["prompt"] == PROMPTS[0][1])
            if Path(school["id"]).name != school["id"]:
                raise ValueError("Invalid source image ID")
            for group,_ in GROUPS:
                path = folder / group / (school["id"] + ".png")
                with Image.open(path) as image:
                    if image.size != (args.width,args.height):
                        raise ValueError(f"A2 source image dimensions differ: {path}")
            if not info.get("versions", {}).get("torch"):
                raise ValueError("A2 torch version is required for reproducible initial noise")
            if not info.get("scheduler_class") or not info.get("scheduler_config"):
                raise ValueError("A2 scheduler metadata is required")
            return folder, info, school["id"]
        except (OSError, ValueError, KeyError, StopIteration, TypeError) as error:
            reasons.append(f"{folder}: {error}")
    raise ValueError("No matching A2 results. Use --a2-dir test_outputs/A2/YOUR_RUN. "
                     "Keep the original official weight files unchanged.\n" + "\n".join(reasons[:3]))


def generate(args, root, output_dir):
    import torch
    import diffusers
    from diffusers import AutoencoderKL

    sys.path.insert(0, str(root))
    os.chdir(root)  # ReNoise imports use paths relative to the repository root.
    from modules import StableDiffusionXLPipelineLoraGuidance

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: start the server in GPU mode.")
    weights = []
    for value in [args.art_lora, args.painting_lora]:
        path = Path(value)
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise FileNotFoundError(f"Missing LoRA file: {path}")
        weights.append(path.resolve())
    source_dir, source_meta, school_id = args.a2_source
    for package, recorded in source_meta.get("versions", {}).items():
        if importlib.metadata.version(package) != recorded:
            raise ValueError(f"Runtime version differs from A2: {package}; use the same environment")
    output_dir.mkdir(parents=True, exist_ok=False)
    for folder, _ in GROUPS:
        (output_dir / folder).mkdir()
    meta = {
        "status": "running", "model": args.model, "vae": args.vae,
        "art_lora": str(weights[0]), "painting_lora": str(weights[1]),
        "seed": args.seed, "steps": args.steps, "cfg": args.cfg,
        "width": args.width, "height": args.height, "precision": "float16",
        "cache_dir": str(args.cache_dir), "gpu": torch.cuda.get_device_name(0),
        "prompts": [{"id": name, "prompt": prompt} for name, prompt in PROMPTS],
        "digital_art_prompt": ART_PROMPT, "painting_prompt": PAINT_PROMPT,
        "single_style_guidance": 5.5, "mixed_style_guidance": [4.5, 4.5],
        "mixed_start_LoRA_step": 800, "adapter_scale": 1.0,
        "noise": "Same saved CPU-generated initial latent tensor, cloned per call.",
        "versions": {name: importlib.metadata.version(name)
                     for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]},
        "source": "https://github.com/PairCustomization/PairCustomization/blob/main/evaluation_scripts/evaluate_multiple_adapters.py",
    }

    def save_meta():
        (output_dir / "run_config.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    meta.update(experiment="Z1", reused=0, generated=0, a2_source=str(source_dir),
                reuse_note="A2 has no historical weight hashes; keep the same official weight files.",
                reused_files={})
    save_meta()
    for folder, _ in GROUPS:
        source_image = source_dir / folder / (school_id + ".png")
        target = output_dir / folder / (PROMPTS[0][0] + ".png")
        shutil.copy2(source_image, target)
        meta["reused_files"][str(target.relative_to(output_dir))] = str(source_image)
        meta["reused"] += 1
    save_meta()
    options = {"cache_dir": str(args.cache_dir), "torch_dtype": torch.float16}
    vae = AutoencoderKL.from_pretrained(args.vae, subfolder=None, **options)
    pipe = StableDiffusionXLPipelineLoraGuidance.from_pretrained(
        args.model, vae=vae, **options).to(device="cuda", dtype=torch.float16)
    pipe.load_lora_weights(str(weights[0]), adapter_name=ART_NAME)
    pipe.load_lora_weights(str(weights[1]), adapter_name=PAINT_NAME)
    scheduler_type = getattr(diffusers, source_meta["scheduler_class"])
    pipe.scheduler = scheduler_type.from_config(source_meta["scheduler_config"])
    meta["scheduler_class"] = type(pipe.scheduler).__name__
    meta["scheduler_config"] = dict(pipe.scheduler.config)
    if args.height % pipe.vae_scale_factor or args.width % pipe.vae_scale_factor:
        raise ValueError("Image dimensions must be divisible by the VAE scale factor.")
    expected_shape = (1, pipe.unet.config.in_channels,
                      args.height // pipe.vae_scale_factor, args.width // pipe.vae_scale_factor)
    source_noise = source_dir / "initial_latents.pt"
    if source_noise.is_file():
        initial_latents = torch.load(source_noise, map_location="cpu", weights_only=True)
        meta["initial_noise_source"] = str(source_noise)
    else:
        # Match evaluate_a2.py exactly. Runtime versions were checked above.
        initial_latents = torch.randn(expected_shape,
                                      generator=torch.Generator("cpu").manual_seed(args.seed),
                                      dtype=torch.float16)
        meta["initial_noise_source"] = "Recreated with the A2 CPU generator, seed, shape and dtype; same recorded runtime versions"
    if tuple(initial_latents.shape) != expected_shape or initial_latents.dtype != torch.float16:
        raise ValueError("Saved A2 noise has incompatible shape or precision")
    torch.save(initial_latents, output_dir / "initial_latents.pt")
    save_meta()

    # Preserve official mixed -> digital art -> painting -> base call order.
    variants = [
        ("04_both_styles", dict(lora_prompt_add_on=[ART_PROMPT, PAINT_PROMPT],
                               lora_guidance_scale=[4.5, 4.5], start_LoRA_step=800,
                               lora_name=[ART_NAME, PAINT_NAME])),
        ("02_digital_art", dict(lora_prompt_add_on=ART_PROMPT,
                               lora_guidance_scale=5.5, lora_name=ART_NAME)),
        ("03_painting", dict(lora_prompt_add_on=PAINT_PROMPT,
                            lora_guidance_scale=5.5, lora_name=PAINT_NAME)),
        ("01_base_sdxl", dict(lora_prompt_add_on=None,
                             lora_guidance_scale=None, lora_name=None)),
    ]
    for image_id, prompt in PROMPTS[1:]:
        for folder, style_args in variants:
            # Explicitly clear BOTH adapters, including before the base output.
            pipe.set_adapters([ART_NAME, PAINT_NAME], [0.0, 0.0])
            torch.manual_seed(args.seed)
            print(f"Generating {image_id} / {folder}", flush=True)
            result = pipe(
                prompt=prompt, height=args.height, width=args.width,
                num_inference_steps=args.steps, guidance_scale=args.cfg,
                latents=initial_latents.clone().to("cuda"), **style_args,
            ).images[0]
            result.save(output_dir / folder / f"{image_id}.png")
            meta["generated"] += 1
            save_meta()
    if (meta["reused"],meta["generated"]) != (4,8):
        raise RuntimeError("Expected 4 reused school images and 8 new images")
    meta["status"] = "complete"
    save_meta()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, help="New output folder; existing folders are not overwritten.")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub")))
    parser.add_argument("--art-lora", default="example_loras/lora-dog-digital-art-style.safetensors")
    parser.add_argument("--painting-lora", default="example_loras/lora-man-painting-style.safetensors")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--vae", default="madebyollin/sdxl-vae-fp16-fix")
    parser.add_argument("--seed", type=int, default=1234123)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--layout-only", action="store_true")
    parser.add_argument("--a2-dir", type=Path, help="Completed A2 run; auto-select matching run if omitted")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Check source results and print plan without loading models")
    args = parser.parse_args()
    if min(args.height, args.width, args.steps, args.tile_size) <= 0:
        parser.error("Dimensions, steps and tile size must be positive.")
    if args.layout_only and args.output_dir is None:
        parser.error("--layout-only requires --output-dir pointing to existing results.")
    if args.cpu_threads < 1 or args.height % 8 or args.width % 8:
        parser.error("Use positive CPU threads and dimensions divisible by 8")
    if args.cfg <= 1 or args.cfg == 5.5:
        parser.error("CFG must be > 1 and different from single-style guidance 5.5")
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    root = args.project_root.resolve()
    if not args.layout_only and not (root / "modules").is_dir():
        parser.error("Run from the PairCustomization root, or pass --project-root.")
    output_dir = (root / args.output_dir).resolve() if args.output_dir else (
        root / "test_outputs/Z1" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args.cache_dir = (root / args.cache_dir).resolve()
    if not args.layout_only:
        if output_dir.exists():
            parser.error(f"Output already exists; choose a new --output-dir: {output_dir}")
        try:
            args.a2_source = select_a2(args, root)
        except ValueError as error:
            parser.error(str(error))
    if args.dry_run:
        if args.layout_only:
            parser.error("Do not combine --dry-run with --layout-only")
        print(json.dumps(dict(prompts=PROMPTS, groups=GROUPS, a2_source=str(args.a2_source[0]),
                              reused=4, generated=8, seed=args.seed, steps=args.steps, cfg=args.cfg,
                              size=[args.width,args.height], output_dir=str(output_dir)),
                         ensure_ascii=False, indent=2))
        return
    if not args.layout_only:
        print(f"Output folder: {output_dir}", flush=True)
        try:
            generate(args, root, output_dir)
        except BaseException as error:
            record = output_dir / "run_config.json"
            if record.is_file():
                meta = json.loads(record.read_text(encoding="utf-8"))
                meta.update(status="failed", error=str(error))
                record.write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
            raise
    build_layout(output_dir, args.tile_size)


if __name__ == "__main__":
    main()
