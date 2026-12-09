"""Simple ink: three prompts x base SDXL / text-only ink / trained Style Guidance.

Upload this file to the PairCustomization project root and run:
    python evaluate_simple_ink.py
Rebuild comparison sheets without loading models:
    python evaluate_simple_ink.py --layout-only --output-dir PATH_TO_RUN
"""

import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont, ImageOps


PROMPTS = [
    ("01_dog", "A photo of a dog"),
    ("02_cat", "A photo of a cat"),
    ("03_horse", "A photo of a horse"),
]
STYLE = "in traditional Chinese ink painting style"
GROUPS = [
    ("01_base_sdxl", "Base SDXL", "Content prompt only; no LoRA"),
    ("02_text_only_style", "Text-only style", "Content + style prompt; no LoRA"),
    ("03_trained_ink", "Trained ink LoRA", "Style Guidance = 4; LoRA scale = 1"),
]


def font(size):
    for name in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]:
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def wrapped_lines(draw, text, selected_font, width):
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), candidate, font=selected_font)[2] > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    return lines + ([current] if current else [])


def build_layout(output_dir, tile_size=512):
    """Arrange existing PNGs only; never crop original experimental results."""
    metadata = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    prompts = metadata["prompts"]
    margin, gap = 24, 16
    heading, row_heading = 130, 90
    width = margin * 2 + tile_size * 3 + gap * 2
    height = heading + len(prompts) * (row_heading + tile_size + gap) + margin
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    title_font, label_font, small_font = font(30), font(23), font(17)
    navy = "#12385e"
    draw.text((margin, 12), "Simple dog ink | Generation comparison", font=title_font, fill=navy)
    summary = (
        f"Seed {metadata['seed']} | {metadata['steps']} steps | CFG {metadata['cfg']} | "
        f"{metadata['width']} x {metadata['height']} | {metadata['precision']}"
    )
    draw.text((margin, 52), summary, font=small_font, fill="#555555")
    for col, (_, label, subtitle) in enumerate(GROUPS):
        x = margin + col * (tile_size + gap)
        draw.text((x, 81), label, font=label_font, fill=navy)
        draw.text((x, 111), subtitle, font=small_font, fill="#555555")

    row_dir = output_dir / "04_comparisons"
    row_dir.mkdir(exist_ok=True)
    for row, item in enumerate(prompts):
        y = heading + row * (row_heading + tile_size + gap)
        label = f"{item['id']} | {item['prompt']}"
        lines = wrapped_lines(draw, label, label_font, width - margin * 2)
        for line_index, line in enumerate(lines):
            draw.text((margin, y + 8 + line_index * 29), line, font=label_font, fill=navy)
        for col, (folder, _, _) in enumerate(GROUPS):
            path = output_dir / folder / f"{item['id']}.png"
            if not path.is_file():
                raise FileNotFoundError(f"Cannot build comparison; missing image: {path}")
            with Image.open(path) as original:
                tile = ImageOps.contain(original.convert("RGB"), (tile_size, tile_size))
                x = margin + col * (tile_size + gap)
                image_y = y + row_heading
                draw.rectangle((x, image_y, x + tile_size - 1, image_y + tile_size - 1),
                               fill="#eeeeee")
                sheet.paste(tile, (x + (tile_size - tile.width) // 2,
                                   image_y + (tile_size - tile.height) // 2))
        strip = Image.new("RGB", (width, heading + row_heading + tile_size + margin), "white")
        strip.paste(sheet.crop((0, 0, width, heading)), (0, 0))
        strip.paste(sheet.crop((0, y, width, y + row_heading + tile_size)), (0, heading))
        strip.save(row_dir / f"{item['id']}_comparison.png")
    sheet.save(row_dir / "simple_ink_all_comparison.png")
    print(f"Comparison sheets: {row_dir}", flush=True)


def run_generation(args, root, output_dir):
    # Heavy imports are delayed so --help and --layout-only work without CUDA.
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline

    sys.path.insert(0, str(root))
    os.chdir(root)  # ReNoise imports use paths relative to the repository root.
    from modules import StableDiffusionXLPipelineLoraGuidance

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Start this server in GPU mode first.")
    lora_path = Path(args.lora_path)
    if not lora_path.is_absolute():
        lora_path = root / lora_path
    if not lora_path.is_file():
        raise FileNotFoundError(f"LoRA weights not found: {lora_path}")

    output_dir.mkdir(parents=True, exist_ok=False)
    for folder, _, _ in GROUPS:
        (output_dir / folder).mkdir()
    metadata = {
        "status": "running", "model": args.model, "vae": args.vae,
        "lora_path": str(lora_path.resolve()), "seed": args.seed,
        "steps": args.steps, "cfg": args.cfg, "style_guidance": 4.0,
        "adapter_scale": 1.0, "style": STYLE, "width": args.width,
        "height": args.height, "precision": "float16", "cache_dir": str(args.cache_dir),
        "gpu": torch.cuda.get_device_name(0),
        "prompts": [{"id": name, "prompt": prompt} for name, prompt in PROMPTS],
        "versions": {name: importlib.metadata.version(name)
                     for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]},
        "noise": "One saved CPU-generated initial latent tensor; cloned for every call.",
    }

    def save_metadata():
        (output_dir / "run_config.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    save_metadata()
    load_options = {"cache_dir": str(args.cache_dir), "torch_dtype": torch.float16}

    def load_vae():
        return AutoencoderKL.from_pretrained(args.vae, **load_options)

    # First generate both control groups before loading ANY LoRA.
    # This avoids custom Style Guidance branches affecting text-only controls.
    print("Loading standard SDXL: generating base and text-only controls.", flush=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, vae=load_vae(), **load_options).to("cuda")
    scheduler_type = type(pipe.scheduler)
    scheduler_config = dict(pipe.scheduler.config)
    metadata["scheduler_class"] = scheduler_type.__name__
    metadata["scheduler_config"] = scheduler_config
    if args.width % pipe.vae_scale_factor or args.height % pipe.vae_scale_factor:
        raise ValueError("Image width and height must be divisible by the VAE scale factor.")
    shape = (1, pipe.unet.config.in_channels,
             args.height // pipe.vae_scale_factor, args.width // pipe.vae_scale_factor)
    initial_latents = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(args.seed),
                                 dtype=torch.float16)
    torch.save(initial_latents, output_dir / "initial_latents.pt")
    save_metadata()

    def common_arguments():
        torch.manual_seed(args.seed)
        return dict(height=args.height, width=args.width, num_inference_steps=args.steps,
                    guidance_scale=args.cfg, latents=initial_latents.clone().to("cuda"))

    for image_id, prompt in PROMPTS:
        for folder, text in [("01_base_sdxl", prompt),
                             ("02_text_only_style", f"{prompt} {STYLE}")]:
            print(f"Generating {image_id} / {folder}", flush=True)
            result = pipe(prompt=text, **common_arguments()).images[0]
            result.save(output_dir / folder / f"{image_id}.png")

    # Load models sequentially: do not keep two SDXL pipelines on the GPU.
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    print("Loading custom SDXL: generating trained ink LoRA results.", flush=True)
    pipe = StableDiffusionXLPipelineLoraGuidance.from_pretrained(
        args.model, vae=load_vae(), **load_options).to("cuda")
    pipe.scheduler = scheduler_type.from_config(scheduler_config)
    pipe.load_lora_weights(str(lora_path), adapter_name="style_weights")

    for image_id, prompt in PROMPTS:
        pipe.set_adapters(["style_weights"], 1.0)
        print(f"Generating {image_id} / 03_trained_ink", flush=True)
        result = pipe(
            prompt=prompt, lora_prompt_add_on=STYLE,
            lora_guidance_scale=4.0, lora_name="style_weights",
            **common_arguments(),
        ).images[0]
        result.save(output_dir / "03_trained_ink" / f"{image_id}.png")

    metadata["status"] = "complete"
    save_metadata()
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, help="New run folder; never overwrite an existing run.")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub")))
    parser.add_argument("--lora-path", default="example_loras/dog_ink_style_simple/pytorch_lora_weights.safetensors")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--vae", default="madebyollin/sdxl-vae-fp16-fix")
    parser.add_argument("--seed", type=int, default=1234123)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=5.0)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--layout-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print settings without loading models or creating outputs")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.height, args.width, args.steps, args.tile_size) <= 0:
        parser.error("Dimensions, steps and tile size must be positive.")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.width % 8 or args.height % 8:
        parser.error("Image dimensions must be divisible by 8")
    if args.cfg <= 1 or args.cfg == 4.0:
        parser.error("CFG must be > 1 and different from 4 for the Style Guidance branch")
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    root = args.project_root.resolve()
    if args.layout_only and args.output_dir is None:
        parser.error("--layout-only requires --output-dir pointing to a completed run.")
    if not args.layout_only and not (root / "modules").is_dir():
        parser.error("Run from the PairCustomization root, or set --project-root.")
    output_dir = args.output_dir or root / "test_outputs" / "simple_ink" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = (root / output_dir).resolve()
    args.cache_dir = (root / args.cache_dir).resolve()
    if args.dry_run:
        print(json.dumps(dict(prompts=PROMPTS, style=STYLE, groups=GROUPS,
                             model=args.model, vae=args.vae, lora_path=str((root / args.lora_path).resolve()),
                             seed=args.seed, steps=args.steps, cfg=args.cfg, style_guidance=4.0,
                             adapter_scale=1.0, size=[args.width,args.height], precision="float16",
                             output_dir=str(output_dir)), ensure_ascii=False, indent=2))
        return
    if not args.layout_only:
        print(f"Output folder: {output_dir}", flush=True)
        try:
            run_generation(args, root, output_dir)
        except BaseException as error:
            metadata_path = output_dir / "run_config.json"
            if metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata.update(status="failed", error=str(error))
                metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            raise
    build_layout(output_dir, args.tile_size)


if __name__ == "__main__":
    main()
