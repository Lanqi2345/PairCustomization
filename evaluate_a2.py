"""A2 official multi-adapter evaluation, plus monkey/school and comparison sheets.

Place this file in the PairCustomization root and run: python evaluate_a2.py
Rebuild layouts only: python evaluate_a2.py --layout-only --output-dir RUN_FOLDER
"""

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps


PROMPTS = [
    ("A2-1_dog", "A photo of a dog"),
    ("A2-2_cat", "A photo of a cat"),
    ("A2-3_monkey", "A photo of a monkey"),
    ("A2-4_school", "A photo of a school"),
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
    draw.text((margin, 12), "A2 | Multi-style comparison", font=title_font, fill="#12385e")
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
        layout_dir / "A2_all_comparison.png")
    # Also match the user's previous figure: subjects across, styles down.
    transposed_rows = [
        (title, [output_dir / folder / f"{item['id']}.png" for item in meta["prompts"]])
        for folder, title in GROUPS
    ]
    draw_grid([item["prompt"] for item in meta["prompts"]], transposed_rows,
              caption, tile_size).save(layout_dir / "A2_styles_by_rows.png")
    print(f"Comparison sheets saved: {layout_dir}", flush=True)


def generate(args, root, output_dir):
    import torch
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

    save_meta()
    options = {"cache_dir": str(args.cache_dir), "torch_dtype": torch.float16}
    vae = AutoencoderKL.from_pretrained(args.vae, subfolder=None, **options)
    pipe = StableDiffusionXLPipelineLoraGuidance.from_pretrained(
        args.model, vae=vae, **options).to(device="cuda", dtype=torch.float16)
    pipe.load_lora_weights(str(weights[0]), adapter_name=ART_NAME)
    pipe.load_lora_weights(str(weights[1]), adapter_name=PAINT_NAME)
    meta["scheduler_class"] = type(pipe.scheduler).__name__
    meta["scheduler_config"] = dict(pipe.scheduler.config)
    if args.height % pipe.vae_scale_factor or args.width % pipe.vae_scale_factor:
        raise ValueError("Image dimensions must be divisible by the VAE scale factor.")
    initial_latents = torch.randn(
        (1, pipe.unet.config.in_channels,
         args.height // pipe.vae_scale_factor, args.width // pipe.vae_scale_factor),
        generator=torch.Generator("cpu").manual_seed(args.seed), dtype=torch.float16)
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
    for image_id, prompt in PROMPTS:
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
    args = parser.parse_args()
    if min(args.height, args.width, args.steps, args.tile_size) <= 0:
        parser.error("Dimensions, steps and tile size must be positive.")
    if args.layout_only and args.output_dir is None:
        parser.error("--layout-only requires --output-dir pointing to existing results.")
    root = args.project_root.resolve()
    if not args.layout_only and not (root / "modules").is_dir():
        parser.error("Run from the PairCustomization root, or pass --project-root.")
    output_dir = (args.output_dir or root / "test_outputs" / "A2" /
                  datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if not args.layout_only:
        print(f"Output folder: {output_dir}", flush=True)
        generate(args, root, output_dir)
    build_layout(output_dir, args.tile_size)


if __name__ == "__main__":
    main()
