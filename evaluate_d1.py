"""D1: dog/horse/school x base / no cross-orthogonality / full B1.

python evaluate_d1.py
python evaluate_d1.py --layout-only --output-dir test_outputs/D1/RUN
One inference seed, 1234123; nine generated images. Original files are untouched.
"""

import argparse
from datetime import datetime
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
SEED = 1234123
PROMPTS = [("D1-1_dog", "A photo of a dog"), ("D1-2_horse", "A photo of a horse"),
           ("D1-3_school", "A photo of a school")]
GROUPS = [("01_base_sdxl", "Base SDXL"), ("02_no_cross_orthogonal", "No cross-orthogonality"),
          ("03_full_B1", "Full method (B1)")]


def font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_layout(output, tile):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    margin, gap, header, row_heading = 24, 16, 130, 70
    width = margin * 2 + tile * 3 + gap * 2
    height = header + len(meta["prompts"]) * (row_heading + tile + gap) + margin
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 12), "D1 | Content/style cross-orthogonality ablation", font=font(28), fill="#12385e")
    draw.text((margin, 52), "Seed 1234123 | 50 steps | CFG 5 | style 4 | 1024 x 1024 | FP16", font=font(18), fill="#555555")
    for col, (_, title) in enumerate(GROUPS):
        draw.text((margin + col * (tile + gap), 90), title, font=font(21), fill="#12385e")
    target = output / "04_comparisons"
    target.mkdir(exist_ok=True)
    for row, item in enumerate(meta["prompts"]):
        y = header + row * (row_heading + tile + gap)
        draw.text((margin, y + 15), f"{item['id']} | {item['prompt']}", font=font(22), fill="#12385e")
        for col, (folder, _) in enumerate(GROUPS):
            path = output / folder / (item["id"] + ".png")
            if not path.is_file():
                raise FileNotFoundError(f"Missing result: {path}")
            with Image.open(path) as original:
                image = ImageOps.contain(original.convert("RGB"), (tile, tile))
            left, top = margin + col * (tile + gap), y + row_heading
            draw.rectangle((left, top, left + tile - 1, top + tile - 1), fill="#eeeeee")
            sheet.paste(image, (left + (tile - image.width) // 2, top + (tile - image.height) // 2))
        strip = Image.new("RGB", (width, header + row_heading + tile + margin), "white")
        strip.paste(sheet.crop((0, 0, width, header)), (0, 0))
        strip.paste(sheet.crop((0, y, width, y + row_heading + tile)), (0, header))
        strip.save(target / (item["id"] + "_comparison.png"))
    sheet.save(target / "D1_all_comparison.png")
    print(f"Comparison sheets: {target}")


def generate(args, root, output):
    cache = args.cache_dir
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = cache
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from modules import StableDiffusionXLPipelineLoraGuidance

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Start the server in GPU mode.")
    weights = []
    for value in [args.ablation_weight, args.full_weight]:
        path = Path(value).expanduser()
        path = (root / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing style weight: {path}")
        weights.append(path)
    if weights[0] == weights[1]:
        raise ValueError("D1 ablation and B1 must be different weight files.")
    audit_file = weights[0].parent / "D1_orthogonality_audit.json"
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    if audit.get("mode") != "independent_frozen_subspaces" or audit.get("optimizer", {}).get("down_matrices_in_optimizer") != 0:
        raise ValueError("Missing or invalid D1 training audit. Train with train_d1.py first.")
    training = json.loads((weights[0].parent / "D1_training_config.json").read_text(encoding="utf-8"))
    if training.get("status") != "complete":
        raise ValueError("D1 training has not completed successfully.")
    output.mkdir(parents=True, exist_ok=False)
    for folder, _ in GROUPS:
        (output / folder).mkdir()
    meta = dict(status="running", seed=SEED, steps=50, cfg=5.0, style_guidance=4.0,
                style="in digital art style", adapter_scale=1.0, model=MODEL, vae=VAE,
                width=1024, height=1024, precision="float16",
                prompts=[dict(id=key, prompt=prompt) for key, prompt in PROMPTS],
                weights=dict(ablation=str(weights[0]), full_B1=str(weights[1])),
                ablation_audit=audit, ablation_training=training,
                versions={name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]},
                noise="One saved CPU-generated initial noise tensor, cloned independently for all nine calls.")

    def save():
        (output / "run_config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    options = dict(cache_dir=cache, torch_dtype=torch.float16)

    def load(cls):
        vae = AutoencoderKL.from_pretrained(VAE, **options)
        return cls.from_pretrained(MODEL, vae=vae, **options).to("cuda")

    pipe = load(StableDiffusionXLPipeline)
    scheduler_type, scheduler_config = type(pipe.scheduler), dict(pipe.scheduler.config)
    meta.update(scheduler_class=scheduler_type.__name__, scheduler_config=scheduler_config)
    shape = (1, pipe.unet.config.in_channels, 1024 // pipe.vae_scale_factor, 1024 // pipe.vae_scale_factor)
    noise = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(SEED), dtype=torch.float16)
    torch.save(noise, output / "initial_latents.pt")
    save()

    def common():
        torch.manual_seed(SEED)
        return dict(height=1024, width=1024, num_inference_steps=50, guidance_scale=5.0,
                    latents=noise.clone().to("cuda"))

    for key, prompt in PROMPTS:
        print(f"Generating {key} / base", flush=True)
        with torch.inference_mode():
            image = pipe(prompt=prompt, **common()).images[0]
        image.save(output / GROUPS[0][0] / (key + ".png"))
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    for (folder, _), weight in zip(GROUPS[1:], weights):
        pipe = load(StableDiffusionXLPipelineLoraGuidance)
        pipe.scheduler = scheduler_type.from_config(scheduler_config)
        pipe.load_lora_weights(str(weight), adapter_name="style_weights")
        for key, prompt in PROMPTS:
            pipe.set_adapters(["style_weights"], 1.0)
            print(f"Generating {key} / {folder}", flush=True)
            with torch.inference_mode():
                image = pipe(prompt=prompt, lora_prompt_add_on="in digital art style",
                             lora_guidance_scale=4.0, lora_name="style_weights", **common()).images[0]
            image.save(output / folder / (key + ".png"))
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    meta["status"] = "complete"
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--ablation-weight", default="example_loras/D1_no_cross_orthogonal/pytorch_lora_weights.safetensors")
    parser.add_argument("--full-weight", default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args()
    if args.tile_size < 384:
        parser.error("--tile-size must be at least 384")
    if args.layout_only and not args.output_dir:
        parser.error("--layout-only requires --output-dir")
    root = args.project_root.resolve()
    output = args.output_dir or root / "test_outputs" / "D1" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    if not args.layout_only:
        generate(args, root, output)
    build_layout(output, args.tile_size)


if __name__ == "__main__":
    main()
