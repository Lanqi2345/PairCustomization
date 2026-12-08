"""A3 real-image editing using the official PairCustomization/ReNoise workflow.

Upload to the PairCustomization repository root. Run with --custom-only for
the four photos in data/realimage; omit that flag to include official examples.
No changes to modules/ or evaluation_scripts/ are required.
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


CASES = [
    dict(id="A3-1_official_man", source="official",
         path="data/man_painting_style/real/image.png",
         prompt="A professional headshot of a man", styles=["digital_art"]),
    dict(id="A3-2_official_dog", source="official",
         path="data/dog_digital_art_style/real/dog.png",
         prompt="A photo of a dog outside", styles=["painting"]),
    dict(id="A3-3_dog", source="custom", path="data/realimage/dog.jpg",
         prompt="A photo of a golden retriever puppy with its head tilted",
         styles=["digital_art", "painting"]),
    dict(id="A3-4_cat", source="custom", path="data/realimage/cat.jpg",
         prompt="A photo of a tabby cat sitting on a paved path outdoors",
         styles=["digital_art", "painting"]),
    dict(id="A3-5_scenery", source="custom", path="data/realimage/scenery.jpg",
         prompt="A photo of snow-capped mountains, a pine forest and a grassy meadow with white yurts and grazing horses",
         styles=["digital_art", "painting"]),
    dict(id="A3-6_man", source="custom", path="data/realimage/man.jpg",
         prompt="A portrait photo of a man wearing dark clothing against a gray background",
         styles=["digital_art", "painting"]),
]
STYLES = {
    "digital_art": dict(prompt="in digital art style", scale=4.0, start=1000,
                        folder="04_digital_art"),
    "painting": dict(prompt="in painting style", scale=6.0, start=600,
                     folder="05_painting"),
}
SEED, STEPS, CFG = 7865, 50, 5.0
SIZE = 1024
MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"


def font(size):
    for name in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
                 "C:/Windows/Fonts/arial.ttf"]:
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def wrap(draw, text, selected_font, width):
    lines, current = [], ""
    for word in text.split():
        candidate = (current + " " + word).strip()
        if current and draw.textlength(candidate, font=selected_font) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    return lines + [current]


def draw_sheet(rows, tile_size):
    # Each row: case metadata plus three paths (None = intentionally not tested).
    margin, gap, header = 24, 16, 140
    width = margin * 2 + tile_size * 3 + gap * 2
    title_font, small_font = font(26), font(18)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    labels = [wrap(measure, item["id"] + " | " + item["prompt"],
                   small_font, width - margin * 2) for item, _ in rows]
    row_heights = [len(lines) * 24 + 20 + tile_size + gap for lines in labels]
    canvas = Image.new("RGB", (width, header + sum(row_heights) + margin), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 12), "A3 | Real-image style editing", font=title_font, fill="#12385e")
    draw.text((margin, 49), "Seed 7865 | DDIM | 50 inversion / 50 edit steps | CFG 5 | FP16 editing",
              font=small_font, fill="#555555")
    for col, title in enumerate(["Input to inversion", "Digital art | 4 / 1000", "Painting | 6 / 600"]):
        draw.text((margin + col * (tile_size + gap), 92), title,
                  font=small_font, fill="#12385e")
    y = header
    for (_, paths), lines, row_height in zip(rows, labels, row_heights):
        for i, line in enumerate(lines):
            draw.text((margin, y + i * 24), line, font=small_font, fill="#12385e")
        top = y + len(lines) * 24 + 12
        for col, path in enumerate(paths):
            left = margin + col * (tile_size + gap)
            draw.rectangle((left, top, left + tile_size - 1, top + tile_size - 1), fill="#eeeeee")
            if path is None:
                draw.text((left + 20, top + 30), "Not tested in this case", font=small_font, fill="#666666")
                continue
            if not path.is_file():
                raise FileNotFoundError(f"Missing result: {path}")
            with Image.open(path) as img:
                tile = ImageOps.contain(img.convert("RGB"), (tile_size, tile_size))
            canvas.paste(tile, (left + (tile_size - tile.width) // 2,
                                top + (tile_size - tile.height) // 2))
        y += row_height
    return canvas


def build_layout(output, tile_size):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    target = output / "06_comparisons"
    target.mkdir(exist_ok=True)
    rows, custom_rows = [], []
    for case in meta["cases"]:
        paths = [output / "02_inputs" / (case["id"] + ".png")]
        for style, settings in STYLES.items():
            paths.append(output / settings["folder"] / (case["id"] + ".png")
                         if style in case["styles"] else None)
        row = (case, paths)
        rows.append(row)
        if case["source"] == "custom":
            custom_rows.append(row)
        draw_sheet([row], tile_size).save(target / (case["id"] + "_comparison.png"))
    draw_sheet(rows, tile_size).save(target / "A3_all_comparison.png")
    if custom_rows:
        draw_sheet(custom_rows, tile_size).save(target / "A3_custom_four_comparison.png")
    print(f"Comparison sheets: {target}", flush=True)


def resolve(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def prepare_image(path, mode):
    with Image.open(path) as original:
        img = ImageOps.exif_transpose(original).convert("RGB")
        original_size = img.size
        if mode == "resize":
            img = img.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        else:
            img = ImageOps.fit(img, (SIZE, SIZE), Image.Resampling.LANCZOS)
        return img, original_size


def generate(args, root, output):
    # Set cache before importing Hugging Face modules; ReNoise's own loader also uses it.
    cache = resolve(root, args.cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache)
    sys.path.insert(0, str(root))
    os.chdir(root)  # Official modules use imports relative to the repository root.
    import torch
    import numpy as np
    from diffusers import AutoencoderKL, DDIMScheduler
    from modules import (ReNoiseGetPipes, ReNoiseRunConfig, ReNoiseinvert,
                         StableDiffusionXLImg2ImgPipelineLoraGuidance)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Start the server in GPU mode first.")
    cases = [dict(item) for item in CASES if not args.custom_only or item["source"] == "custom"]
    if args.cases:
        requested = set(args.cases)
        available = {item["id"] for item in cases}
        if requested - available:
            raise ValueError(f"Unavailable case IDs: {sorted(requested - available)}")
        cases = [item for item in cases if item["id"] in requested]
    needed = {style for item in cases for style in item["styles"]}
    weights = {"digital_art": resolve(root, args.art_lora),
               "painting": resolve(root, args.painting_lora)}
    for path in [resolve(root, item["path"]) for item in cases] + [weights[s] for s in needed]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input/weight: {path}")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ["01_originals", "02_inputs", "03_inversion_latents",
                   "04_digital_art", "05_painting", "06_comparisons"]:
        (output / folder).mkdir()
    versions = {}
    for package in ["torch", "diffusers", "transformers", "peft", "Pillow"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    meta = dict(model=MODEL, vae=VAE, seed=SEED, steps=STEPS, cfg=CFG,
                scheduler="DDIM", edit_precision="float16", size=[SIZE, SIZE],
                preprocessing=args.resize_mode, styles=STYLES,
                renoise=dict(num_renoise_steps=1, inversion_max_step=1,
                             perform_noise_correction=False),
                cases=cases, weights={key: str(val) for key, val in weights.items()},
                cache_dir=str(cache), versions=versions, status="preparing")

    def save_meta(status):
        meta["status"] = status
        (output / "run_config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def reset_seed():
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

    for item in cases:
        path = resolve(root, item["path"])
        img, original_size = prepare_image(path, args.resize_mode)
        shutil.copy2(path, output / "01_originals" / (item["id"] + path.suffix.lower()))
        img.save(output / "02_inputs" / (item["id"] + ".png"))
        item["original_size"] = list(original_size)
        item["absolute_source"] = str(path)
    save_meta("inverting")

    # Same factory and RunConfig as evaluation_scripts/evaluate_real_image.py.
    reset_seed()
    inversion, unused_inference = ReNoiseGetPipes("SDXL", "DDIM", device="cuda")
    del unused_inference
    gc.collect()
    torch.cuda.empty_cache()
    config = ReNoiseRunConfig(model_type="SDXL", num_inference_steps=STEPS,
                             num_inversion_steps=STEPS, num_renoise_steps=1,
                             scheduler_type="DDIM", perform_noise_correction=False,
                             inversion_max_step=1, seed=SEED)
    for item in cases:
        print(f"Inverting {item['id']}: {item['prompt']}", flush=True)
        reset_seed()
        with Image.open(output / "02_inputs" / (item["id"] + ".png")) as image:
            result = ReNoiseinvert(image.convert("RGB"), item["prompt"], config,
                                   pipe_inversion=inversion, pipe_inference=None,
                                   do_reconstruction=False, edit_cfg=CFG)
        latent = result[1].detach().cpu().clone()
        torch.save(latent, output / "03_inversion_latents" / (item["id"] + ".pt"))
        item["latent_shape"] = list(latent.shape)
        del result, latent
        save_meta("inverting")
    del inversion
    gc.collect()
    torch.cuda.empty_cache()

    # Load a fresh editing pipeline per style, so the other LoRA cannot remain active.
    for style, settings in STYLES.items():
        if style not in needed:
            continue
        save_meta("editing_" + style)
        vae = AutoencoderKL.from_pretrained(VAE, cache_dir=str(cache), subfolder=None)
        pipe = StableDiffusionXLImg2ImgPipelineLoraGuidance.from_pretrained(
            MODEL, vae=vae, cache_dir=str(cache))
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.to(device="cuda", dtype=torch.float16)
        pipe.load_lora_weights(str(weights[style]), adapter_name="style_weights")
        pipe.set_adapters(["style_weights"], 1)
        meta.setdefault("editing_scheduler_configs", {})[style] = dict(pipe.scheduler.config)
        for item in cases:
            if style not in item["styles"]:
                continue
            print(f"Editing {item['id']} / {style}", flush=True)
            latent = torch.load(output / "03_inversion_latents" / (item["id"] + ".pt"),
                                map_location="cpu", weights_only=True)
            reset_seed()
            with torch.inference_mode():
                image = pipe(prompt=item["prompt"], negative_prompt=item["prompt"],
                             lora_prompt_add_on=settings["prompt"], num_inference_steps=STEPS,
                             strength=1.0, guidance_scale=CFG, denoising_start=0.0,
                             lora_guidance_scale=settings["scale"], start_LoRA_step=settings["start"],
                             lora_name="style_weights",
                             image=latent.clone().to(device="cuda", dtype=torch.float16)).images[0]
            image.save(output / settings["folder"] / (item["id"] + ".png"))
            del image, latent
        del pipe, vae
        gc.collect()
        torch.cuda.empty_cache()
    save_meta("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--output-dir", help="New run directory; existing directory only with --layout-only")
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--art-lora", default="example_loras/lora-dog-digital-art-style.safetensors")
    parser.add_argument("--painting-lora", default="example_loras/lora-man-painting-style.safetensors")
    parser.add_argument("--custom-only", action="store_true", help="Only the four photos in data/realimage")
    parser.add_argument("--cases", nargs="+", help="Optional exact IDs, e.g. A3-4_cat A3-6_man")
    parser.add_argument("--resize-mode", choices=["resize", "center-crop"], default="resize",
                        help="resize keeps all content but changes aspect ratio; center-crop cuts edges")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--layout-only", action="store_true", help="Rebuild sheets without loading models")
    args = parser.parse_args()
    if args.tile_size < 384:
        parser.error("--tile-size must be at least 384 for readable labels")
    if args.layout_only and not args.output_dir:
        parser.error("--layout-only requires --output-dir")
    root = Path(args.project_root).expanduser().resolve()
    output = resolve(root, args.output_dir) if args.output_dir else root / "test_outputs" / "A3" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.layout_only:
        generate(args, root, output)
    build_layout(output, args.tile_size)
    print(f"Finished: {output}")


if __name__ == "__main__":
    main()
