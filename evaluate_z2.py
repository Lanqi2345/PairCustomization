"""Z2: base SDXL / B1 Ours / visual Concept Sliders / DreamBooth LoRA.

python evaluate_z2.py --precheck
python evaluate_z2.py --skip-dreamsim
python evaluate_z2.py --metrics-only --output-dir test_outputs/Z2/RUN
Requires evaluate_d2.py (shared file/hash/font helpers), plus the official Sliders
repository used for training. No existing source files are edited.
"""

import argparse
import csv
from datetime import datetime
import gc
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageOps
from evaluate_d2 import file_hash, font, resolve, write_json

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
SEED = 1234123
PROMPTS = [("Z2-1_dog", "A photo of a dog"), ("Z2-2_cat", "A photo of a cat")]
GROUPS = [("01_base_sdxl", "Base SDXL"), ("02_ours_B1", "Ours (B1)"),
          ("03_concept_sliders", "Visual Sliders"), ("04_db_lora", "DB LoRA")]


def reuse_c1(root, explicit, weight, versions):
    candidates = [resolve(root, explicit)] if explicit else [p.parent for p in sorted(
        (root / "test_outputs/C").glob("*/run_config.json"), reverse=True)]
    for folder in candidates:
        try:
            meta = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
            for key, value in dict(status="complete", model=MODEL, vae=VAE, seed=SEED, steps=50,
                                   precision="float16", size=[1024, 1024]).items():
                if meta.get(key) != value:
                    raise ValueError(f"{key} differs")
            if meta["settings"]["text_cfg"] != 5 or meta["settings"]["style_guidance"] != 4:
                raise ValueError("C1 guidance differs")
            if resolve(root, meta["weights"]["B1"]) != weight:
                raise ValueError("C1 B1 weight path differs")
            if any(meta["versions"].get(name) != versions[name] for name in ["torch", "diffusers", "transformers", "peft"]):
                raise ValueError("Generation package versions differ")
            images = {}
            for key, prompt in PROMPTS:
                row = next(x for x in meta["experiments"]["C1"] if x["prompt"] == prompt)
                images[key] = [folder / row["cells"][index]["file"] for index in [0, 3]]
            noise = folder / "00_shared/initial_noise/A1.pt"
            if not noise.is_file() or not all(p.is_file() for pair in images.values() for p in pair):
                raise ValueError("Missing required images or saved noise")
            return dict(folder=folder, meta=meta, images=images, noise=noise, scheduler=meta["schedulers"]["A1"])
        except (OSError, KeyError, ValueError, StopIteration, IndexError) as error:
            if explicit:
                raise ValueError(f"Cannot reuse selected C1 run {folder}: {error}") from error
            print(f"Skipping incompatible C1 run: {folder}: {error}", flush=True)
    return None


def build_layout(output, tile):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    rows = meta["prompts"]
    margin, gap, header, row_label = 24, 16, 140, 60
    panel = tile + gap
    width = margin * 2 + panel + 4 * tile + 3 * gap
    height = header + len(rows) * (row_label + tile + gap) + margin
    # Ensure sufficient space for a two-image training-pair panel, also in precheck.
    height = max(height, 2 * tile + header + 150)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 12), "Z2 | Single-pair method comparison", font=font(28), fill="#12385e")
    draw.text((margin, 53), "Seed 1234123 | 50 steps | CFG 5 | 1024 x 1024 | FP16 | shared initial noise", font=font(18), fill="#555555")
    draw.text((margin, 105), "Training pair (B1)", font=font(23), fill="#12385e")
    pair_size = int(tile * 0.80)
    for index, (filename, label) in enumerate([("content.png", "Content image"), ("styled.png", "Styled image")]):
        top = header + 55 + index * (pair_size + 110)
        draw.text((margin, top - 33), label, font=font(21), fill="#12385e")
        with Image.open(output / "00_training_pair" / filename) as original:
            pair = ImageOps.contain(original.convert("RGB"), (pair_size, pair_size))
        sheet.paste(pair, (margin + (tile - pair.width) // 2, top + (pair_size - pair.height) // 2))
        if index == 0:
            x, y = margin + tile // 2, top + pair_size + 15
            draw.line((x, y, x, y + 35), fill="#12385e", width=4)
            draw.polygon([(x - 9, y + 27), (x + 9, y + 27), (x, y + 40)], fill="#12385e")
    for col, (_, label) in enumerate(GROUPS):
        draw.text((margin + panel + col * (tile + gap), 105), label, font=font(23), fill="#12385e")
    target = output / "05_comparisons"
    target.mkdir(exist_ok=True)
    for row, item in enumerate(rows):
        y = header + row * (row_label + tile + gap)
        draw.text((margin + panel, y + 9), item["prompt"], font=font(23), fill="#12385e")
        for col, (folder, _) in enumerate(GROUPS):
            path = output / folder / (item["id"] + ".png")
            if not path.is_file():
                raise FileNotFoundError(path)
            with Image.open(path) as original:
                img = ImageOps.contain(original.convert("RGB"), (tile, tile))
            left, top = margin + panel + col * (tile + gap), y + row_label
            draw.rectangle((left, top, left + tile - 1, top + tile - 1), fill="#eeeeee")
            sheet.paste(img, (left + (tile - img.width) // 2, top + (tile - img.height) // 2))
        strip = Image.new("RGB", (width - panel, header + row_label + tile + margin), "white")
        strip_draw = ImageDraw.Draw(strip)
        strip_draw.text((margin, 12), "Z2 | Single-pair method comparison", font=font(28), fill="#12385e")
        strip_draw.text((margin, 53), "Seed 1234123 | 50 steps | CFG 5 | 1024 x 1024 | FP16", font=font(18), fill="#555555")
        for column, (_, label) in enumerate(GROUPS):
            strip_draw.text((margin + column * (tile + gap), 105), label, font=font(23), fill="#12385e")
        strip.paste(sheet.crop((margin + panel, y, width, y + row_label + tile)), (margin, header))
        strip.save(target / (item["id"] + "_comparison.png"))
    sheet.save(target / "Z2_training_pair_and_methods.png")
    print(f"Z2 comparison sheets: {target}", flush=True)


def generate(args, root, output):
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = args.cache_dir
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    import diffusers
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from safetensors.torch import load_file
    from modules import StableDiffusionXLPipelineLoraGuidance
    if not torch.cuda.is_available():
        raise RuntimeError("Start the server in GPU mode.")
    weights = {key: resolve(root, getattr(args, key + "_weight")) for key in ["ours", "sliders", "db"]}
    for path in weights.values():
        if not path.is_file():
            raise FileNotFoundError(f"Train both baselines first; missing: {path}")
    training = {}
    for key in ["sliders", "db"]:
        training[key] = json.loads((weights[key].parent / "Z2_training_config.json").read_text(encoding="utf-8"))
        record = training[key]
        if record.get("status") != "complete" or record.get("method") != key or record.get("model") != MODEL or record.get("vae") != VAE:
            raise ValueError(f"{key} baseline training manifest is incomplete or incompatible")
        if record.get("weight_sha256") != file_hash(weights[key]):
            raise ValueError(f"{key} weight differs from its training manifest")
    slider_source = resolve(root, args.sliders_repo) / "trainscripts/imagesliders/lora.py"
    if not slider_source.is_file() or file_hash(slider_source) != training["sliders"]["slider_lora_sha256"]:
        raise ValueError("Use the same official Sliders lora.py as during baseline training")
    versions = {name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]}
    source = None if args.precheck else reuse_c1(root, args.c1_dir, weights["ours"], versions)
    prompts = [("precheck_fox", "A photo of a fox")] if args.precheck else PROMPTS
    output.mkdir(parents=True, exist_ok=False)
    for folder in ["00_training_pair"] + [folder for folder, _ in GROUPS]:
        (output / folder).mkdir()
    for key, relative in [("content", "real/dog.png"), ("styled", "styled/dog.png")]:
        path = root / "data/dog_digital_art_style" / relative
        # Check both baselines were actually trained on this exact pair.
        if any(record["input_hashes"][key] != file_hash(path) for record in training.values()):
            raise ValueError("Training pair changed since baseline training")
        with Image.open(path) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(output / "00_training_pair" / (key + ".png"))
    meta = dict(status="running", model=MODEL, vae=VAE, seed=SEED, steps=50, cfg=5.0,
                size=[1024, 1024], precision="float16", precheck=args.precheck,
                prompts=[dict(id=key, prompt=prompt) for key, prompt in prompts],
                weights={key: str(val) for key, val in weights.items()}, training=training, versions=versions,
                settings=dict(ours_guidance=4.0, ours_adapter_scale=1.0, sliders_scale=args.sliders_scale,
                              sliders_prompt="content only", db_scale=args.db_scale, db_prompt="content + in digital art style"),
                reuse_source=str(source["folder"]) if source else None, reused=4 if source else 0, generated=0)
    def save():
        write_json(output / "run_config.json", meta)
    if source:
        meta["reuse_settings"] = source["meta"]
        for key, pair in source["images"].items():
            for group, path in zip(GROUPS[:2], pair):
                shutil.copy2(path, output / group[0] / (key + ".png"))
    save()
    options = dict(cache_dir=args.cache_dir, torch_dtype=torch.float16)
    def load(cls):
        vae = AutoencoderKL.from_pretrained(VAE, **options)
        return cls.from_pretrained(MODEL, vae=vae, **options).to("cuda")
    pipe = load(StableDiffusionXLPipeline)
    if source:
        pipe.scheduler = getattr(diffusers, source["scheduler"]["name"]).from_config(source["scheduler"]["config"])
    scheduler_class, scheduler_config = type(pipe.scheduler), dict(pipe.scheduler.config)
    meta.update(scheduler_class=scheduler_class.__name__, scheduler_config=scheduler_config)
    shape = (1, pipe.unet.config.in_channels, 1024 // pipe.vae_scale_factor, 1024 // pipe.vae_scale_factor)
    noise = (torch.load(source["noise"], map_location="cpu", weights_only=True) if source else
             torch.randn(shape, generator=torch.Generator("cpu").manual_seed(SEED), dtype=torch.float16))
    if tuple(noise.shape) != shape or noise.dtype != torch.float16:
        raise ValueError("Incompatible source initial noise")
    torch.save(noise, output / "initial_latents.pt")
    def common():
        torch.manual_seed(SEED)
        return dict(height=1024, width=1024, num_inference_steps=50, guidance_scale=5.0,
                    latents=noise.clone().to("cuda"))
    for key, prompt in prompts:
        if not (output / GROUPS[0][0] / (key + ".png")).is_file():
            with torch.inference_mode():
                image = pipe(prompt=prompt, **common()).images[0]
            image.save(output / GROUPS[0][0] / (key + ".png"))
            meta["generated"] += 1
    # Native DreamBooth LoRA. Do not put the subject identifier 'sbu' in test prompts.
    pipe.load_lora_weights(str(weights["db"]), adapter_name="db_weights")
    for key, prompt in prompts:
        pipe.set_adapters(["db_weights"], args.db_scale)
        with torch.inference_mode():
            image = pipe(prompt=prompt + " in digital art style", **common()).images[0]
        image.save(output / GROUPS[3][0] / (key + ".png"))
        meta["generated"] += 1
        save()
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    if not source:
        pipe = load(StableDiffusionXLPipelineLoraGuidance)
        pipe.scheduler = scheduler_class.from_config(scheduler_config)
        pipe.load_lora_weights(str(weights["ours"]), adapter_name="style_weights")
        for key, prompt in prompts:
            pipe.set_adapters(["style_weights"], 1.0)
            with torch.inference_mode():
                image = pipe(prompt=prompt, lora_prompt_add_on="in digital art style", lora_guidance_scale=4.0,
                             lora_name="style_weights", **common()).images[0]
            image.save(output / GROUPS[1][0] / (key + ".png"))
            meta["generated"] += 1
            save()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    # Official Sliders forward hooks and state_dict format, NOT Diffusers load_lora_weights.
    pipe = load(StableDiffusionXLPipeline)
    pipe.scheduler = scheduler_class.from_config(scheduler_config)
    spec = importlib.util.spec_from_file_location("_z2_sliders_lora", slider_source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    record = training["sliders"]
    network = module.LoRANetwork(pipe.unet, rank=record["sliders_rank"], alpha=record["sliders_alpha"],
                                 multiplier=1.0, train_method=record["sliders_training_method"])
    network.load_state_dict(load_file(str(weights["sliders"])), strict=True)
    network.to(device="cuda", dtype=torch.float16).eval()
    network.set_lora_slider(args.sliders_scale)
    for key, prompt in prompts:
        with torch.inference_mode(), network:
            image = pipe(prompt=prompt, **common()).images[0]
        image.save(output / GROUPS[2][0] / (key + ".png"))
        meta["generated"] += 1
        save()
    del network, pipe
    gc.collect()
    torch.cuda.empty_cache()
    meta["status"] = "complete"
    save()
    print(f"Z2 generated {meta['generated']}, reused {meta['reused']}")


def score(args, output):
    import torch
    from dreamsim import dreamsim
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    if meta.get("precheck") or meta.get("status") != "complete":
        raise ValueError("Metrics require the completed two-content formal Z2 run")
    target = output / "06_dreamsim"
    target.mkdir(exist_ok=True)
    device = args.dreamsim_device
    model, preprocess = dreamsim(pretrained=True, device=device, cache_dir=args.dreamsim_cache,
                                dreamsim_type="ensemble", normalize_embeds=True, use_patch_model=False)
    model.eval()
    pairs = []
    with torch.inference_mode():
        for item in meta["prompts"]:
            reference = output / GROUPS[0][0] / (item["id"] + ".png")
            with Image.open(reference) as image:
                ref = preprocess(image.convert("RGB")).to(device)
            for folder, label in GROUPS[1:]:
                result = output / folder / (item["id"] + ".png")
                with Image.open(result) as image:
                    value = float(model(preprocess(image.convert("RGB")).to(device), ref).item())
                if not math.isfinite(value):
                    raise ValueError("Nonfinite DreamSim output")
                pairs.append(dict(content=item["id"], prompt=item["prompt"], seed=SEED, method=label,
                                  reference=str(reference), result=str(result), reference_sha256=file_hash(reference),
                                  result_sha256=file_hash(result), content_distance=value))
    summary = []
    for _, label in GROUPS[1:]:
        values = [item["content_distance"] for item in pairs if item["method"] == label]
        if len(values) != 2:
            raise ValueError("Expected two content distances per method")
        summary.append(dict(method=label, dog=values[0], cat=values[1], mean=sum(values) / 2))
    for name, rows in [("distances_per_image.csv", pairs), ("distances_summary.csv", summary)]:
        with (target / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table = Image.new("RGB", (1100, 270), "white")
    draw = ImageDraw.Draw(table)
    draw.text((24, 12), "Z2 | DreamSim distance to corresponding base image", font=font(25), fill="#12385e")
    xs = [24, 440, 650, 860]
    for x, text in zip(xs, ["Method", "Dog", "Cat", "Mean"]):
        draw.text((x, 62), text, font=font(22), fill="#12385e")
    for index, row in enumerate(summary):
        for x, text in zip(xs, [row["method"], f"{row['dog']:.4f}", f"{row['cat']:.4f}", f"{row['mean']:.4f}"]):
            draw.text((x, 104 + index * 36), text, font=font(22), fill="#222222")
    draw.text((24, 230), "Lower = closer to base, not better style. Two contents and one seed only.", font=font(18), fill="#555555")
    table.save(target / "Z2_content_distances.png")
    config = dict(type="ensemble", pretrained=True, normalize_embeds=True, use_patch_model=False,
                  official_preprocessing="RGB followed by official dreamsim preprocess", device=device,
                  package_version=importlib.metadata.version("dreamsim"), cache_dir=args.dreamsim_cache,
                  weight_files=[dict(path=str(path.relative_to(Path(args.dreamsim_cache))), sha256=file_hash(path))
                                for path in sorted(Path(args.dreamsim_cache).rglob("*")) if path.is_file()
                                and path.suffix.lower() in [".pth", ".tar", ".bin", ".safetensors", ".json"]])
    write_json(target / "dreamsim_results.json", dict(config=config, pairs=pairs, summary=summary))
    meta["dreamsim"] = config
    write_json(output / "run_config.json", meta)
    print(f"Six paired content distances saved: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir")
    parser.add_argument("--ours-weight", default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    parser.add_argument("--sliders-weight", default="example_loras/Z2_sliders/sliders.safetensors")
    parser.add_argument("--db-weight", default="example_loras/Z2_db_lora/pytorch_lora_weights.safetensors")
    parser.add_argument("--sliders-repo", default="external/sliders")
    parser.add_argument("--c1-dir")
    parser.add_argument("--sliders-scale", type=float, default=1.0)
    parser.add_argument("--db-scale", type=float, default=1.0)
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--dreamsim-cache", default="/root/autodl-tmp/model-cache/dreamsim")
    parser.add_argument("--dreamsim-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--precheck", action="store_true", help="Fox only, four methods; no metrics or reuse")
    parser.add_argument("--tile-size", type=int, default=512)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--layout-only", action="store_true")
    modes.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--skip-dreamsim", action="store_true")
    args = parser.parse_args()
    if args.tile_size < 384 or not all(math.isfinite(x) for x in [args.sliders_scale, args.db_scale]):
        parser.error("Use tile size >=384 and finite scale values")
    if (args.layout_only or args.metrics_only) and not args.output_dir:
        parser.error("Existing-result modes require --output-dir")
    if args.metrics_only and (args.skip_dreamsim or args.precheck):
        parser.error("--metrics-only conflicts with --skip-dreamsim/--precheck")
    root = args.project_root.resolve()
    output = resolve(root, args.output_dir) if args.output_dir else root / "test_outputs" / ("Z2_precheck" if args.precheck else "Z2") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.cache_dir, args.dreamsim_cache = str(resolve(root, args.cache_dir)), str(resolve(root, args.dreamsim_cache))
    if not args.layout_only and not args.metrics_only:
        generate(args, root, output)
    if not args.metrics_only:
        build_layout(output, args.tile_size)
    if not args.precheck and not args.layout_only and not args.skip_dreamsim:
        score(args, output)
    print(f"Finished: {output}")


if __name__ == "__main__":
    main()
