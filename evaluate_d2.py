"""D2: ordinary LoRA vs Style Guidance; two prompts, one seed, 12 images.

python evaluate_d2.py
python evaluate_d2.py --skip-dreamsim
python evaluate_d2.py --metrics-only --output-dir test_outputs/D2/RUN
python evaluate_d2.py --layout-only --output-dir test_outputs/D2/RUN

Compatible D1 or C1 results are reused automatically (four images). Ordinary
LoRA uses native SDXL; Style Guidance uses this project's custom pipeline.
"""

import argparse
import csv
from datetime import datetime
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
SEED = 1234123
PROMPTS = [("D2-1_dog", "A photo of a dog"), ("D2-2_horse", "A photo of a horse")]
GROUPS = [
    ("01_base_sdxl", "Base SDXL", None),
    ("02_ordinary_lora_0p5", "LoRA | scale 0.5", 0.5),
    ("03_ordinary_lora_1p0", "LoRA | scale 1.0", 1.0),
    ("04_style_guidance_2", "Style Guidance 2", 2.0),
    ("05_style_guidance_4", "Style Guidance 4", 4.0),
    ("06_style_guidance_6", "Style Guidance 6", 6.0),
]


def resolve(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_grid(output, prompts, indices, tile):
    margin, gap, header, label_height = 24, 16, 135, 65
    width = margin * 2 + len(indices) * tile + (len(indices) - 1) * gap
    height = header + len(prompts) * (label_height + tile + gap) + margin
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 12), "D2 | Ordinary LoRA vs Style Guidance", font=font(28), fill="#12385e")
    draw.text((margin, 52), "B1 trained weights | seed 1234123 | 50 steps | CFG 5 | 1024 x 1024 | FP16", font=font(18), fill="#555555")
    for column, index in enumerate(indices):
        draw.text((margin + column * (tile + gap), 95), GROUPS[index][1], font=font(22), fill="#12385e")
    for row, item in enumerate(prompts):
        y = header + row * (label_height + tile + gap)
        draw.text((margin, y + 12), item["id"] + " | " + item["prompt"], font=font(22), fill="#12385e")
        for column, index in enumerate(indices):
            path = output / GROUPS[index][0] / (item["id"] + ".png")
            if not path.is_file():
                raise FileNotFoundError(f"Missing image: {path}")
            with Image.open(path) as original:
                img = ImageOps.contain(original.convert("RGB"), (tile, tile))
            x, top = margin + column * (tile + gap), y + label_height
            draw.rectangle((x, top, x + tile - 1, top + tile - 1), fill="#eeeeee")
            sheet.paste(img, (x + (tile - img.width) // 2, top + (tile - img.height) // 2))
    return sheet


def build_layout(output, tile):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    target = output / "07_comparisons"
    target.mkdir(exist_ok=True)
    rows = meta["prompts"]
    draw_grid(output, rows, list(range(6)), tile).save(target / "D2_all_comparison.png")
    draw_grid(output, rows, [0, 3, 4, 5], tile).save(target / "D2_style_strength_comparison.png")
    for item in rows:
        draw_grid(output, [item], list(range(6)), tile).save(target / (item["id"] + "_comparison.png"))
    print(f"Comparison sheets: {target}", flush=True)


def choose_source(root, explicit, weight, versions):
    candidates = [resolve(root, explicit)] if explicit else [
        file.parent for kind in ["D1", "C"] for file in sorted((root / "test_outputs" / kind).glob("*/run_config.json"), reverse=True)]
    for folder in candidates:
        try:
            meta = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
            for key, value in dict(status="complete", model=MODEL, vae=VAE, seed=SEED, steps=50, precision="float16").items():
                if meta.get(key) != value:
                    raise ValueError(f"{key} differs")
            for name in ["torch", "diffusers", "transformers", "peft"]:
                if meta.get("versions", {}).get(name) != versions[name]:
                    raise ValueError(f"{name} version differs")
            files = {}
            if "C1" in meta.get("experiments", {}):
                if meta.get("size") != [1024, 1024] or meta.get("settings", {}).get("text_cfg") != 5.0 or meta.get("settings", {}).get("style_guidance") != 4.0:
                    raise ValueError("C1 sampling settings differ")
                recorded_weight = meta["weights"]["B1"]
                scheduler = meta["schedulers"]["A1"]
                scheduler_name, scheduler_config = scheduler["name"], scheduler["config"]
                noise = folder / "00_shared/initial_noise/A1.pt"
                for key, prompt in PROMPTS:
                    row = next(row for row in meta["experiments"]["C1"] if row["prompt"] == prompt)
                    files[key] = [folder / row["cells"][0]["file"], folder / row["cells"][3]["file"]]
            else:
                if any(meta.get(key) != value for key, value in dict(cfg=5.0, style_guidance=4.0, adapter_scale=1.0, width=1024, height=1024).items()):
                    raise ValueError("D1 sampling settings differ")
                recorded_weight = meta["weights"]["full_B1"]
                scheduler_name, scheduler_config = meta["scheduler_class"], meta["scheduler_config"]
                noise = folder / "initial_latents.pt"
                for key, prompt in PROMPTS:
                    entry = next(row for row in meta["prompts"] if row["prompt"] == prompt)
                    files[key] = [folder / "01_base_sdxl" / (entry["id"] + ".png"),
                                  folder / "03_full_B1" / (entry["id"] + ".png")]
            if resolve(root, recorded_weight) != weight:
                raise ValueError("Source uses a different B1 weight path")
            if not noise.is_file() or not all(path.is_file() for pair in files.values() for path in pair):
                raise ValueError("Source is missing saved noise or one of the four required images")
            print(f"Reusing four D1/C1 outputs from {folder}", flush=True)
            return dict(folder=folder, meta=meta, files=files, noise=noise,
                        scheduler_name=scheduler_name, scheduler_config=scheduler_config)
        except (OSError, ValueError, KeyError, StopIteration, IndexError) as error:
            if explicit:
                raise ValueError(f"Cannot reuse selected run {folder}: {error}") from error
            print(f"Skipping incompatible source {folder}: {error}", flush=True)
    return None


def generate(args, root, output):
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = args.cache_dir
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    import diffusers
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from modules import StableDiffusionXLPipelineLoraGuidance
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Start the server in GPU mode.")
    weight = resolve(root, args.weight)
    if not weight.is_file():
        raise FileNotFoundError(f"Missing B1 style weight: {weight}")
    versions = {name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]}
    source = choose_source(root, args.reuse_dir, weight, versions)
    output.mkdir(parents=True, exist_ok=False)
    for folder, _, _ in GROUPS:
        (output / folder).mkdir()
    meta = dict(status="running", model=MODEL, vae=VAE, seed=SEED, steps=50, cfg=5.0,
                style="in digital art style", width=1024, height=1024, precision="float16",
                weight=str(weight), weight_sha256=file_hash(weight), versions=versions,
                prompts=[dict(id=key, prompt=prompt) for key, prompt in PROMPTS],
                variants=[dict(folder=folder, title=title, value=value,
                               adapter_scale=value if index in [1, 2] else 1.0 if index > 2 else None,
                               style_guidance=value if index > 2 else None)
                          for index, (folder, title, value) in enumerate(GROUPS)],
                noise="One saved CPU-generated tensor cloned for every call; reuse imports the source noise and scheduler.",
                reused=4 if source else 0, generated=0, dreamsim_status="not_run",
                reuse_source=str(source["folder"]) if source else None,
                reuse_settings=source["meta"] if source else None)
    def save():
        write_json(output / "run_config.json", meta)
    if source:
        for key, pair in source["files"].items():
            for index, path in zip([0, 4], pair):
                shutil.copy2(path, output / GROUPS[index][0] / (key + ".png"))
    save()
    options = dict(cache_dir=args.cache_dir, torch_dtype=torch.float16)
    def load(cls):
        vae = AutoencoderKL.from_pretrained(VAE, **options)
        return cls.from_pretrained(MODEL, vae=vae, **options).to("cuda")
    pipe = load(StableDiffusionXLPipeline)
    if source:
        pipe.scheduler = getattr(diffusers, source["scheduler_name"]).from_config(source["scheduler_config"])
    scheduler_class, scheduler_config = type(pipe.scheduler), dict(pipe.scheduler.config)
    meta.update(scheduler_class=scheduler_class.__name__, scheduler_config=scheduler_config)
    shape = (1, pipe.unet.config.in_channels, 1024 // pipe.vae_scale_factor, 1024 // pipe.vae_scale_factor)
    noise = (torch.load(source["noise"], map_location="cpu", weights_only=True) if source else
             torch.randn(shape, generator=torch.Generator("cpu").manual_seed(SEED), dtype=torch.float16))
    if tuple(noise.shape) != shape or noise.dtype != torch.float16:
        raise ValueError("Saved noise shape or precision does not match D2")
    torch.save(noise, output / "initial_latents.pt")
    def common():
        torch.manual_seed(SEED)
        return dict(height=1024, width=1024, num_inference_steps=50, guidance_scale=5.0,
                    latents=noise.clone().to("cuda"))
    for key, prompt in PROMPTS:
        if not (output / GROUPS[0][0] / (key + ".png")).is_file():
            print(f"Generating {key} / base", flush=True)
            with torch.inference_mode():
                image = pipe(prompt=prompt, **common()).images[0]
            image.save(output / GROUPS[0][0] / (key + ".png"))
            meta["generated"] += 1
    # Native pipeline: complete prompt + ordinary CFG. No custom style arguments.
    pipe.load_lora_weights(str(weight), adapter_name="style_weights")
    for folder, _, scale in GROUPS[1:3]:
        for key, prompt in PROMPTS:
            print(f"Generating {key} / ordinary LoRA {scale}", flush=True)
            pipe.set_adapters(["style_weights"], scale)
            with torch.inference_mode():
                image = pipe(prompt=prompt + " in digital art style", **common()).images[0]
            image.save(output / folder / (key + ".png"))
            meta["generated"] += 1
            save()
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    pipe = load(StableDiffusionXLPipelineLoraGuidance)
    pipe.scheduler = scheduler_class.from_config(scheduler_config)
    pipe.load_lora_weights(str(weight), adapter_name="style_weights")
    for folder, _, strength in GROUPS[3:]:
        for key, prompt in PROMPTS:
            target = output / folder / (key + ".png")
            if target.is_file():
                continue
            print(f"Generating {key} / Style Guidance {strength}", flush=True)
            pipe.set_adapters(["style_weights"], 1.0)
            with torch.inference_mode():
                image = pipe(prompt=prompt, lora_prompt_add_on="in digital art style",
                             lora_guidance_scale=strength, lora_name="style_weights", **common()).images[0]
            image.save(target)
            meta["generated"] += 1
            save()
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    meta["status"] = "complete"
    save()
    print(f"D2 images complete: generated {meta['generated']}, reused {meta['reused']}")


def score(args, output):
    import torch
    try:
        from dreamsim import dreamsim
    except ImportError as error:
        raise RuntimeError("Images are preserved. Install DreamSim with: python -m pip install dreamsim; then run --metrics-only --output-dir THIS_RUN. Or generate with --skip-dreamsim.") from error
    meta_file = output / "run_config.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("status") != "complete":
        raise ValueError("Generate the complete D2 image set before computing distances.")
    paths = [output / folder / (item["id"] + ".png") for folder, _, _ in GROUPS for item in meta["prompts"]]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    device = args.dreamsim_device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DreamSim CUDA unavailable; use --dreamsim-device cpu")
    target = output / "08_dreamsim"
    target.mkdir(exist_ok=True)
    meta["dreamsim_status"] = "running"
    write_json(meta_file, meta)
    model, preprocess = dreamsim(pretrained=True, device=device, cache_dir=args.dreamsim_cache,
                                dreamsim_type="ensemble", normalize_embeds=True, use_patch_model=False)
    model.eval()
    pairs = []
    with torch.inference_mode():
        for item in meta["prompts"]:
            reference = output / GROUPS[0][0] / (item["id"] + ".png")
            with Image.open(reference) as image:
                reference_tensor = preprocess(image.convert("RGB")).to(device)
            for folder, title, _ in GROUPS[1:]:
                result = output / folder / (item["id"] + ".png")
                with Image.open(result) as image:
                    tensor = preprocess(image.convert("RGB")).to(device)
                distance = float(model(tensor, reference_tensor).item())
                if not math.isfinite(distance):
                    raise ValueError(f"Nonfinite DreamSim distance: {result}")
                pairs.append(dict(experiment="D2", content_id=item["id"], prompt=item["prompt"],
                                  seed=SEED, setting=folder, label=title,
                                  reference=str(reference), result=str(result),
                                  reference_sha256=file_hash(reference), result_sha256=file_hash(result),
                                  content_distance=distance))
    summary = []
    for folder, title, _ in GROUPS[1:]:
        values = [row["content_distance"] for row in pairs if row["setting"] == folder]
        if len(values) != 2:
            raise ValueError("Each setting must have exactly two content distances")
        summary.append(dict(setting=folder, label=title, dog=values[0], horse=values[1], mean=sum(values) / 2))
    for filename, rows in [("distances_per_image.csv", pairs), ("distances_summary.csv", summary)]:
        with (target / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    # Static table for slides; the original full-precision numbers remain in CSV/JSON.
    table = Image.new("RGB", (1140, 335), "white")
    draw = ImageDraw.Draw(table)
    draw.text((24, 12), "D2 | DreamSim distance to corresponding base image", font=font(25), fill="#12385e")
    xs = [24, 550, 730, 910]
    for x, title in zip(xs, ["Setting", "Dog", "Horse", "Mean"]):
        draw.text((x, 63), title, font=font(22), fill="#12385e")
    for index, row in enumerate(summary):
        for x, text in zip(xs, [row["label"], f"{row['dog']:.4f}", f"{row['horse']:.4f}", f"{row['mean']:.4f}"]):
            draw.text((x, 100 + index * 35), text, font=font(21), fill="#222222")
    draw.text((24, 295), "Lower = perceptually closer to base; not a style-quality score. Two contents, one seed.", font=font(18), fill="#555555")
    table.save(target / "D2_content_distances.png")
    weights = []
    cache = Path(args.dreamsim_cache)
    for path in sorted(cache.rglob("*")):
        if path.is_file() and path.suffix.lower() in [".pth", ".tar", ".bin", ".safetensors", ".json", ".yaml"]:
            weights.append(dict(path=str(path.relative_to(cache)), bytes=path.stat().st_size, sha256=file_hash(path)))
    metric_versions = {}
    for package in ["dreamsim", "torch", "torchvision", "peft", "timm", "open-clip-torch", "clip"]:
        try:
            metric_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            metric_versions[package] = "not installed under this distribution name"
    config = dict(model_type="ensemble", pretrained=True, normalize_embeds=True, use_patch_model=False,
                  package_version=importlib.metadata.version("dreamsim"), device=device,
                  dependency_versions=metric_versions,
                  preprocessing="RGB, then the unmodified preprocess returned by official dreamsim()",
                  preprocess_repr=repr(preprocess), cache_dir=str(cache), cached_weight_files=weights,
                  note="Content-reference perceptual distance includes style and content changes; not a pure structure metric or target-style score.")
    write_json(target / "dreamsim_results.json", dict(config=config, pairs=pairs, summary=summary))
    meta["dreamsim_status"] = "complete"
    meta["dreamsim_config"] = config
    write_json(meta_file, meta)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Ten DreamSim distances and five paired means saved: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir")
    parser.add_argument("--weight", default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    parser.add_argument("--reuse-dir", help="Explicit completed D1 or C run; auto-discover if omitted")
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--dreamsim-cache", default="/root/autodl-tmp/model-cache/dreamsim")
    parser.add_argument("--dreamsim-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--tile-size", type=int, default=512)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--metrics-only", action="store_true")
    modes.add_argument("--layout-only", action="store_true")
    parser.add_argument("--skip-dreamsim", action="store_true")
    args = parser.parse_args()
    if args.tile_size < 384:
        parser.error("--tile-size must be at least 384")
    if (args.metrics_only or args.layout_only) and not args.output_dir:
        parser.error("--metrics-only/--layout-only requires --output-dir")
    if args.metrics_only and args.skip_dreamsim:
        parser.error("--metrics-only and --skip-dreamsim conflict")
    root = args.project_root.resolve()
    output = resolve(root, args.output_dir) if args.output_dir else root / "test_outputs/D2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.cache_dir = str(resolve(root, args.cache_dir))
    args.dreamsim_cache = str(resolve(root, args.dreamsim_cache))
    if not args.metrics_only and not args.layout_only:
        generate(args, root, output)
    if not args.metrics_only:
        build_layout(output, args.tile_size)
    if not args.layout_only and not args.skip_dreamsim:
        score(args, output)
    print(f"Finished: {output}")


if __name__ == "__main__":
    main()
