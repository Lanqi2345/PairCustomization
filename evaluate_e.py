"""E: real-image reconstruction, style strength and start timestep.

python evaluate_e.py --dry-run
python evaluate_e.py --skip-dreamsim
python evaluate_e.py --metrics-only --output-dir test_outputs/E/RUN
python evaluate_e.py --layout-only --output-dir test_outputs/E/RUN

Uses the existing official modules without editing them. Each photo is inverted
once; all seven settings start from independent copies of that same latent.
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
import random
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
STYLE = "in digital art style"
SEED, STEPS, CFG, SIZE = 7865, 50, 5.0, 1024
CASES = [
    dict(id="E1_man", path="data/realimage/man.jpg",
         prompt="A portrait photo of a man wearing dark clothing against a gray background"),
    dict(id="E2_scenery", path="data/realimage/scenery.jpg",
         prompt="A photo of snow-capped mountains, a pine forest and a grassy meadow with white yurts and grazing horses"),
]
SETTINGS = [
    dict(id="E-0", folder="04_E0_strength0_start1000", scale=0.0, start=1000),
    dict(id="E-a", folder="05_Ea_strength2_start1000", scale=2.0, start=1000),
    dict(id="E-b", folder="06_Eb_strength4_start1000", scale=4.0, start=1000),
    dict(id="E-c", folder="07_Ec_strength6_start1000", scale=6.0, start=1000),
    dict(id="E-d", folder="08_Ed_strength4_start800", scale=4.0, start=800),
    dict(id="E-e", folder="09_Ee_strength4_start600", scale=4.0, start=600),
    dict(id="E-f", folder="10_Ef_strength6_start600", scale=6.0, start=600),
]


def resolve(root, value):
    return (root / Path(value).expanduser()).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def versions(names):
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed under this distribution name"
    return result


def font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
                 "C:/Windows/Fonts/arial.ttf"]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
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


def draw_grid(output, meta, cases, setting_ids, title, tile):
    settings = {item["id"]: item for item in meta["settings"]}
    columns = [("Input to inversion", "02_inputs")]
    for key in setting_ids:
        item = settings[key]
        columns.append((f"{key} | strength {item['scale']:g} / start {item['start']}", item["folder"]))
    margin, gap, header = 24, 16, 150
    width = 2 * margin + len(columns) * tile + (len(columns) - 1) * gap
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    labels = [wrap(measure, item["id"] + " | " + item["prompt"], font(20), width - 2 * margin) for item in cases]
    heights = [len(lines) * 25 + 16 + tile + gap for lines in labels]
    canvas = Image.new("RGB", (width, header + sum(heights) + margin), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 12), title, font=font(28), fill="#12385e")
    draw.text((margin, 52), f"B1 digital art | seed {meta['seed']} | DDIM | 50 inversion / 50 edit steps | CFG 5 | FP16",
              font=font(18), fill="#555555")
    for column, (label, _) in enumerate(columns):
        for index, line in enumerate(wrap(draw, label, font(21), tile)):
            draw.text((margin + column * (tile + gap), 88 + index * 25), line, font=font(21), fill="#12385e")
    y = header
    for case, lines, height in zip(cases, labels, heights):
        for index, line in enumerate(lines):
            draw.text((margin, y + index * 25), line, font=font(20), fill="#12385e")
        top = y + len(lines) * 25 + 12
        for column, (_, folder) in enumerate(columns):
            path = output / folder / (case["id"] + ".png")
            with Image.open(path) as image:
                tile_image = ImageOps.contain(image.convert("RGB"), (tile, tile))
            left = margin + column * (tile + gap)
            draw.rectangle((left, top, left + tile - 1, top + tile - 1), fill="#eeeeee")
            canvas.paste(tile_image, (left + (tile - tile_image.width) // 2, top + (tile - tile_image.height) // 2))
        y += height
    return canvas


def build_layout(output, tile):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    target = output / "11_comparisons"
    target.mkdir(exist_ok=True)
    groups = [
        ("strength", ["E-0", "E-a", "E-b", "E-c"], "E | Reconstruction and style strength"),
        ("start_timestep", ["E-b", "E-d", "E-e", "E-f"], "E | Style start timestep"),
    ]
    for name, ids, title in groups:
        draw_grid(output, meta, meta["cases"], ids, title, tile).save(target / f"E_{name}_all.png")
        for case in meta["cases"]:
            draw_grid(output, meta, [case], ids, title, tile).save(target / f"{case['id']}_{name}.png")
    print(f"Comparison sheets: {target}", flush=True)


def generate(args, root, output):
    weight = resolve(root, args.lora_path)
    for path in [weight] + [resolve(root, item["path"]) for item in CASES]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input or B1 style weight: {path}")
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = str(args.cache_dir)
    sys.path.insert(0, str(root))
    os.chdir(root)
    import torch
    import numpy as np
    from diffusers import AutoencoderKL, DDIMScheduler
    from modules import (ReNoiseGetPipes, ReNoiseRunConfig, ReNoiseinvert,
                         StableDiffusionXLImg2ImgPipelineLoraGuidance)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; start the server in GPU mode")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ["01_originals", "02_inputs", "03_inversion_latents"] + [item["folder"] for item in SETTINGS]:
        (output / folder).mkdir()
    meta = dict(experiment="E", status="preparing", model=MODEL, vae=VAE, seed=SEED,
                inversion_steps=STEPS, steps=STEPS, cfg=CFG, size=[SIZE, SIZE], precision="float16",
                resize_mode=args.resize_mode, style=STYLE, adapter_scale=1.0,
                lora_path=str(weight), lora_sha256=file_hash(weight), cache_dir=str(args.cache_dir),
                gpu=torch.cuda.get_device_name(0),
                cases=[dict(item) for item in CASES], settings=[dict(item) for item in SETTINGS],
                renoise=dict(guidance_scale=0.0, num_renoise_steps=1, inversion_max_step=1,
                             perform_noise_correction=False),
                negative_prompt="Same as each content prompt", strength=1.0, denoising_start=0.0,
                versions=versions(["torch", "diffusers", "transformers", "peft", "Pillow"]),
                inverted=0, generated=0, dreamsim_status="not_run",
                zero_strength="Same style prompt and adapter name; style residual multiplied by 0.0")
    record = output / "run_config.json"

    def save(status=None):
        if status:
            meta["status"] = status
        write_json(record, meta)

    def seed():
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    save()
    for case in meta["cases"]:
        source = resolve(root, case["path"])
        shutil.copy2(source, output / "01_originals" / (case["id"] + source.suffix.lower()))
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            case["original_size"] = list(image.size)
            if args.resize_mode == "resize":
                image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
            else:
                image = ImageOps.fit(image, (SIZE, SIZE), Image.Resampling.LANCZOS)
            image.save(output / "02_inputs" / (case["id"] + ".png"))
        case["input_sha256"] = file_hash(output / "02_inputs" / (case["id"] + ".png"))
    save("inverting")
    seed()
    inversion, unused = ReNoiseGetPipes("SDXL", "DDIM", device="cuda")
    del unused
    free()
    meta["inversion_scheduler_class"] = type(inversion.scheduler).__name__
    meta["inversion_scheduler_config"] = dict(inversion.scheduler.config)
    config = ReNoiseRunConfig(model_type="SDXL", scheduler_type="DDIM", seed=SEED,
                             guidance_scale=0.0, num_inference_steps=STEPS, num_inversion_steps=STEPS,
                             num_renoise_steps=1, inversion_max_step=1, perform_noise_correction=False)
    for case in meta["cases"]:
        seed()
        print(f"Inverting once: {case['id']}", flush=True)
        with Image.open(output / "02_inputs" / (case["id"] + ".png")) as image:
            result = ReNoiseinvert(image.convert("RGB"), case["prompt"], config,
                                   pipe_inversion=inversion, pipe_inference=None,
                                   do_reconstruction=False, edit_cfg=CFG)
        latent = result[1].detach().cpu().clone()
        if not torch.isfinite(latent).all():
            raise ValueError(f"Nonfinite inversion latent: {case['id']}")
        torch.save(latent, output / "03_inversion_latents" / (case["id"] + ".pt"))
        case["latent_shape"] = list(latent.shape)
        meta["inverted"] += 1
        del result, latent
        save()
    del inversion
    free()
    save("editing")
    # Match the existing C B1 editing pipeline and its DDIM conversion.
    vae = AutoencoderKL.from_pretrained(VAE, cache_dir=str(args.cache_dir), torch_dtype=torch.float16)
    pipe = StableDiffusionXLImg2ImgPipelineLoraGuidance.from_pretrained(
        MODEL, vae=vae, cache_dir=str(args.cache_dir), torch_dtype=torch.float16).to("cuda")
    scheduler_config = dict(DDIMScheduler.from_config(pipe.scheduler.config).config)
    meta["editing_scheduler_class"] = "DDIMScheduler"
    meta["editing_scheduler_config"] = scheduler_config
    pipe.load_lora_weights(str(weight), adapter_name="style_weights")
    save()
    for case in meta["cases"]:
        latent_path = output / "03_inversion_latents" / (case["id"] + ".pt")
        latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        for setting in meta["settings"]:
            print(f"Editing {case['id']} / {setting['id']}: strength={setting['scale']}, start={setting['start']}", flush=True)
            seed()
            # Independent scheduler and latent copies prevent state carry-over.
            pipe.scheduler = DDIMScheduler.from_config(scheduler_config)
            pipe.set_adapters(["style_weights"], 1.0)
            with torch.inference_mode():
                image = pipe(prompt=case["prompt"], negative_prompt=case["prompt"],
                             lora_prompt_add_on=STYLE, lora_name="style_weights",
                             lora_guidance_scale=setting["scale"], start_LoRA_step=setting["start"],
                             num_inference_steps=STEPS, guidance_scale=CFG, strength=1.0, denoising_start=0.0,
                             image=latent.clone().to(device="cuda", dtype=torch.float16)).images[0]
            image.save(output / setting["folder"] / (case["id"] + ".png"))
            meta["generated"] += 1
            save()
        del latent
    if (meta["inverted"], meta["generated"]) != (2, 14):
        raise RuntimeError("Expected 2 inversions and 14 generated results")
    save("complete")
    del pipe, vae
    free()


def score(args, output):
    record = output / "run_config.json"
    meta = json.loads(record.read_text(encoding="utf-8"))
    if meta.get("status") != "complete":
        raise ValueError("Generate all E images before computing distances")
    target = output / "12_dreamsim"
    target.mkdir(exist_ok=True)
    meta["dreamsim_status"] = "running"
    write_json(record, meta)
    try:
        import torch
        try:
            from dreamsim import dreamsim
        except ImportError as error:
            raise RuntimeError("Images are preserved. Install DreamSim with python -m pip install dreamsim; then run --metrics-only --output-dir THIS_RUN. Use --skip-dreamsim for images only.") from error
        if args.dreamsim_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --dreamsim-device cpu")
        model, preprocess = dreamsim(pretrained=True, device=args.dreamsim_device,
                                    cache_dir=str(args.dreamsim_cache), dreamsim_type="ensemble",
                                    normalize_embeds=True, use_patch_model=False)
        model.eval()
        pairs = []
        with torch.inference_mode():
            for case in meta["cases"]:
                reference = output / "02_inputs" / (case["id"] + ".png")
                with Image.open(reference) as image:
                    reference_tensor = preprocess(image.convert("RGB")).to(args.dreamsim_device)
                for setting in meta["settings"]:
                    result = output / setting["folder"] / (case["id"] + ".png")
                    with Image.open(result) as image:
                        tensor = preprocess(image.convert("RGB")).to(args.dreamsim_device)
                    distance = float(model(tensor, reference_tensor).item())
                    if not math.isfinite(distance):
                        raise ValueError(f"Nonfinite distance: {result}")
                    pairs.append(dict(experiment="E", content_id=case["id"], prompt=case["prompt"],
                                      seed=meta["seed"], setting=setting["id"],
                                      style_strength=setting["scale"], start_timestep=setting["start"],
                                      reference=str(reference), result=str(result),
                                      reference_sha256=file_hash(reference), result_sha256=file_hash(result),
                                      content_distance=distance))
        if len(pairs) != 14:
            raise ValueError("Expected exactly 14 paired distances")
        summary = []
        for setting in meta["settings"]:
            row = dict(setting=setting["id"], style_strength=setting["scale"], start_timestep=setting["start"])
            for case in meta["cases"]:
                row[case["id"]] = next(item["content_distance"] for item in pairs
                                      if item["setting"] == setting["id"] and item["content_id"] == case["id"])
            summary.append(row)
        for name, rows in [("distances_per_image.csv", pairs), ("distances_summary.csv", summary)]:
            with (target / name).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        cached = []
        for path in sorted(Path(args.dreamsim_cache).rglob("*")):
            if path.is_file() and path.suffix.lower() in [".pth", ".tar", ".bin", ".safetensors", ".json", ".yaml"]:
                cached.append(dict(path=str(path.relative_to(args.dreamsim_cache)), bytes=path.stat().st_size, sha256=file_hash(path)))
        config = dict(model_type="ensemble", pretrained=True, normalize_embeds=True, use_patch_model=False,
                      device=args.dreamsim_device,
                      preprocessing="RGB, then the unmodified preprocess returned by official dreamsim()",
                      preprocess_repr=repr(preprocess), cache_dir=str(args.dreamsim_cache), cached_weight_files=cached,
                      dependency_versions=versions(["dreamsim", "torch", "torchvision", "peft", "timm", "open-clip-torch", "clip"]),
                      note="Same model settings as D2. Distances include style and content changes. No mean across the two photos and no subtraction of reconstruction distance.")
        write_json(target / "dreamsim_results.json", dict(config=config, pairs=pairs, summary=summary))
        draw_distance_table(target, summary)
        meta.update(dreamsim_status="complete", dreamsim_config=config)
        meta.pop("dreamsim_error", None)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except BaseException as error:
        meta.update(dreamsim_status="failed", dreamsim_error=str(error))
        raise
    finally:
        write_json(record, meta)
    print(f"14 DreamSim distances: {target}", flush=True)


def draw_distance_table(target, rows):
    image = Image.new("RGB", (1000, 440), "white")
    draw = ImageDraw.Draw(image)
    draw.text((24, 12), "E | DreamSim distance to input photo", font=font(27), fill="#12385e")
    xs = [24, 190, 380, 590, 780]
    for x, text in zip(xs, ["Setting", "Strength", "Start", "Man", "Scenery"]):
        draw.text((x, 65), text, font=font(22), fill="#12385e")
    for index, row in enumerate(rows):
        texts = [row["setting"], str(row["style_strength"]), str(row["start_timestep"]),
                 f"{row['E1_man']:.4f}", f"{row['E2_scenery']:.4f}"]
        for x, text in zip(xs, texts):
            draw.text((x, 105 + index * 35), text, font=font(22), fill="#222222")
    draw.text((24, 385), "Lower = perceptually closer to input; not a style-quality score.", font=font(18), fill="#555555")
    draw.text((24, 411), "Two photos, one seed. E-0 is reconstruction, not the original photo.", font=font(18), fill="#555555")
    image.save(target / "E_content_distances.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", help="New run folder; required for layout-only or metrics-only")
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--lora-path", default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    parser.add_argument("--resize-mode", choices=["resize", "center-crop"], default="resize")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--dreamsim-cache", default="/root/autodl-tmp/model-cache/dreamsim")
    parser.add_argument("--dreamsim-device", choices=["cuda", "cpu"], default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--layout-only", action="store_true")
    mode.add_argument("--metrics-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-dreamsim", action="store_true")
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.tile_size < 384:
        parser.error("Use positive CPU threads and tile size at least 384")
    if (args.layout_only or args.metrics_only) and not args.output_dir:
        parser.error("--layout-only and --metrics-only require --output-dir")
    if args.metrics_only and args.skip_dreamsim:
        parser.error("--metrics-only conflicts with --skip-dreamsim")
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    root = args.project_root.resolve()
    args.cache_dir = resolve(root, args.cache_dir)
    args.dreamsim_cache = resolve(root, args.dreamsim_cache)
    output = resolve(root, args.output_dir) if args.output_dir else (
        root / "test_outputs/E" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if args.dry_run:
        for case in CASES:
            with Image.open(resolve(root, case["path"])) as image:
                image.verify()
        write = dict(model=MODEL, vae=VAE, lora_path=str(resolve(root, args.lora_path)),
                     lora_exists=resolve(root, args.lora_path).is_file(), cases=CASES, settings=SETTINGS,
                     seed=SEED, steps=STEPS, cfg=CFG, size=[SIZE, SIZE], style=STYLE,
                     inversion_guidance=0.0, expected_inversions=2, expected_results=14,
                     expected_dreamsim_pairs=14, output_dir=str(output))
        print(json.dumps(write, ensure_ascii=False, indent=2))
        return
    if args.metrics_only:
        score(args, output)
        return
    if args.layout_only:
        build_layout(output, args.tile_size)
        return
    if output.exists():
        parser.error(f"Output already exists; choose a new --output-dir: {output}")
    print(f"E output folder: {output}", flush=True)
    try:
        generate(args, root, output)
    except BaseException as error:
        record = output / "run_config.json"
        if record.is_file():
            meta = json.loads(record.read_text(encoding="utf-8"))
            meta.update(status="failed", error=str(error))
            write_json(record, meta)
        raise
    build_layout(output, args.tile_size)
    if not args.skip_dreamsim:
        score(args, output)
    print(f"E complete: {output}", flush=True)


if __name__ == "__main__":
    main()
