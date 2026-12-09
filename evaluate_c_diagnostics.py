"""Four-image diagnosis of existing C results. No retraining or reinversion.

python evaluate_c_diagnostics.py --source-dir test_outputs/C/YOUR_RUN
python evaluate_c_diagnostics.py --dry-run
python evaluate_c_diagnostics.py --layout-only --output-dir test_outputs/C_diagnostics/YOUR_RUN

1. B3 female portrait: change only the style suffix to the training wording.
2. B2 cat and B3 female portrait: native SDXL text-only style baselines.
3. C7 male portrait: native img2img reconstruction, no LoRA, same saved inversion.
All source images and scripts remain untouched. GPU imports are delayed.
"""

import argparse
from datetime import datetime
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

ALIGNED_STYLE = "in traditional Chinese ink painting style"
COPY_NAMES = {
    "b2_base": "B2_cat_base.png", "b2_styled": "B2_cat_trained.png",
    "b3_base": "B3_woman_base.png", "b3_styled": "B3_woman_trained_old_prompt.png",
    "man_input": "C7_man_input.png", "man_styled": "C7_man_trained.png",
}


def resolve(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def recorded_path(root, value):
    """Relocate recorded server paths when a project has been copied elsewhere."""
    text = str(value).replace("\\", "/")
    marker = "PairCustomization/"
    if marker in text:
        return resolve(root, text.rsplit(marker, 1)[1])
    return resolve(root, value)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def load_source(root, explicit, aligned_style):
    candidates = [resolve(root, explicit)] if explicit else [file.parent for file in sorted(
        (root / "test_outputs/C").glob("*/run_config.json"), reverse=True)]
    for folder in candidates:
        try:
            meta = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
            if meta.get("status") != "complete":
                raise ValueError("C run is not complete")
            if meta.get("size") != [1024, 1024] or meta.get("precision") != "float16":
                raise ValueError("Expected the existing 1024x1024 FP16 C protocol")
            def row(exp, key):
                return next(item for item in meta["experiments"][exp] if item["id"] == key)
            cat, woman, man = row("C4", "cat"), row("C6", "woman"), row("C7", "A3-6_man")
            for entry, weight in [(cat, "B2"), (woman, "B3"), (man, "B3")]:
                if entry["cells"][1]["weight"] != weight:
                    raise ValueError("C result does not use the expected B2/B3 weight")
            old_style = meta["styles"]["B3"]["text"]
            if old_style.strip() == aligned_style.strip():
                raise ValueError("B3 wording already matches --aligned-style; select the original C run to compare it")
            paths = {}
            for prefix, entry in [("b2", cat), ("b3", woman)]:
                paths[prefix + "_base"] = folder / entry["cells"][0]["file"]
                paths[prefix + "_styled"] = folder / entry["cells"][1]["file"]
            paths["man_input"] = folder / man["cells"][0]["file"]
            paths["man_styled"] = folder / man["cells"][1]["file"]
            if not all(path.is_file() for path in paths.values()):
                raise ValueError("One of the six source images is missing")
            # These files may be absent in a PNG-only local copy; never substitute a
            # new inversion or a different noise tensor silently.
            required = dict(initial_noise=folder / "00_shared/initial_noise/A1.pt",
                            man_inversion=folder / "00_shared/inversion_latents/A3-6_man.pt",
                            b3_weight=recorded_path(root, meta["weights"]["B3"]))
            return dict(folder=folder, meta=meta, cat=cat, woman=woman, man=man,
                        old_style=old_style, paths=paths, required=required)
        except (OSError, KeyError, ValueError, StopIteration, IndexError) as error:
            if explicit:
                raise ValueError(f"Cannot use C source {folder}: {error}") from error
            print(f"Skipping C source {folder}: {error}", flush=True)
    raise FileNotFoundError("No suitable completed C run. Pass --source-dir pointing to the original C4/C6/C7 results.")


def comparison_plan(source, aligned_style):
    old, b2 = source["old_style"], source["meta"]["styles"]["B2"]["text"]
    def previous(key):
        return "01_existing_results/" + COPY_NAMES[key]
    return [
        dict(file="01_B3_prompt_alignment.png", title="B3 | Style wording alignment",
             caption=f"Only style wording changes: old = '{old}'; aligned = '{aligned_style}'.",
             columns=["Base SDXL", "B3 | old wording", "B3 | aligned wording"],
             rows=[dict(label=source["woman"]["prompt"], files=[previous("b3_base"), previous("b3_styled"),
                                                            "02_prompt_alignment/B3_woman_aligned.png"])]),
        dict(file="02_text_only_baselines.png", title="B2 / B3 | Text prior vs trained style",
             caption="Text-only uses the SAME style wording as the original C result, native CFG and no LoRA.",
             columns=["Base SDXL", "Text-only style | no LoRA", "Original C | trained LoRA"],
             rows=[dict(label=source["cat"]["prompt"] + " | " + b2,
                        files=[previous("b2_base"), "03_text_only_baselines/B2_cat_text_only.png", previous("b2_styled")]),
                   dict(label=source["woman"]["prompt"] + " | " + old,
                        files=[previous("b3_base"), "03_text_only_baselines/B3_woman_text_only.png", previous("b3_styled")])]),
        dict(file="03_man_reconstruction.png", title="C7 | Reconstruction before style editing",
             caption="Same saved inversion; native img2img has NO LoRA. Compare input -> reconstruction -> original C7 edit.",
             columns=["Actual inversion input", "No-style reconstruction", "Original C7 | B3 style"],
             rows=[dict(label=source["man"]["prompt"], files=[previous("man_input"),
                        "04_reconstruction/C7_man_no_style.png", previous("man_styled")])]),
    ]


def font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "C:/Windows/Fonts/arial.ttf"]:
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


def build_layout(output, tile):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    target = output / "06_comparisons"
    target.mkdir(exist_ok=True)
    for item in meta["comparisons"]:
        margin, gap = 24, 16
        width = 2 * margin + tile * 3 + gap * 2
        small, medium = font(18), font(22)
        measuring = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        captions = wrap(measuring, item["caption"], small, width - 2 * margin)
        header = 104 + len(captions) * 24
        labels = [wrap(measuring, row["label"], medium, width - 2 * margin) for row in item["rows"]]
        heights = [len(lines) * 28 + 20 + tile + gap for lines in labels]
        sheet = Image.new("RGB", (width, header + sum(heights) + margin), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((margin, 12), item["title"], font=font(28), fill="#12385e")
        for i, line in enumerate(captions):
            draw.text((margin, 52 + i * 24), line, font=small, fill="#555555")
        for col, title in enumerate(item["columns"]):
            draw.text((margin + col * (tile + gap), header - 36), title, font=medium, fill="#12385e")
        y = header
        for row, lines, height in zip(item["rows"], labels, heights):
            for i, line in enumerate(lines):
                draw.text((margin, y + i * 28), line, font=medium, fill="#12385e")
            for col, relative in enumerate(row["files"]):
                path = output / relative
                if not path.is_file():
                    raise FileNotFoundError(f"Missing comparison image: {path}")
                with Image.open(path) as original:
                    image = ImageOps.contain(original.convert("RGB"), (tile, tile))
                x, top = margin + col * (tile + gap), y + len(lines) * 28 + 12
                draw.rectangle((x, top, x + tile - 1, top + tile - 1), fill="#eeeeee")
                sheet.paste(image, (x + (tile - image.width) // 2, top + (tile - image.height) // 2))
            y += height
        sheet.save(target / item["file"])
    print(f"Three diagnostic comparison sheets: {target}", flush=True)


def generate(args, root, output, source):
    missing = [str(path) for path in source["required"].values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Run on the server with the original C .pt files and B3 weights. Missing:\n" + "\n".join(missing))
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = str(resolve(root, args.cache_dir))
    os.chdir(root)
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    import diffusers
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
    from modules import StableDiffusionXLPipelineLoraGuidance
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; start the GPU instance before inference")
    original = source["meta"]
    versions = {name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]}
    mismatch = {name: (original.get("versions", {}).get(name), versions[name])
                for name in ["torch", "diffusers", "transformers", "peft"]
                if original.get("versions", {}).get(name) != versions[name]}
    if mismatch:
        raise ValueError(f"Use the same inference environment as C. Source/current versions differ: {mismatch}")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory; source results are never overwritten: {output}")
    noise = torch.load(source["required"]["initial_noise"], map_location="cpu", weights_only=True)
    inversion = torch.load(source["required"]["man_inversion"], map_location="cpu", weights_only=True)
    if tuple(noise.shape) != (1, 4, 128, 128) or noise.dtype != torch.float16:
        raise ValueError("Saved C initial noise is not the expected 1024x1024 FP16 SDXL tensor")
    if inversion.ndim != 4 or tuple(inversion.shape) != (1, 4, 128, 128):
        raise ValueError(f"Unexpected C7 inversion shape: {inversion.shape}")
    output.mkdir(parents=True)
    for folder in ["01_existing_results", "02_prompt_alignment", "03_text_only_baselines",
                   "04_reconstruction", "05_starting_points", "06_comparisons"]:
        (output / folder).mkdir()
    for key, path in source["paths"].items():
        shutil.copy2(path, output / "01_existing_results" / COPY_NAMES[key])
    torch.save(noise, output / "05_starting_points/A1_initial_noise.pt")
    torch.save(inversion, output / "05_starting_points/C7_man_inversion.pt")
    meta = dict(status="running", source_dir=str(source["folder"]), source_config=original, versions=versions,
                old_b3_style=source["old_style"], aligned_b3_style=args.aligned_style,
                comparisons=comparison_plan(source, args.aligned_style), generated=0, reused_images=6,
                b3_weight=str(source["required"]["b3_weight"]), b3_weight_sha256=sha(source["required"]["b3_weight"]),
                input_hashes={key: sha(path) for key, path in source["required"].items()},
                interpretation=["Text-only controls use the original C style wording, including B3 without the final word style.",
                                "Only the B3 weighted portrait changes style wording; no claim that wording is the sole failure cause.",
                                "Native reconstruction loads no LoRA and starts from the saved C7 inversion; do not subtract errors numerically.",
                                "Current training shell wording is not a historical log of the actual B3 training command."])
    def save():
        write_json(output / "run_config.json", meta)
    def seed(value):
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)
    def free():
        gc.collect()
        torch.cuda.empty_cache()
    options = dict(cache_dir=os.environ["HF_HUB_CACHE"], torch_dtype=torch.float16)
    def load(cls, scheduler):
        vae = AutoencoderKL.from_pretrained(original["vae"], **options)
        pipe = cls.from_pretrained(original["model"], vae=vae, **options).to("cuda")
        pipe.scheduler = getattr(diffusers, scheduler["name"]).from_config(scheduler["config"])
        return pipe
    def t2i():
        seed(original["seed"])
        return dict(height=1024, width=1024, num_inference_steps=original["steps"],
                    guidance_scale=original["settings"]["text_cfg"], latents=noise.clone().to("cuda"))
    save()
    # Generate both pure-text controls BEFORE loading any adapter.
    pipe = load(StableDiffusionXLPipeline, original["schedulers"]["A1"])
    for entry, style, name in [
        (source["cat"], original["styles"]["B2"]["text"], "B2_cat_text_only.png"),
        (source["woman"], source["old_style"], "B3_woman_text_only.png"),
    ]:
        print(f"Text-only control: {entry['prompt']} {style}", flush=True)
        with torch.inference_mode():
            image = pipe(prompt=entry["prompt"] + " " + style, **t2i()).images[0]
        image.save(output / "03_text_only_baselines" / name)
        meta["generated"] += 1
        save()
    del pipe
    free()
    pipe = load(StableDiffusionXLPipelineLoraGuidance, original["schedulers"]["A1"])
    pipe.load_lora_weights(str(source["required"]["b3_weight"]), adapter_name="style_weights")
    pipe.set_adapters(["style_weights"], 1.0)
    print(f"Aligned B3 weighted portrait: {args.aligned_style}", flush=True)
    with torch.inference_mode():
        image = pipe(prompt=source["woman"]["prompt"], lora_prompt_add_on=args.aligned_style,
                     lora_guidance_scale=original["settings"]["style_guidance"],
                     lora_name="style_weights", **t2i()).images[0]
    image.save(output / "02_prompt_alignment/B3_woman_aligned.png")
    meta["generated"] += 1
    save()
    del pipe
    free()
    # Native pipeline deliberately avoids the custom pipeline's lora_name=None
    # length assertion. No adapter is ever loaded into this reconstruction pipe.
    pipe = load(StableDiffusionXLImg2ImgPipeline, original["schedulers"]["A3"])
    seed(original["inversion_seed"])
    prompt = source["man"]["prompt"]
    print("Reconstructing C7 man from its exact saved inversion, without LoRA", flush=True)
    with torch.inference_mode():
        image = pipe(prompt=prompt, negative_prompt=prompt,
                     num_inference_steps=original["steps"], guidance_scale=original["settings"]["edit_cfg"],
                     strength=original["settings"]["strength"], denoising_start=original["settings"]["denoising_start"],
                     image=inversion.clone().to(device="cuda", dtype=torch.float16)).images[0]
    image.save(output / "04_reconstruction/C7_man_no_style.png")
    meta["generated"] += 1
    meta["status"] = "complete"
    save()
    del pipe
    free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source-dir", help="Original completed C run; auto-select if omitted")
    parser.add_argument("--output-dir")
    parser.add_argument("--aligned-style", default=ALIGNED_STYLE)
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--tile-size", type=int, default=512)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--layout-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.tile_size < 384 or not args.aligned_style.strip():
        parser.error("Use tile size >=384 and a nonempty aligned style")
    if args.layout_only and not args.output_dir:
        parser.error("--layout-only requires --output-dir")
    root = args.project_root.resolve()
    output = resolve(root, args.output_dir) if args.output_dir else root / "test_outputs/C_diagnostics" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not args.layout_only:
        source = load_source(root, args.source_dir, args.aligned_style)
        if args.dry_run:
            print(json.dumps(dict(source=str(source["folder"]), new_images=4,
                                  old_b3_style=source["old_style"], aligned_b3_style=args.aligned_style,
                                  required_files={key: dict(path=str(path), exists=path.is_file()) for key, path in source["required"].items()},
                                  comparisons=comparison_plan(source, args.aligned_style)), ensure_ascii=False, indent=2))
            return
        generate(args, root, output, source)
    build_layout(output, args.tile_size)
    print(f"Finished: {output}")


if __name__ == "__main__":
    main()
