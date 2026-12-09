"""Train Z2 baselines using separate official sources; leave project scripts intact.

python train_z2_baselines.py db --dry-run
accelerate launch --num_processes=1 train_z2_baselines.py db
python train_z2_baselines.py sliders

Source prerequisites: external/diffusers/train_dreambooth_lora_sdxl.py and
external/sliders/trainscripts/imagesliders/train_lora-scale-xl.py.
"""

import argparse
import ast
from datetime import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import types

from PIL import Image, ImageOps

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def resolve(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_slider_config(output, dataset):
    # JSON is also valid YAML and avoids requiring PyYAML for --dry-run.
    prompts = [dict(target="", positive="", neutral="", unconditional="", action="enhance",
                    guidance_scale=4, resolution=512, dynamic_resolution=False, dynamic_crops=False, batch_size=1)]
    config = dict(prompts_file=str(output / "prompts.yaml"),
                  pretrained_model=dict(name_or_path=MODEL, v2=False, v_pred=False),
                  network=dict(type="lierla", rank=64, alpha=64.0, training_method="noxattn"),
                  train=dict(precision="bfloat16", noise_scheduler="ddim", iterations=500, lr=1e-5,
                             optimizer="AdamW", optimizer_args="", lr_scheduler="constant", max_denoising_steps=50),
                  save=dict(name="digital_art", path=str(output / "official_output"), per_steps=500, precision="bfloat16"),
                  logging=dict(use_wandb=False, verbose=False), other=dict(use_xformers=False))
    cli = types.SimpleNamespace(config_file=str(output / "config.yaml"), name="digital_art", attributes=None,
                                alpha=64.0, rank=64, device=0, folder_main=str(dataset),
                                folders="content,styled", scales="-1,1", stylecheck=None)
    return config, prompts, cli


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["db", "sliders"])
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir")
    parser.add_argument("--db-script", default="external/diffusers/train_dreambooth_lora_sdxl.py")
    parser.add_argument("--sliders-repo", default="external/sliders")
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--gradient-checkpointing", action="store_true", help="DB only; record if used")
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if options.method == "sliders" and options.gradient_checkpointing:
        parser.error("This official image-Sliders entry does not expose gradient checkpointing.")
    root = options.project_root.resolve()
    output = resolve(root, options.output_dir or f"example_loras/Z2_{'db_lora' if options.method == 'db' else 'sliders'}")
    content = root / "data/dog_digital_art_style/real/dog.png"
    styled = root / "data/dog_digital_art_style/styled/dog.png"
    for path in [content, styled]:
        if not path.is_file():
            raise FileNotFoundError(path)
    dataset = output / "training_data"
    config, prompts, slider_args = make_slider_config(output, dataset)
    db_args = dict(pretrained_model_name_or_path=MODEL, pretrained_vae_model_name_or_path=VAE,
                   instance_data_dir=str(dataset / "styled"), instance_prompt="A photo of a sbu dog in digital art style",
                   output_dir=str(output), mixed_precision="fp16", resolution=512, train_batch_size=1,
                   gradient_accumulation_steps=4, learning_rate=1e-5, rank=64,
                   lr_scheduler="constant", lr_warmup_steps=0, max_train_steps=500,
                   checkpointing_steps=500, seed=0, report_to="tensorboard")
    source = (resolve(root, options.db_script) if options.method == "db" else
              resolve(root, options.sliders_repo) / "trainscripts/imagesliders/train_lora-scale-xl.py")
    manifest = dict(method=options.method, status="prepared", created_at=datetime.now().isoformat(),
                    model=MODEL, vae=VAE, training_seed=0, steps=500, rank=64, learning_rate=1e-5,
                    resolution=512, source=str(source), input_content=str(content), input_styled=str(styled),
                    input_hashes=dict(content=sha(content), styled=sha(styled)),
                    configuration=db_args if options.method == "db" else config,
                    source_exists=source.is_file(), gradient_checkpointing=options.gradient_checkpointing,
                    note="Local reproduction baseline, not the paper authors' released checkpoint or exact baseline configuration.")
    if options.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        if not source.is_file():
            print("Download/clone the official source before actual training; see Z2_运行说明.txt.")
        return
    if not source.is_file():
        raise FileNotFoundError(f"Missing official baseline source: {source}. See Z2_运行说明.txt.")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Refusing to overwrite an existing run: {output}")
    if output == root or root in output.parents and output == root / "example_loras":
        parser.error("Choose a separate baseline output directory.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use one GPU/process for this experiment.")
    cache = str(resolve(root, options.cache_dir))
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = cache
    os.chdir(root)
    output.mkdir(parents=True)
    # Store identical pair names. DB receives ONLY the styled folder.
    for folder, path in [("content", content), ("styled", styled)]:
        (dataset / folder).mkdir(parents=True)
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            manifest.setdefault("original_sizes", {})[folder] = list(image.size)
            image.save(dataset / folder / "pair.png")
    manifest["source_sha256"] = sha(source)
    manifest["versions"] = {}
    for name in ["torch", "diffusers", "transformers", "peft", "accelerate", "pydantic", "Pillow"]:
        try:
            manifest["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            manifest["versions"][name] = "not installed"
    manifest["status"] = "running"
    write_json(output / "Z2_training_config.json", manifest)
    try:
        if options.method == "db":
            tree = ast.parse(source.read_text(encoding="utf-8-sig"), str(source))
            namespace = dict(__name__="_z2_db_training", __file__=str(source))
            exec(compile(tree, str(source), "exec"), namespace)
            argv = [f"--{key}={value}" for key, value in db_args.items()]
            if options.gradient_checkpointing:
                argv.append("--gradient_checkpointing")
            args = namespace["parse_args"](argv)
            namespace["args"] = args
            namespace["main"](args)
            weight = output / "pytorch_lora_weights.safetensors"
        else:
            import numpy as np
            import torch
            import diffusers.utils
            from diffusers import AutoencoderKL
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("The configured official Sliders BF16 training needs a supported CUDA GPU.")
            # Old Sliders imports this symbol from its pre-0.21 location.
            if not hasattr(diffusers.utils, "randn_tensor"):
                from diffusers.utils.torch_utils import randn_tensor
                diffusers.utils.randn_tensor = randn_tensor
                manifest["compatibility"] = "Process-local randn_tensor import alias; no source files changed."
            sys.path.insert(0, str(source.parent))
            spec = importlib.util.spec_from_file_location("_z2_official_image_sliders", source)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            # Override only this module's model loader reference, not Diffusers globally.
            # Avoid downloading/loading SDXL's default VAE before replacing it.
            module.model_util.DIFFUSERS_CACHE_DIR = cache
            module.model_util.AutoencoderKL = types.SimpleNamespace(from_pretrained=lambda *a, **kw:
                AutoencoderKL.from_pretrained(VAE, cache_dir=cache, torch_dtype=torch.float32))
            write_json(output / "prompts.yaml", prompts)
            write_json(output / "config.yaml", config)
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            manifest.update(sliders_rank=64, sliders_alpha=64.0, sliders_training_method="noxattn",
                            sliders_inference_prompt="content only; positive slider adds the learned image edit",
                            precision="bfloat16", vae_override=VAE,
                            slider_lora_source=str(source.parent / "lora.py"),
                            slider_lora_sha256=sha(source.parent / "lora.py"))
            try:
                manifest["sliders_commit"] = subprocess.check_output(
                    ["git", "-C", str(resolve(root, options.sliders_repo)), "rev-parse", "HEAD"], text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                manifest["sliders_commit"] = "unavailable; source hashes retained"
            write_json(output / "Z2_training_config.json", manifest)
            module.main(slider_args)
            candidates = list((output / "official_output").rglob("*_last.safetensors"))
            if len(candidates) != 1:
                raise RuntimeError(f"Expected one final Sliders checkpoint, found {len(candidates)}")
            # Copy without conversion. Evaluation uses the original LoRANetwork loader.
            import shutil
            weight = output / "sliders.safetensors"
            shutil.copy2(candidates[0], weight)
        if not weight.is_file():
            raise RuntimeError("Training returned without the expected final weights.")
        manifest.update(status="complete", weight=str(weight), weight_sha256=sha(weight))
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest["original_source_unchanged"] = sha(source) == manifest["source_sha256"]
        write_json(output / "Z2_training_config.json", manifest)
    print(f"Z2 {options.method} training complete: {weight}")


if __name__ == "__main__":
    main()
