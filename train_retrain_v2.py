"""Retrain B2/B3 on the new square pairs, using the UNCHANGED official trainer.

python train_retrain_v2.py --dry-run
python train_retrain_v2.py
python train_retrain_v2.py ink  # Optional: only B3

The launcher invokes python -m accelerate.commands.launch with one process.
It records the exact data hashes, command, versions and original trainer hash.
"""

import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

PAIRS = {
    "poster": dict(folder="tram_poster_style_v2", filename="train.png",
                   subject="A photo of a sbu tram on a street", style="in vintage poster style"),
    "ink": dict(folder="wash_drawing_style_v2", filename="image.png",
                subject="A photo of a sbu pine tree", style="in traditional Chinese ink painting style"),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", nargs="?", choices=["all"] + list(PAIRS), default="all",
                        help="Default: train B2 then B3 sequentially; stop if either fails")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Use only if matching the B1 memory configuration")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.pair == "all":
        if args.output_dir:
            parser.error("Combined training uses separate default output directories; --output-dir requires poster or ink")
        launcher = Path(__file__).resolve()
        common = ["--project-root", str(root), "--cache-dir", args.cache_dir]
        if args.gradient_checkpointing:
            common.append("--gradient-checkpointing")
        if not args.dry_run:
            # Check both destinations before starting a potentially long B2 run.
            for info in PAIRS.values():
                destination = root / "example_loras" / info["folder"]
                if destination.exists() and any(destination.iterdir()):
                    parser.error(f"Refusing to overwrite existing results: {destination}")
        print("Checking both training pairs before starting...", flush=True)
        for pair_name in PAIRS:
            subprocess.run([sys.executable, str(launcher), pair_name, *common, "--dry-run"],
                           cwd=root, check=True)
        if args.dry_run:
            print("Both pairs passed preflight; no training started.", flush=True)
            return
        for index, pair_name in enumerate(PAIRS, start=1):
            print(f"[{index}/2] Training {pair_name}", flush=True)
            subprocess.run([sys.executable, str(launcher), pair_name, *common], cwd=root, check=True)
        print("B2 and B3 retraining both completed.", flush=True)
        return
    pair = PAIRS[args.pair]
    data = root / "data" / pair["folder"]
    output = args.output_dir or root / "example_loras" / pair["folder"]
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    cache = Path(args.cache_dir).expanduser()
    cache = (root / cache).resolve() if not cache.is_absolute() else cache.resolve()
    trainer = root / "training_scripts/train_pair_customization_lora_sdxl.py"
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    manifest = json.loads((data / "pair_manifest.json").read_text(encoding="utf-8"))
    hashes = {}
    for side in ["real", "styled"]:
        images = list((data / side).iterdir())
        expected = data / side / pair["filename"]
        if len(images) != 1 or images[0] != expected:
            raise ValueError(f"Keep exactly one training image in {data / side}: {pair['filename']}")
        with Image.open(expected) as image:
            if image.size != (512, 512) or image.mode != "RGB":
                raise ValueError(f"Expected a 512x512 RGB training image: {expected}")
        hashes[side] = sha(expected)
        if hashes[side] != manifest["files"][side]["sha256"]:
            raise ValueError(f"Training image changed since pair preparation: {expected}")
    settings = dict(pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0",
                    instance_content_data_dir=str(data / "real"), instance_styled_data_dir=str(data / "styled"),
                    output_dir=str(output), mixed_precision="fp16", instance_prompt_subject=pair["subject"],
                    instance_prompt_style=pair["style"], resolution=512,
                    pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix",
                    pretrained_vae_model_cache_dir=str(cache), cache_dir=str(cache),
                    train_batch_size=1, gradient_accumulation_steps=4, learning_rate=1e-5,
                    content_rank=64, style_rank=64, report_to="tensorboard", lr_scheduler="constant",
                    lr_warmup_steps=0, max_train_steps=750, checkpointing_steps=750,
                    style_weight_start_training_step=250, validation_prompt="default", validation_epochs=250, seed=0)
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes=1", str(trainer)]
    command += [f"--{name}={value}" for name, value in settings.items()]
    command.append("--fix_down_weight_orthogonal")
    if args.gradient_checkpointing:
        command.append("--gradient_checkpointing")
    record = dict(status="prepared", created_at=datetime.now().isoformat(), pair=args.pair,
                  pair_manifest=manifest, data_hashes=hashes, settings=settings, command=command,
                  trainer=str(trainer), trainer_sha256=sha(trainer), output_dir=str(output),
                  gradient_checkpointing=args.gradient_checkpointing,
                  note="New generated training pair. Same official optimization schedule as B1; improvement is not guaranteed.")
    if args.dry_run:
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return
    protected = [root / "example_loras" / name for name in
                 ["lora-dog-digital-art-style", "tram_poster_style", "wash_drawing_style"]]
    if output == root or output == root / "example_loras" or any(output == p or p in output.parents or output in p.parents for p in protected):
        parser.error("Use a separate v2 output directory; original outputs are protected")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Refusing to overwrite an existing run: {output}")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("Run this launcher directly with python, once, on one GPU")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Start the instance in GPU mode first")
    record["versions"] = {}
    for name in ["torch", "diffusers", "transformers", "peft", "accelerate", "Pillow"]:
        record["versions"][name] = importlib.metadata.version(name)
    output.mkdir(parents=True, exist_ok=True)
    record["status"] = "running"
    write_json(output / "retrain_v2_config.json", record)
    environment = os.environ.copy()
    environment["HF_HUB_CACHE"] = environment["HUGGINGFACE_HUB_CACHE"] = str(cache)
    try:
        subprocess.run(command, cwd=root, env=environment, check=True)
        weight = output / "pytorch_lora_weights.safetensors"
        if not weight.is_file():
            raise RuntimeError("Official trainer returned without final style weights")
        record.update(status="complete", weight_sha256=sha(weight), weight=str(weight))
    except BaseException as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        record["original_trainer_unchanged"] = sha(trainer) == record["trainer_sha256"]
        write_json(output / "retrain_v2_config.json", record)
    print(f"Retraining complete: {output}")


if __name__ == "__main__":
    main()
