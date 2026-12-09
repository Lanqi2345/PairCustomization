"""Train the simple dog ink pair with the original trainer unchanged.

python train_simple_ink.py --dry-run
python train_simple_ink.py
Do not wrap this launcher in accelerate: it launches one process itself.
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


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("example_loras/dog_ink_style_simple"))
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("Run directly with python on one GPU")
    root = args.project_root.resolve()
    output = (root / args.output_dir).resolve()
    # Keep outputs separate from all project inputs and existing experiments.
    weights_root = (root / "example_loras").resolve()
    if output.parent != weights_root:
        parser.error("--output-dir must be a direct subdirectory of example_loras")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Refusing to overwrite existing results: {output}; choose a new --output-dir")
    data = root / "data/dog_ink_style_simple"
    trainer = root / "training_scripts/train_pair_customization_lora_sdxl.py"
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    manifest = json.loads((data / "pair_manifest.json").read_text(encoding="utf-8"))
    hashes = {}
    for side in ["real", "styled"]:
        expected = data / side / "dog.png"
        if list((data / side).iterdir()) != [expected]:
            raise ValueError(f"Expected only dog.png in {data / side}")
        with Image.open(expected) as image:
            if image.mode != "RGB" or image.size != (512, 512):
                raise ValueError(f"Expected RGB 512x512: {expected}")
        hashes[side] = sha(expected)
        if hashes[side] != manifest["files"][side]["sha256"]:
            raise ValueError(f"Training image differs from its manifest: {expected}")
    if manifest["content_prompt"] != "A photo of a sbu dog" or manifest["style_prompt"] != "in traditional Chinese ink painting style":
        raise ValueError("Unexpected training prompts in pair_manifest.json")
    settings = dict(
        pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0",
        pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix",
        pretrained_vae_model_cache_dir=args.cache_dir, cache_dir=args.cache_dir,
        instance_content_data_dir=str(data / "real"), instance_styled_data_dir=str(data / "styled"),
        instance_prompt_subject=manifest["content_prompt"], instance_prompt_style=manifest["style_prompt"],
        output_dir=str(output), mixed_precision="fp16", resolution=512,
        train_batch_size=1, gradient_accumulation_steps=4, learning_rate=1e-5,
        content_rank=64, style_rank=64, report_to="tensorboard", lr_scheduler="constant",
        lr_warmup_steps=0, max_train_steps=750, checkpointing_steps=750,
        style_weight_start_training_step=250, validation_prompt="default", validation_epochs=250, seed=0,
    )
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes=1", str(trainer)]
    command.extend(f"--{key}={value}" for key, value in settings.items())
    command.append("--fix_down_weight_orthogonal")
    if args.gradient_checkpointing:
        command.append("--gradient_checkpointing")
    record = dict(status="prepared", created_at=datetime.now().isoformat(), command=command,
                  settings=settings, data_hashes=hashes, pair_manifest=manifest,
                  trainer_sha256=sha(trainer), output_dir=str(output), cpu_threads=args.cpu_threads)
    if args.dry_run:
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return
    # Set before importing torch and pass the same valid setting to the child.
    os.environ["OMP_NUM_THREADS"] = str(args.cpu_threads)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; start the instance in GPU mode")
    record["versions"] = {name: importlib.metadata.version(name) for name in
                          ["torch", "diffusers", "transformers", "peft", "accelerate", "Pillow"]}
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["HF_HUB_CACHE"] = environment["HUGGINGFACE_HUB_CACHE"] = str(args.cache_dir)
    record_path = output / "simple_ink_training_config.json"

    def save():
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    record["status"] = "running"
    save()
    try:
        # Running the trainer as a script preserves its original global args binding.
        subprocess.run(command, cwd=root, env=environment, check=True)
        weight = output / "pytorch_lora_weights.safetensors"
        if not weight.is_file():
            raise RuntimeError("Trainer returned without final style weights")
        record.update(status="complete", weight=str(weight), weight_sha256=sha(weight))
    except BaseException as error:
        record.update(status="failed", error=str(error))
        raise
    finally:
        record["original_trainer_unchanged"] = sha(trainer) == record["trainer_sha256"]
        save()
    print(f"Training complete: {output}", flush=True)


if __name__ == "__main__":
    main()
