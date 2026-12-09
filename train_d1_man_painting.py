"""用人物绘画图片对依次训练完整方法和 D1 正交消融。

python train_d1_man_painting.py
python train_d1_man_painting.py --dry-run
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-root", type=Path, default=Path("example_loras/D1_man_painting"))
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--mode", choices=["both", "full", "ablation"], default="both")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output_root = (root/args.output_root).resolve()
    cache = str((root/args.cache_dir).resolve())
    source = root/"training_scripts/train_pair_customization_lora_sdxl.py"
    ablation_source = root/"train_d1.py"
    pair = dict(content=root/"data/man_painting_style/real/image.png",
                styled=root/"data/man_painting_style/styled/image.png")
    for path in [source, ablation_source, *pair.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    # 复用原 D1 的消融实现，提前核对官方源码结构。
    from train_d1 import patch_training_source
    patch_training_source(source.read_text(encoding="utf-8-sig"), str(source))
    configuration = dict(
        pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0",
        instance_content_data_dir=str(pair["content"].parent),
        instance_styled_data_dir=str(pair["styled"].parent),
        instance_prompt_subject="A photo of a sbu man", instance_prompt_style="in painting style",
        pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix",
        pretrained_vae_model_cache_dir=cache, cache_dir=cache,
        mixed_precision="fp16", resolution=512, train_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=1e-5,
        content_rank=64, style_rank=64, report_to="tensorboard", lr_scheduler="constant",
        lr_warmup_steps=0, max_train_steps=750, checkpointing_steps=750,
        style_weight_start_training_step=250, validation_prompt="default", validation_epochs=250, seed=0,
    )
    common = [f"--{key}={value}" for key, value in configuration.items()]
    if args.gradient_checkpointing:
        common.append("--gradient_checkpointing")
    modes = ["full", "ablation"] if args.mode == "both" else [args.mode]
    commands = {}
    for mode in modes:
        target = output_root/mode
        if not args.dry_run and target.exists() and any(target.iterdir()):
            parser.error(f"拒绝覆盖已有训练：{target}")
        launcher = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes=1"]
        if mode == "full":
            command = launcher+[str(source), *common, f"--output_dir={target}", "--fix_down_weight_orthogonal"]
        else:
            command = launcher+[str(ablation_source), "--project-root", str(root),
                                "--output-dir", str(target), "--cache-dir", cache, *common]
        commands[mode] = command
    if args.dry_run:
        print(json.dumps(dict(configuration=configuration, commands=commands), ensure_ascii=False, indent=2))
        return
    output_root.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, HF_HUB_CACHE=cache, HUGGINGFACE_HUB_CACHE=cache)
    for mode, command in commands.items():
        record = dict(status="running", mode=mode, created_at=datetime.now().isoformat(),
                      configuration=configuration, gradient_checkpointing=args.gradient_checkpointing,
                      input_hashes={key: file_hash(path) for key, path in pair.items()},
                      source_sha256=file_hash(source), output_dir=str(output_root/mode), command=command)
        record_path = output_root/(mode+"_training_config.json")
        try:
            record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"开始训练：{mode}", flush=True)
            subprocess.run(command, cwd=root, env=environment, check=True)
            weight = output_root/mode/"pytorch_lora_weights.safetensors"
            if not weight.is_file():
                raise RuntimeError(f"未找到训练权重：{weight}")
            record.update(status="complete", weight=str(weight), weight_sha256=file_hash(weight))
        except BaseException as error:
            record.update(status="failed", error=str(error))
            raise
        finally:
            record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
