"""D1: remove CONTENT/STYLE cross-orthogonality without editing official files.

accelerate launch --num_processes=1 train_d1.py
python train_d1.py --dry-run

Both down matrices remain fixed and internally orthonormal. Content uses the
official basis; style uses an independently seeded basis. Rank, matrix norms,
trainable parameter count and the original two-stage training loop are retained.
Additional original training arguments can be appended, e.g. --gradient_checkpointing.
"""

import argparse
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

AUDIT = {}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def patch_training_source(source, filename):
    """Change two narrowly verified AST locations in memory; never write the source."""
    tree = ast.parse(source, filename=filename)

    class Patch(ast.NodeTransformer):
        initialized = 0
        optimizer_checked = 0

        def visit_FunctionDef(self, node):
            if node.name == "add_orthogonal_weights_to_unet":
                if [arg.arg for arg in node.args.args] != ["unet", "orthonormal_basis_matrices"]:
                    raise RuntimeError("Training source initializer signature changed; inspect before running D1.")
                if "requires_grad_" not in ast.unparse(node) or "style_weights" not in ast.unparse(node):
                    raise RuntimeError("Unrecognized official orthogonal initializer.")
                node.body = ast.parse("_d1_initialize(unet, orthonormal_basis_matrices, args)").body
                self.initialized += 1
                return node
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if any(isinstance(target, ast.Name) and target.id == "unet_lora_parameters" for target in node.targets):
                if ast.unparse(node.value) != "list(filter(lambda p: p.requires_grad, unet.parameters()))":
                    raise RuntimeError("Training optimizer selection changed; inspect before running D1.")
                self.optimizer_checked += 1
                return [node, ast.copy_location(ast.parse("_d1_check_optimizer(unet, unet_lora_parameters, args)").body[0], node)]
            return node

    patch = Patch()
    tree = patch.visit(tree)
    if (patch.initialized, patch.optimizer_checked) != (1, 1):
        raise RuntimeError(f"Expected exactly two patch locations, found {patch.initialized}, {patch.optimizer_checked}.")
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec")


def initialize_independent_bases(unet, official_bases, args):
    import torch
    independent = {}
    records = []
    style_seed = args.orthonormal_basis_seed + 1
    with torch.no_grad():
        for size, original in official_bases.items():
            # Local CPU generator leaves the official training RNG stream unchanged.
            generator = torch.Generator(device="cpu").manual_seed(style_seed)
            random_matrix = torch.randn(size, size, generator=generator, dtype=original.dtype)
            basis, _ = torch.linalg.qr(random_matrix)
            independent[size] = basis
            content = original[:args.content_rank]
            style = basis[:args.style_rank]
            reference_style = original[args.content_rank:args.content_rank + args.style_rank]
            if len(content) != args.content_rank or len(style) != args.style_rank or len(reference_style) != args.style_rank:
                raise ValueError("Requested ranks exceed available basis dimensions.")
            cross = content @ style.T
            baseline_cross = content @ reference_style.T
            content_error = float((content @ content.T - torch.eye(len(content))).abs().max())
            style_error = float((style @ style.T - torch.eye(len(style))).abs().max())
            cross_max = float(cross.abs().max())
            if cross_max <= 1e-5 or max(content_error, style_error) > 1e-4:
                raise RuntimeError("D1 basis verification failed: expected independent internally orthonormal bases.")
            records.append(dict(input_dim=size, content_rank=args.content_rank, style_rank=args.style_rank,
                                full_method_cross_max=float(baseline_cross.abs().max()),
                                ablation_cross_max=cross_max, ablation_cross_rms=float(cross.square().mean().sqrt()),
                                content_internal_error=content_error, style_internal_error=style_error))
        changed = []
        for name, param in unet.named_parameters():
            if "lora_A" not in name:
                continue
            if "content_weights" in name:
                part = official_bases[param.shape[1]][:args.content_rank]
            elif "style_weights" in name:
                part = independent[param.shape[1]][:args.style_rank]
            else:
                continue
            if tuple(param.shape) != tuple(part.shape):
                raise RuntimeError(f"Unexpected adapter shape: {name}: {param.shape}")
            # Match the original initializer's CPU/FP32 assignment. Accelerate
            # subsequently places the full model on its training device.
            param.data = part.clone()
            param.requires_grad_(False)
            changed.append(dict(name=name, shape=list(param.shape), trainable_at_initialization=False))
        if not changed:
            raise RuntimeError("No down matrices found; D1 was not applied.")
    AUDIT.update(mode="independent_frozen_subspaces", content_basis_seed=args.orthonormal_basis_seed,
                 style_basis_seed=style_seed, bases=records, down_matrices=changed,
                 scope="Removes orthogonality BETWEEN content and style; keeps within-adapter orthonormality and fixed down matrices.")
    write_json(Path(args.output_dir) / "D1_orthogonality_audit.json", AUDIT)
    print("D1 verified: content/style cross-orthogonality removed; both down matrices remain fixed.", flush=True)


def check_optimizer(unet, parameters, args):
    ids = {id(param) for param in parameters}
    named = list(unet.named_parameters())
    down = [(name, p) for name, p in named if "lora_A" in name and any(a in name for a in ["content_weights", "style_weights"])]
    up = [(name, p) for name, p in named if "lora_B" in name and any(a in name for a in ["content_weights", "style_weights"])]
    if not down or not up or any(id(p) in ids for _, p in down):
        raise RuntimeError("Frozen down matrices unexpectedly entered the optimizer.")
    if ids != {id(p) for _, p in up}:
        raise RuntimeError("Optimizer parameter set differs from the expected full-method up matrices.")
    AUDIT["optimizer"] = dict(trainable_parameters=sum(p.numel() for p in parameters),
                              expected_full_method_parameters=sum(p.numel() for _, p in up),
                              down_matrices_in_optimizer=0,
                              names=[name for name, _ in up],
                              note="PEFT may toggle requires_grad later, but these down matrices are excluded from the optimizer, as in the original training script.")
    write_json(Path(args.output_dir) / "D1_orthogonality_audit.json", AUDIT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    parser.add_argument("--dry-run", action="store_true")
    options, extra = parser.parse_known_args()
    root = options.project_root.resolve()
    output = options.output_dir or root / "example_loras" / "D1_no_cross_orthogonal"
    output = (root / output).resolve() if not output.is_absolute() else output.resolve()
    source_file = root / "training_scripts" / "train_pair_customization_lora_sdxl.py"
    source = source_file.read_text(encoding="utf-8-sig")
    compiled = patch_training_source(source, str(source_file))
    for flag in extra:
        if flag.split("=")[0] in ["--output_dir", "--resume_from_checkpoint", "--train_text_encoder", "--push_to_hub"]:
            parser.error(f"{flag} is not supported in this controlled D1 run; choose a fresh --output-dir.")
    protected = [root, root / "example_loras"] + [root / "example_loras" / name for name in
                 ["lora-dog-digital-art-style", "tram_poster_style", "wash_drawing_style"]]
    if output in [path.resolve() for path in protected] or any(output in path.resolve().parents for path in protected):
        parser.error("D1 output must be separate from the project and B1/B2/B3 output directories.")
    defaults = dict(pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0",
                    instance_content_data_dir=str(root / "data/dog_digital_art_style/real"),
                    instance_styled_data_dir=str(root / "data/dog_digital_art_style/styled"),
                    mixed_precision="fp16", instance_prompt_subject="A photo of a sbu dog",
                    instance_prompt_style="in digital art style", resolution=512,
                    pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix",
                    pretrained_vae_model_cache_dir=options.cache_dir, cache_dir=options.cache_dir,
                    train_batch_size=1, gradient_accumulation_steps=4, learning_rate=1e-5,
                    content_rank=64, style_rank=64, report_to="tensorboard", lr_scheduler="constant",
                    lr_warmup_steps=0, max_train_steps=750, checkpointing_steps=750,
                    style_weight_start_training_step=250, validation_prompt="default", validation_epochs=250, seed=0)
    argv = [f"--{key}={value}" for key, value in defaults.items()] + extra + [f"--output_dir={output}"]
    manifest = dict(status="prepared", created_at=datetime.now().isoformat(), source=str(source_file),
                    source_sha256=hashlib.sha256(source_file.read_bytes()).hexdigest(),
                    ablation="Independent frozen content/style subspaces, same optimizer parameter count",
                    default_configuration=defaults, extra_arguments=extra, output_dir=str(output))
    if options.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        print("Source structure verified; training source will only be patched in memory.")
        return
    if output.exists() and any(output.iterdir()):
        parser.error(f"Refusing to overwrite an existing run: {output}")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use accelerate launch --num_processes=1 for this experiment.")
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = str(options.cache_dir)
    os.chdir(root)
    sys.path.insert(0, str(root))
    namespace = dict(__name__="_d1_original_training_runtime", __file__=str(source_file),
                     _d1_initialize=initialize_independent_bases, _d1_check_optimizer=check_optimizer)
    exec(compiled, namespace)
    args = namespace["parse_args"](argv)
    # The original __main__ block also binds args globally. Dataset helpers
    # read that binding instead of receiving the training arguments directly.
    namespace["args"] = args
    if Path(args.output_dir).resolve() != output or args.train_text_encoder or args.resume_from_checkpoint or args.push_to_hub:
        parser.error("Unsupported output override, resume, text-encoder training or Hub upload.")
    output.mkdir(parents=True, exist_ok=True)
    manifest["actual_configuration"] = {key: ("[redacted]" if "token" in key.lower() and value else value)
                                          for key, value in vars(args).items()}
    manifest["status"] = "running"
    write_json(output / "D1_training_config.json", manifest)
    try:
        namespace["main"](args)
        if "optimizer" not in AUDIT or not (output / "pytorch_lora_weights.safetensors").is_file():
            raise RuntimeError("Training did not produce verified D1 style weights.")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        raise
    finally:
        manifest["original_source_unchanged"] = hashlib.sha256(source_file.read_bytes()).hexdigest() == manifest["source_sha256"]
        write_json(output / "D1_training_config.json", manifest)
    print(f"D1 training complete: {output}")


if __name__ == "__main__":
    main()
