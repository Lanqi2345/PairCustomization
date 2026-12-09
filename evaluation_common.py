"""实验共用的模型加载、采样、拼图和距离计算。"""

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
import sys

from PIL import Image

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
STYLE = "in digital art style"
ART_NAME = "style_weights_digital_art"
PAINT_NAME = "style_weights_painting"
PROTOCOL = "official_calls_fp16"


def resolve(root, value):
    return (root / Path(value).expanduser()).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions():
    result = {}
    for name in ["torch", "diffusers", "transformers", "peft", "Pillow", "dreamsim"]:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def parser(description, metrics=False):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    result.add_argument("--output-dir", type=Path)
    result.add_argument("--cache-dir", default=os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub"))
    result.add_argument("--display-height", "--tile-size", dest="display_height", type=int, default=512)
    result.add_argument("--fp16", action="store_true", default=True, help="使用 FP16")
    modes = result.add_mutually_exclusive_group()
    modes.add_argument("--layout-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    if metrics:
        modes.add_argument("--metrics-only", action="store_true")
        result.add_argument("--skip-dreamsim", action="store_true")
        result.add_argument("--dreamsim-cache", default="/root/autodl-tmp/model-cache/dreamsim")
        result.add_argument("--dreamsim-device", choices=["cuda", "cpu"], default="cuda")
    return result


def locations(args, kind):
    if args.display_height < 1:
        raise ValueError("显示高度必须为正数")
    existing = args.layout_only or getattr(args, "metrics_only", False)
    if existing and not args.output_dir:
        raise ValueError("需要通过 --output-dir 指定运行目录")
    if getattr(args, "metrics_only", False) and getattr(args, "skip_dreamsim", False):
        raise ValueError("--metrics-only 与 --skip-dreamsim 不能同时使用")
    root = args.project_root.resolve()
    args.cache_dir = resolve(root, args.cache_dir)
    if hasattr(args, "dreamsim_cache"):
        args.dreamsim_cache = resolve(root, args.dreamsim_cache)
    output = resolve(root, args.output_dir) if args.output_dir else (
        root / "test_outputs" / kind / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not existing and not args.dry_run and output.exists():
        raise FileExistsError(f"请选择新的输出目录：{output}")
    return root, output


def setup(root, cache):
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache)
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("请先启动 GPU 模式")


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def load_text(cache, weights=(), native=False):
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    from modules import StableDiffusionXLPipelineLoraGuidance
    cls = StableDiffusionXLPipeline if native else StableDiffusionXLPipelineLoraGuidance
    vae = AutoencoderKL.from_pretrained(VAE, subfolder=None, cache_dir=str(cache))
    pipe = cls.from_pretrained(MODEL, vae=vae, cache_dir=str(cache))
    pipe.to(device="cuda", dtype=torch.float16)
    for path, name in weights:
        pipe.load_lora_weights(str(path), adapter_name=name)
    return pipe


def single(pipe, prompt, style=STYLE, mode="style", seed=1234123, cfg=5.0, scale=4.0):
    """文生图每次只设置全局种子，由管线自行生成噪声。"""
    import torch
    if mode == "style":
        pipe.set_adapters(["style_weights"], 1)
        options = dict(prompt=prompt, lora_prompt_add_on=style, lora_guidance_scale=scale,
                       start_LoRA_step=800, lora_name="style_weights")
    else:
        pipe.set_adapters("style_weights", 0)
        options = dict(prompt=f"{prompt} {style}" if mode == "text" else prompt,
                       lora_prompt_add_on=None, lora_guidance_scale=None, lora_name=None)
    torch.manual_seed(seed)
    return pipe(num_inference_steps=50, guidance_scale=cfg, **options).images[0]


def mixed(pipe, prompt, seed=1234123):
    import torch
    torch.manual_seed(seed)
    return pipe(prompt=prompt, lora_prompt_add_on=[STYLE, "in painting style"],
                num_inference_steps=50, guidance_scale=7.5, lora_guidance_scale=[4.5, 4.5],
                start_LoRA_step=800, lora_name=[ART_NAME, PAINT_NAME]).images[0]


def multi_outputs(pipe, prompt, seed=1234123):
    """多风格调用顺序及适配器开关与官方示例一致。"""
    import torch
    result = {"mixed": mixed(pipe, prompt, seed)}
    for mode, name, text in [("art", ART_NAME, STYLE), ("painting", PAINT_NAME, "in painting style")]:
        pipe.set_adapters(ART_NAME, 0)
        pipe.set_adapters(PAINT_NAME, 0)
        torch.manual_seed(seed)
        result[mode] = pipe(prompt=prompt, lora_prompt_add_on=text, num_inference_steps=50,
                            guidance_scale=7.5, lora_guidance_scale=5.5, lora_name=name).images[0]
    torch.manual_seed(seed)
    result["base"] = pipe(prompt=prompt, lora_prompt_add_on=None, num_inference_steps=50,
                          guidance_scale=7.5, lora_guidance_scale=None, lora_name=None).images[0]
    return result


def invert(path, prompt):
    """原始文件直接交给 ReNoise，不在外部处理输入。"""
    from modules import ReNoiseGetPipes, ReNoiseRunConfig, ReNoiseinvert
    inversion, unused = ReNoiseGetPipes("SDXL", "DDIM", device="cuda")
    del unused
    config = ReNoiseRunConfig(model_type="SDXL", num_inference_steps=50, num_inversion_steps=50,
                             num_renoise_steps=1, scheduler_type="DDIM", perform_noise_correction=False,
                             inversion_max_step=1, seed=7865)
    with Image.open(path) as image:
        _, latent, _, trajectory = ReNoiseinvert(image, prompt, config, pipe_inversion=inversion,
                                                pipe_inference=None, do_reconstruction=False, edit_cfg=5.0)
    del inversion, trajectory
    release()
    return latent


def load_real(cache, weight):
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler
    from modules import StableDiffusionXLImg2ImgPipelineLoraGuidance
    vae = AutoencoderKL.from_pretrained(VAE, cache_dir=str(cache), subfolder=None)
    pipe = StableDiffusionXLImg2ImgPipelineLoraGuidance.from_pretrained(MODEL, vae=vae, cache_dir=str(cache))
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to(torch.device("cuda")).to(dtype=torch.float16)
    pipe.load_lora_weights(str(weight), adapter_name="style_weights")
    pipe.set_adapters(["style_weights"], 1)
    return pipe


def edit(pipe, latent, prompt, style=STYLE, scale=4.0, start=1000):
    return pipe(prompt=prompt, negative_prompt=prompt, lora_prompt_add_on=style,
                num_inference_steps=50, strength=1.0, guidance_scale=5.0, denoising_start=0.0,
                lora_guidance_scale=scale, start_LoRA_step=start, lora_name="style_weights",
                image=latent).images[0]


def save_image(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def input_copy(source, target):
    """保存展示和评价的原图副本，不作为模型预处理。"""
    with Image.open(source) as image:
        save_image(image.convert("RGB"), target)


def stitch(rows, target, height=512):
    """行是设置，列是内容；仅展示时对齐高度与每列宽度。"""
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("拼图各行必须包含相同数量的图片")
    widths = []
    for path in rows[0]:
        with Image.open(path) as image:
            widths.append(max(1, round(image.width * height / image.height)))
    canvas = Image.new("RGB", (sum(widths), height * len(rows)))
    for r, row in enumerate(rows):
        left = 0
        for path, width in zip(row, widths):
            with Image.open(path) as image:
                canvas.paste(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (left, r * height))
            left += width
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target)


def run(output, meta, action):
    output.mkdir(parents=True, exist_ok=False)
    meta.update(status="running", protocol=PROTOCOL, model=MODEL, vae=VAE,
                precision="float16", versions=versions(), metric_pairs=[])
    record = output / "run_config.json"
    write_json(record, meta)
    try:
        action()
        meta["status"] = "complete"
    except BaseException as error:
        meta.update(status="failed", error=str(error))
        raise
    finally:
        write_json(record, meta)


def score(args, output):
    """按已记录的参考图逐项计算距离，不改变生成过程。"""
    import torch
    try:
        from dreamsim import dreamsim
    except ImportError as error:
        raise RuntimeError("图片已保存。可先使用 --skip-dreamsim；安装 dreamsim 后通过 --metrics-only --output-dir 运行目录 单独计算。") from error
    record = output / "run_config.json"
    meta = json.loads(record.read_text(encoding="utf-8"))
    if meta.get("status") != "complete" or not meta.get("metric_pairs"):
        raise ValueError("需要完整生成结果及评价配对记录")
    meta["dreamsim_status"] = "running"
    write_json(record, meta)
    try:
        model, preprocess = dreamsim(pretrained=True, device=args.dreamsim_device,
                                    cache_dir=str(args.dreamsim_cache), dreamsim_type="ensemble",
                                    normalize_embeds=True, use_patch_model=False)
        model.eval()
        rows = []
        with torch.inference_mode():
            for pair in meta["metric_pairs"]:
                tensors = []
                for key in ["result", "reference"]:
                    with Image.open(output / pair[key]) as image:
                        tensors.append(preprocess(image.convert("RGB")).to(args.dreamsim_device))
                distance = float(model(*tensors).item())
                if not math.isfinite(distance):
                    raise ValueError("DreamSim 返回非有限距离")
                rows.append(dict(pair, content_distance=distance,
                                 reference_sha256=file_hash(output / pair["reference"]),
                                 result_sha256=file_hash(output / pair["result"])))
        expected = {"D2": 10, "Z2": 6}.get(meta.get("experiment"))
        if meta.get("experiment") == "E":
            expected = len(meta["cases"]) * len(meta["settings"])
        if expected is not None and len(rows) != expected:
            raise ValueError(f"评价需要 {expected} 个配对，当前为 {len(rows)}")
        summary = []
        for setting in dict.fromkeys(row["setting"] for row in rows):
            selected = [row for row in rows if row["setting"] == setting]
            item = dict(setting=setting)
            for row in selected:
                item[row["content_id"]] = row["content_distance"]
            if meta.get("experiment") in ["D2", "Z2"]:
                item["mean"] = sum(row["content_distance"] for row in selected) / len(selected)
            summary.append(item)
        target = output / "dreamsim"
        target.mkdir(exist_ok=True)
        for filename, values in [("distances_per_image.csv", rows), ("distances_summary.csv", summary)]:
            with (target / filename).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
        weights = [dict(path=str(path.relative_to(args.dreamsim_cache)), sha256=file_hash(path))
                   for path in sorted(Path(args.dreamsim_cache).rglob("*"))
                   if path.is_file() and path.suffix.lower() in [".pth", ".tar", ".bin", ".safetensors"]]
        write_json(target / "dreamsim_results.json", dict(model_type="ensemble", normalize_embeds=True,
                   use_patch_model=False, device=args.dreamsim_device, versions=versions(),
                   preprocess=repr(preprocess), cached_weights=weights, pairs=rows, summary=summary))
        meta["dreamsim_status"] = "complete"
        del model
        release()
    except BaseException as error:
        meta.update(dreamsim_status="failed", dreamsim_error=str(error))
        raise
    finally:
        write_json(record, meta)
    print(f"DreamSim：{len(rows)} 个配对距离，保存于 {target}")
