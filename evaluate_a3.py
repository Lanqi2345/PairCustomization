"""A3：真实图片风格编辑，输出数字艺术、绘画两张二行五列拼图。

python evaluate_a3.py --fp16
python evaluate_a3.py --layout-only --output-dir test_outputs/A3/运行目录
"""

import argparse
from datetime import datetime
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

from PIL import Image


CASES = [
    dict(id="A3-1_official_man", source="official",
         path="data/man_painting_style/real/image.png",
         prompt="A professional headshot of a man", styles=["digital_art"]),
    dict(id="A3-2_official_dog", source="official",
         path="data/dog_digital_art_style/real/dog.png",
         prompt="A photo of a dog outside", styles=["painting"]),
    dict(id="A3-3_dog", source="custom", path="data/realimage/dog.jpg",
         prompt="A photo of a golden retriever puppy with its head tilted",
         styles=["digital_art", "painting"]),
    dict(id="A3-4_cat", source="custom", path="data/realimage/cat.jpg",
         prompt="A photo of a tabby cat sitting on a paved path outdoors",
         styles=["digital_art", "painting"]),
    dict(id="A3-5_scenery", source="custom", path="data/realimage/scenery.jpg",
         prompt="A photo of snow-capped mountains, a pine forest and a grassy meadow with white yurts and grazing horses",
         styles=["digital_art", "painting"]),
    dict(id="A3-6_man", source="custom", path="data/realimage/man.jpg",
         prompt="A portrait photo of a man wearing dark clothing against a gray background",
         styles=["digital_art", "painting"]),
]
STYLES = {
    "digital_art": dict(prompt="in digital art style", scale=4.0, start=1000,
                        folder="04_digital_art"),
    "painting": dict(prompt="in painting style", scale=6.0, start=600,
                     folder="05_painting"),
}
SEED, STEPS, CFG = 7865, 50, 5.0
MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"


def resolve(root, value):
    return (root / Path(value).expanduser()).resolve()


def save_config(output, config):
    (output / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def prepare_image(path, long_edge=1024):
    """按长边等比例缩放，宽高取为 8 的倍数，不裁剪。"""
    with Image.open(path) as image:
        scale = long_edge / max(image.size)
        size = tuple(max(8, round(length * scale / 8) * 8) for length in image.size)
        return image.copy() if image.size == size else image.resize(size, Image.Resampling.LANCZOS)


def build_layout(output, height=512):
    """上排实际输入图，下排结果，每列上下对齐。"""
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    target = output / "06_comparisons"
    target.mkdir(exist_ok=True)
    for style, settings in config["styles"].items():
        cases = [case for case in config["cases"] if style in case["styles"]]
        if len(cases) != 5:
            raise ValueError("每种风格需要五张照片，才能生成二行五列拼图")
        columns = []
        for case in cases:
            original_path = output / case.get("input_file", f"02_inputs/{case['id']}.png")
            result_path = output / settings["folder"] / (case["id"] + ".png")
            with Image.open(original_path) as original:
                width = max(1, round(original.width * height / original.height))
                top = original.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            with Image.open(result_path) as result:
                bottom = result.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            columns.append((top, bottom))
        sheet = Image.new("RGB", (sum(top.width for top, _ in columns), 2 * height))
        left = 0
        for top, bottom in columns:
            sheet.paste(top, (left, 0))
            sheet.paste(bottom, (left, height))
            left += top.width
        path = target / f"A3_{style}_comparison.png"
        sheet.save(path)
        print(f"拼图：{path}", flush=True)


def edit_case(case, settings, weight, args, output):
    """输入图反演，返回的潜变量直接用于风格编辑。"""
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler
    from modules import ReNoiseGetPipes, ReNoiseRunConfig, ReNoiseinvert, StableDiffusionXLImg2ImgPipelineLoraGuidance

    inversion, unused = ReNoiseGetPipes("SDXL", "DDIM", device="cuda")
    del unused
    config = ReNoiseRunConfig(
        model_type="SDXL", num_inference_steps=STEPS, num_inversion_steps=STEPS,
        num_renoise_steps=1, scheduler_type="DDIM", perform_noise_correction=False,
        inversion_max_step=1, seed=SEED,
    )
    with Image.open(case["absolute_input"]) as image:
        _, inv_latent, _, all_latents = ReNoiseinvert(
            image, case["prompt"], config, pipe_inversion=inversion,
            pipe_inference=None, do_reconstruction=False, edit_cfg=CFG,
        )
    latent_path = output / "03_inversion_latents" / settings["folder"] / (case["id"] + ".pt")
    latent_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(inv_latent.detach().cpu(), latent_path)
    del inversion, all_latents
    gc.collect()
    torch.cuda.empty_cache()

    vae = AutoencoderKL.from_pretrained(VAE, cache_dir=str(args.cache_dir), subfolder=None)
    pipe = StableDiffusionXLImg2ImgPipelineLoraGuidance.from_pretrained(
        MODEL, vae=vae, cache_dir=str(args.cache_dir))
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.to(torch.device("cuda")).to(dtype=torch.float16)
    pipe.load_lora_weights(str(weight), adapter_name="style_weights")
    pipe.set_adapters(["style_weights"], 1)
    image = pipe(
        prompt=case["prompt"], negative_prompt=case["prompt"],
        lora_prompt_add_on=settings["prompt"], num_inference_steps=STEPS,
        strength=1.0, guidance_scale=CFG, denoising_start=0.0,
        lora_guidance_scale=settings["scale"], start_LoRA_step=settings["start"],
        lora_name="style_weights", image=inv_latent,
    ).images[0]
    result_path = output / settings["folder"] / (case["id"] + ".png")
    image.save(result_path)
    record = dict(result=str(result_path.relative_to(output)), result_size=list(image.size),
                  latent=str(latent_path.relative_to(output)),
                  editing_scheduler_class=type(pipe.scheduler).__name__,
                  editing_scheduler_config=dict(pipe.scheduler.config))
    del pipe, vae, inv_latent
    gc.collect()
    torch.cuda.empty_cache()
    return record


def generate(args, root, output):
    weights = dict(digital_art=resolve(root, args.art_lora), painting=resolve(root, args.painting_lora))
    for path in list(weights.values()) + [resolve(root, case["path"]) for case in CASES]:
        if not path.is_file():
            raise FileNotFoundError(path)
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = str(args.cache_dir)
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("请先启动 GPU 模式")
    output.mkdir(parents=True, exist_ok=False)
    for folder in ["01_originals", "02_inputs", "03_inversion_latents", "04_digital_art", "05_painting"]:
        (output / folder).mkdir()
    config = dict(
        status="preparing", model=MODEL, vae=VAE, seed=SEED, steps=STEPS, cfg=CFG,
        scheduler="DDIM", edit_precision="float16", preprocessing="keep_aspect_long_edge",
        input_long_edge=args.long_edge, input_size_multiple=8,
        styles=STYLES, cases=[dict(case) for case in CASES],
        weights={key: str(value) for key, value in weights.items()},
        renoise=dict(num_renoise_steps=1, inversion_max_step=1, perform_noise_correction=False),
        generated=0, inverted=0, results=[], versions={},
    )
    for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]:
        try:
            config["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            config["versions"][name] = "unknown"
    save_config(output, config)
    try:
        for case in config["cases"]:
            source = resolve(root, case["path"])
            copied = output / "01_originals" / (case["id"] + source.suffix.lower())
            shutil.copy2(source, copied)
            case["absolute_source"] = str(source)
            with Image.open(source) as image:
                case["original_size"] = list(image.size)
            prepared = output / "02_inputs" / (case["id"] + ".png")
            image = prepare_image(source, args.long_edge)
            image.save(prepared)
            case["input_size"] = list(image.size)
            case["input_file"] = str(prepared.relative_to(output))
            case["absolute_input"] = str(prepared)
            for style in case["styles"]:
                print(f"生成：{case['id']} / {style}", flush=True)
                result = edit_case(case, STYLES[style], weights[style], args, output)
                config["results"].append(dict(case=case["id"], style=style, **result))
                config["generated"] += 1
                config["inverted"] += 1
                config["status"] = "generating"
                save_config(output, config)
        config["status"] = "complete"
    except BaseException as error:
        config.update(status="failed", error=str(error))
        raise
    finally:
        save_config(output, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub")))
    parser.add_argument("--art-lora", type=Path, default=Path("example_loras/lora-dog-digital-art-style.safetensors"))
    parser.add_argument("--painting-lora", type=Path, default=Path("example_loras/lora-man-painting-style.safetensors"))
    parser.add_argument("--display-height", type=int, default=512, help="拼图中每行图片的显示高度")
    parser.add_argument("--long-edge", type=int, default=1024, help="输入长边目标尺寸，需为 8 的倍数")
    parser.add_argument("--fp16", action="store_true", default=True, help="使用 FP16 编辑")
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args()
    if args.display_height < 1:
        parser.error("显示高度必须为正数")
    if args.long_edge < 64 or args.long_edge % 8:
        parser.error("输入长边需至少为 64，且为 8 的倍数")
    if args.layout_only and args.output_dir is None:
        parser.error("--layout-only 需要指定 --output-dir")
    root = args.project_root.resolve()
    args.cache_dir = resolve(root, args.cache_dir)
    output = resolve(root, args.output_dir) if args.output_dir else (
        root / "test_outputs/A3" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not args.layout_only:
        if output.exists():
            parser.error(f"目录已存在，请选择新的输出目录：{output}")
        print(f"输出目录：{output}", flush=True)
        generate(args, root, output)
    build_layout(output, args.display_height)


if __name__ == "__main__":
    main()
