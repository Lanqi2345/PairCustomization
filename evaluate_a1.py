"""A1：基础图、纯文本风格图、LoRA 风格图，输出三行五列拼图。

python evaluate_a1.py
python evaluate_a1.py --layout-only --output-dir test_outputs/A1/运行目录
"""

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from PIL import Image


PROMPTS = [
    ("A1-1_dog", "A photo of a dog"),
    ("A1-2_cat", "A photo of a cat"),
    ("A1-3_horse", "A photo of a horse"),
    ("A1-4_dog_beach", "A photo of a dog sitting on a beach at sunset"),
    ("A1-5_valley", "A photo of a valley"),
]
STYLE = "in digital art style"
GROUPS = ["01_base_sdxl", "02_text_only_style", "03_official_lora"]


def save_config(output, config):
    (output / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def build_layout(output):
    """原图直接拼接：三行对应三种设置，五列对应五条提示词。"""
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    prompts = config["prompts"]
    if len(prompts) != 5:
        raise ValueError("A1 拼图需要五条提示词的结果")
    with Image.open(output / GROUPS[0] / (prompts[0]["id"] + ".png")) as image:
        width, height = image.size
    sheet = Image.new("RGB", (5 * width, 3 * height))
    for row, folder in enumerate(GROUPS):
        for column, item in enumerate(prompts):
            with Image.open(output / folder / (item["id"] + ".png")) as image:
                if image.size != (width, height):
                    raise ValueError("所有结果图片尺寸必须一致")
                sheet.paste(image.convert("RGB"), (column * width, row * height))
    target = output / "04_comparisons"
    target.mkdir(exist_ok=True)
    sheet.save(target / "A1_all_comparison.png")
    print(f"拼图：{target / 'A1_all_comparison.png'}", flush=True)


def run_generation(args, root, output):
    import torch
    from diffusers import AutoencoderKL

    os.chdir(root)
    sys.path.insert(0, str(root))
    from modules import StableDiffusionXLPipelineLoraGuidance

    if not torch.cuda.is_available():
        raise RuntimeError("请先启动 GPU 模式")
    weight = (root / args.lora_path).resolve()
    if not weight.is_file():
        raise FileNotFoundError(weight)
    output.mkdir(parents=True, exist_ok=False)
    for folder in GROUPS:
        (output / folder).mkdir()
    config = dict(
        status="loading", model=args.model, vae=args.vae, lora_path=str(weight),
        seed=args.seed, steps=args.steps, cfg=args.cfg, style=STYLE,
        style_guidance=4.0, adapter_scale=1.0,
        precision="float16" if args.fp16 else "float32",
        noise="Pipeline default; torch.manual_seed before each call; no explicit latents or generator",
        prompts=[dict(id=key, prompt=prompt) for key, prompt in PROMPTS], generated=0,
    )
    config["versions"] = {}
    for name in ["torch", "diffusers", "transformers", "peft", "Pillow"]:
        try:
            config["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            config["versions"][name] = "unknown"
    save_config(output, config)
    try:
        vae = AutoencoderKL.from_pretrained(args.vae, cache_dir=str(args.cache_dir), subfolder=None)
        pipe = StableDiffusionXLPipelineLoraGuidance.from_pretrained(
            args.model, vae=vae, cache_dir=str(args.cache_dir))
        if args.fp16:
            pipe.to(device="cuda", dtype=torch.float16)
        else:
            pipe.to("cuda")
        pipe.load_lora_weights(str(weight), adapter_name="style_weights")
        config.update(status="generating", scheduler_class=type(pipe.scheduler).__name__,
                      scheduler_config=dict(pipe.scheduler.config))
        save_config(output, config)

        for image_id, prompt in PROMPTS:
            # 风格图沿用 evaluate.py 的调用方式。
            pipe.set_adapters(["style_weights"], 1)
            torch.manual_seed(args.seed)
            image = pipe(
                prompt=prompt, lora_prompt_add_on=STYLE,
                num_inference_steps=args.steps, guidance_scale=args.cfg,
                lora_guidance_scale=4.0, start_LoRA_step=800,
                lora_name="style_weights",
            ).images[0]
            image.save(output / "03_official_lora" / (image_id + ".png"))
            config["generated"] += 1
            save_config(output, config)

            # 基础图与纯文本风格图均关闭适配器及风格引导。
            pipe.set_adapters("style_weights", 0)
            for folder, text in [("01_base_sdxl", prompt),
                                 ("02_text_only_style", f"{prompt} {STYLE}")]:
                torch.manual_seed(args.seed)
                image = pipe(
                    prompt=text, lora_prompt_add_on=None,
                    num_inference_steps=args.steps, guidance_scale=args.cfg,
                    lora_guidance_scale=None, lora_name=None,
                ).images[0]
                image.save(output / folder / (image_id + ".png"))
                config["generated"] += 1
                config["width"], config["height"] = image.size
                save_config(output, config)
            print(f"已完成：{image_id}", flush=True)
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
    parser.add_argument("--lora-path", type=Path, default=Path("example_loras/lora-dog-digital-art-style.safetensors"))
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--vae", default="madebyollin/sdxl-vae-fp16-fix")
    parser.add_argument("--seed", type=int, default=1234123)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=5.0)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                        help="默认使用 FP16；--no-fp16 使用默认加载精度")
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("生成步数必须为正数")
    if args.layout_only and args.output_dir is None:
        parser.error("--layout-only 需要指定 --output-dir")
    root = args.project_root.resolve()
    args.cache_dir = (root / args.cache_dir.expanduser()).resolve()
    output = (root / args.output_dir).resolve() if args.output_dir else (
        root / "test_outputs/A1" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not args.layout_only:
        if output.exists():
            parser.error(f"目录已存在，请选择新的输出目录：{output}")
        print(f"输出目录：{output}", flush=True)
        run_generation(args, root, output)
    build_layout(output)


if __name__ == "__main__":
    main()
