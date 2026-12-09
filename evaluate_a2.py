"""A2：狗、猫、猴子、学校的多风格测试，输出四行四列拼图。

python evaluate_a2.py --fp16
python evaluate_a2.py --layout-only --output-dir test_outputs/A2/运行目录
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
    ("A2-1_dog", "A photo of a dog"),
    ("A2-2_cat", "A photo of a cat"),
    ("A2-3_monkey", "A photo of a monkey"),
    ("A2-4_school", "A photo of a school"),
]
ART_NAME = "style_weights_digital_art"
PAINT_NAME = "style_weights_painting"
ART_PROMPT = "in digital art style"
PAINT_PROMPT = "in painting style"
GROUPS = ["01_base_sdxl", "02_digital_art", "03_painting", "04_both_styles"]


def save_config(output, config):
    (output / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def build_layout(output):
    """每行一种风格设置，每列一个内容，按原始像素拼接。"""
    config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    prompts = config["prompts"]
    if len(prompts) != 4:
        raise ValueError("A2 拼图需要四条提示词的结果")
    with Image.open(output / GROUPS[0] / (prompts[0]["id"] + ".png")) as image:
        width, height = image.size
    sheet = Image.new("RGB", (4 * width, 4 * height))
    for row, folder in enumerate(GROUPS):
        for column, item in enumerate(prompts):
            with Image.open(output / folder / (item["id"] + ".png")) as image:
                if image.size != (width, height):
                    raise ValueError("所有结果图片尺寸必须一致")
                sheet.paste(image.convert("RGB"), (column * width, row * height))
    target = output / "05_comparisons"
    target.mkdir(exist_ok=True)
    sheet.save(target / "A2_all_comparison.png")
    print(f"拼图：{target / 'A2_all_comparison.png'}", flush=True)


def generate(args, root, output):
    import torch
    from diffusers import AutoencoderKL

    os.chdir(root)
    sys.path.insert(0, str(root))
    from modules import StableDiffusionXLPipelineLoraGuidance

    if not torch.cuda.is_available():
        raise RuntimeError("请先启动 GPU 模式")
    weights = [(root / path).resolve() for path in [args.art_lora, args.painting_lora]]
    for path in weights:
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    for folder in GROUPS:
        (output / folder).mkdir()
    config = dict(
        status="loading", model=args.model, vae=args.vae,
        art_lora=str(weights[0]), painting_lora=str(weights[1]),
        seed=args.seed, steps=args.steps, cfg=args.cfg,
        precision="float16" if args.fp16 else "float32",
        digital_art_prompt=ART_PROMPT, painting_prompt=PAINT_PROMPT,
        single_style_guidance=5.5, mixed_style_guidance=[4.5, 4.5], mixed_start_LoRA_step=800,
        noise="Pipeline default; torch.manual_seed before each call; no explicit latents or generator",
        no_style_adapter_reset=False,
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
        pipe.load_lora_weights(str(weights[0]), adapter_name=ART_NAME)
        pipe.load_lora_weights(str(weights[1]), adapter_name=PAINT_NAME)
        config.update(status="generating", scheduler_class=type(pipe.scheduler).__name__,
                      scheduler_config=dict(pipe.scheduler.config))
        save_config(output, config)

        def save_image(image, folder, image_id):
            image.save(output / folder / (image_id + ".png"))
            config["generated"] += 1
            config["width"], config["height"] = image.size
            save_config(output, config)

        for image_id, prompt in PROMPTS:
            # 混合风格。
            torch.manual_seed(args.seed)
            image = pipe(
                prompt=prompt, lora_prompt_add_on=[ART_PROMPT, PAINT_PROMPT],
                num_inference_steps=args.steps, guidance_scale=args.cfg,
                lora_guidance_scale=[4.5, 4.5], start_LoRA_step=800,
                lora_name=[ART_NAME, PAINT_NAME],
            ).images[0]
            save_image(image, "04_both_styles", image_id)

            # 数字艺术风格。
            pipe.set_adapters(ART_NAME, 0)
            pipe.set_adapters(PAINT_NAME, 0)
            torch.manual_seed(args.seed)
            image = pipe(
                prompt=prompt, lora_prompt_add_on=ART_PROMPT,
                num_inference_steps=args.steps, guidance_scale=args.cfg,
                lora_guidance_scale=5.5, lora_name=ART_NAME,
            ).images[0]
            save_image(image, "02_digital_art", image_id)

            # 绘画风格。
            pipe.set_adapters(ART_NAME, 0)
            pipe.set_adapters(PAINT_NAME, 0)
            torch.manual_seed(args.seed)
            image = pipe(
                prompt=prompt, lora_prompt_add_on=PAINT_PROMPT,
                num_inference_steps=args.steps, guidance_scale=args.cfg,
                lora_guidance_scale=5.5, lora_name=PAINT_NAME,
            ).images[0]
            save_image(image, "03_painting", image_id)

            # 无风格调用；适配器状态沿用上一轮绘画调用。
            torch.manual_seed(args.seed)
            image = pipe(
                prompt=prompt, lora_prompt_add_on=None,
                num_inference_steps=args.steps, guidance_scale=args.cfg,
                lora_guidance_scale=None, lora_name=None,
            ).images[0]
            save_image(image, "01_base_sdxl", image_id)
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
    parser.add_argument("--art-lora", type=Path, default=Path("example_loras/lora-dog-digital-art-style.safetensors"))
    parser.add_argument("--painting-lora", type=Path, default=Path("example_loras/lora-man-painting-style.safetensors"))
    parser.add_argument("--model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--vae", default="madebyollin/sdxl-vae-fp16-fix")
    parser.add_argument("--seed", type=int, default=1234123)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=7.5)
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
        root / "test_outputs/A2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not args.layout_only:
        if output.exists():
            parser.error(f"目录已存在，请选择新的输出目录：{output}")
        print(f"输出目录：{output}", flush=True)
        generate(args, root, output)
    build_layout(output)


if __name__ == "__main__":
    main()
