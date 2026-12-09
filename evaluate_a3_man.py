"""只重跑 A3 最后一张人物照片，复用其余结果并重新拼图。

python evaluate_a3_man.py --source-dir test_outputs/A3/原运行目录 --fp16
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys

from PIL import Image

import evaluate_a3 as a3


CASE_ID = "A3-6_man"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="之前完整 A3 结果的目录")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(os.environ.get("HF_HUB_CACHE", "/root/autodl-tmp/model-cache/huggingface/hub")))
    parser.add_argument("--art-lora", type=Path,
                        default=Path("example_loras/lora-dog-digital-art-style.safetensors"))
    parser.add_argument("--painting-lora", type=Path,
                        default=Path("example_loras/lora-man-painting-style.safetensors"))
    parser.add_argument("--prompt", help="新人物照片的英文内容描述；不填则沿用原提示词")
    parser.add_argument("--display-height", type=int, default=512)
    parser.add_argument("--fp16", action="store_true", default=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    source = a3.resolve(root, args.source_dir)
    output = a3.resolve(root, args.output_dir) if args.output_dir else (
        root / "test_outputs/A3_rerun_man" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if args.display_height < 1:
        parser.error("显示高度必须为正数")
    if output.exists() or output.is_relative_to(source):
        parser.error("输出目录必须是新的目录，且不能位于原结果目录内")
    config = json.loads((source / "run_config.json").read_text(encoding="utf-8"))
    expected = dict(model=a3.MODEL, vae=a3.VAE, seed=a3.SEED, steps=a3.STEPS,
                    cfg=a3.CFG, scheduler="DDIM", edit_precision="float16",
                    preprocessing="keep_aspect_long_edge", styles=a3.STYLES)
    for key, value in expected.items():
        if config.get(key) != value:
            parser.error(f"原 A3 的 {key} 与当前脚本不一致，请选择当前版本的 A3 结果")
    case = next(item for item in config["cases"] if item["id"] == CASE_ID)
    photo = a3.resolve(root, case["path"])
    weights = dict(digital_art=a3.resolve(root, args.art_lora),
                   painting=a3.resolve(root, args.painting_lora))
    for path in [photo, *weights.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    # 拼图需要其余四列的实际输入图和风格结果。
    for item in config["cases"]:
        if item["id"] == CASE_ID:
            continue
        paths = [source / item["input_file"]]
        paths += [source / config["styles"][style]["folder"] / (item["id"] + ".png")
                  for style in item["styles"]]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    args.cache_dir = a3.resolve(root, args.cache_dir)
    os.environ["HF_HUB_CACHE"] = os.environ["HUGGINGFACE_HUB_CACHE"] = str(args.cache_dir)
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("请先启动 GPU 模式")

    # 保存到新目录，原来的 A3 结果保留。
    shutil.copytree(source, output)
    case["absolute_source"] = str(photo)
    case["absolute_input"] = str(output / case["input_file"])
    if args.prompt:
        case["prompt"] = args.prompt
    shutil.copy2(photo, output / "01_originals" / (CASE_ID + photo.suffix.lower()))
    with Image.open(photo) as image:
        case["original_size"] = list(image.size)
    image = a3.prepare_image(photo, config["input_long_edge"])
    image.save(case["absolute_input"])
    case["input_size"] = list(image.size)
    for item in config["cases"]:
        item["absolute_input"] = str(output / item["input_file"])
    config["results"] = [record for record in config["results"] if record["case"] != CASE_ID]
    config.update(status="generating", source_run=str(source), rerun_case=CASE_ID,
                  generated=0, inverted=0, reused=len(config["results"]))
    config["weights"] = {key: str(value) for key, value in weights.items()}
    print(f"输出目录：{output}", flush=True)
    try:
        for style in case["styles"]:
            print(f"生成：{CASE_ID} / {style}", flush=True)
            result = a3.edit_case(case, config["styles"][style], weights[style], args, output)
            config["results"].append(dict(case=CASE_ID, style=style, **result))
            config["generated"] += 1
            config["inverted"] += 1
            a3.save_config(output, config)
        config["status"] = "complete"
    except BaseException as error:
        config.update(status="failed", error=str(error))
        raise
    finally:
        a3.save_config(output, config)
    a3.build_layout(output, args.display_height)


if __name__ == "__main__":
    main()
