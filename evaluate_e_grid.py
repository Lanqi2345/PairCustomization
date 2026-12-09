"""狗、风景分别生成风格强度与 start_LoRA_step 的四行五列拼图。

python evaluate_e_grid.py --fp16
"""

import json
import shutil
from PIL import Image
import evaluation_common as ec


CASES = [
    dict(id="dog", path="data/realimage/dog.jpg",
         prompt="A photo of a golden retriever puppy with its head tilted"),
    dict(id="scenery", path="data/realimage/scenery.jpg",
         prompt="A photo of snow-capped mountains, a pine forest and a grassy meadow with white yurts and grazing horses"),
]
SCALES = [0.0, 2.0, 4.0, 6.0]
STARTS = [200, 400, 600, 800, 1000]


def prepare_image(path, long_edge):
    """与 A3 一致：等比缩放，宽高取为 8 的倍数，不裁剪。"""
    with Image.open(path) as image:
        scale = long_edge / max(image.size)
        size = tuple(max(8, round(length * scale / 8) * 8) for length in image.size)
        return image.copy() if image.size == size else image.resize(size, Image.Resampling.LANCZOS)


def result_path(case_id, scale, start):
    return f"04_results/{case_id}/strength_{scale:g}/start_{start}.png"


def build_layout(output, height):
    meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    for case in meta["cases"]:
        rows = [[output/result_path(case["id"], scale, start) for start in meta["start_timesteps"]]
                for scale in meta["style_strengths"]]
        target = output/"05_comparisons"/(case["id"]+"_comparison.png")
        ec.stitch(rows, target, height)
        print(f"拼图：{target}", flush=True)


def main():
    parser = ec.parser(__doc__)
    parser.add_argument("--lora-path", default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    parser.add_argument("--long-edge", type=int, default=1024)
    args = parser.parse_args()
    if args.long_edge < 64 or args.long_edge % 8:
        parser.error("输入长边需至少为 64，且为 8 的倍数")
    root, output = ec.locations(args, "E_grid")
    if args.dry_run:
        print(json.dumps(dict(cases=CASES, style_strengths=SCALES, start_timesteps=STARTS,
                             weight=args.lora_path, seed=7865, input_long_edge=args.long_edge,
                             expected_inversions=2, expected_results=40), ensure_ascii=False, indent=2))
        return
    if not args.layout_only:
        weight = ec.resolve(root, args.lora_path)
        for path in [weight]+[root/case["path"] for case in CASES]:
            if not path.is_file():
                raise FileNotFoundError(path)
        ec.setup(root, args.cache_dir)
        meta = dict(experiment="E_grid", seed=7865, steps=50, cfg=5.0,
                    weight=str(weight), style=ec.STYLE, adapter_scale=1.0,
                    cases=[dict(case) for case in CASES], style_strengths=SCALES, start_timesteps=STARTS,
                    preprocessing="keep_aspect_long_edge", input_long_edge=args.long_edge,
                    input_size_multiple=8, inverted=0, generated=0)

        def action():
            import torch
            for case in meta["cases"]:
                key, prompt = case["id"], case["prompt"]
                source = root/case["path"]
                original = output/"01_originals"/(key+source.suffix.lower())
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, original)
                with Image.open(source) as image:
                    case["original_size"] = list(image.size)
                image = prepare_image(source, args.long_edge)
                input_path = output/"02_inputs"/(key+".png")
                ec.save_image(image, input_path)
                case.update(input_size=list(image.size), input_file=str(input_path.relative_to(output)))
                latent = ec.invert(input_path, prompt)
                latent_path = output/"03_inversion_latents"/(key+".pt")
                latent_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(latent.detach().cpu(), latent_path)
                meta["inverted"] += 1
                pipe = ec.load_real(args.cache_dir, weight)
                for scale in SCALES:
                    for start in STARTS:
                        print(f"生成：{key} / 强度 {scale:g} / start {start}", flush=True)
                        # 所有参数组合使用同一次反演潜变量的独立副本。
                        image = ec.edit(pipe, latent.clone(), prompt, scale=scale, start=start)
                        ec.save_image(image, output/result_path(key, scale, start))
                        meta["generated"] += 1
                del pipe, latent
                ec.release()

        ec.run(output, meta, action)
    build_layout(output, args.display_height)
    print(f"E 网格测试：{output}")


if __name__ == "__main__":
    main()
