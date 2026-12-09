"""用 C 原版和 v2 的四份风格权重测试狗、猫、马。

python evaluate_c_four_weights.py --fp16
"""

import json
import evaluation_common as ec


PROMPTS = [("01_dog", "A photo of a dog"), ("02_cat", "A photo of a cat"),
           ("03_horse", "A photo of a horse")]
WEIGHTS = {
    "B2": dict(folder="01_B2_poster", style="in vintage poster style", text_folder="poster",
               weight="example_loras/tram_poster_style/pytorch_lora_weights.safetensors"),
    "B3": dict(folder="02_B3_ink", style="in traditional Chinese ink painting style", text_folder="ink",
               weight="example_loras/wash_drawing_style/pytorch_lora_weights.safetensors"),
    "B2_v2": dict(folder="03_B2_v2_poster", style="in vintage poster style", text_folder="poster",
                  weight="example_loras/tram_poster_style_v2/pytorch_lora_weights.safetensors"),
    "B3_v2": dict(folder="04_B3_v2_ink", style="in traditional Chinese ink painting style", text_folder="ink",
                  weight="example_loras/wash_drawing_style_v2/pytorch_lora_weights.safetensors"),
}


def build_layout(output, height):
    meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    base = [output/"00_shared/base"/(item["id"]+".png") for item in meta["prompts"]]
    overview = [base]
    for settings in meta["weights"].values():
        text = [output/"00_shared/text_only"/settings["text_folder"]/(item["id"]+".png")
                for item in meta["prompts"]]
        styled = [output/settings["folder"]/"results"/(item["id"]+".png") for item in meta["prompts"]]
        ec.stitch([base, text, styled], output/settings["folder"]/"comparison.png", height)
        overview.append(styled)
    ec.stitch(overview, output/"05_comparisons/all_weights.png", height)


def main():
    parser = ec.parser(__doc__)
    args = parser.parse_args()
    root, output = ec.locations(args, "C_four_weights")
    if args.dry_run:
        print(json.dumps(dict(prompts=PROMPTS, weights=WEIGHTS, seed=1234123,
                             expected_results=21), ensure_ascii=False, indent=2))
        return
    if not args.layout_only:
        weights = {key: ec.resolve(root, settings["weight"]) for key, settings in WEIGHTS.items()}
        for path in weights.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        ec.setup(root, args.cache_dir)
        meta = dict(experiment="C_four_weights", seed=1234123, steps=50, cfg=5.0,
                    style_guidance=4.0, adapter_scale=1.0, start_LoRA_step=800,
                    prompts=[dict(id=key, prompt=prompt) for key, prompt in PROMPTS],
                    weights={key: dict(settings, weight=str(weights[key])) for key, settings in WEIGHTS.items()},
                    generated=0)

        def action():
            for key, settings in WEIGHTS.items():
                print(f"测试权重：{key}", flush=True)
                pipe = ec.load_text(args.cache_dir, [(weights[key], "style_weights")])
                for content_id, prompt in PROMPTS:
                    # 基础图和相同的纯文本风格图在四组之间共用。
                    targets = [
                        ("style", output/settings["folder"]/"results"/(content_id+".png")),
                        ("base", output/"00_shared/base"/(content_id+".png")),
                        ("text", output/"00_shared/text_only"/settings["text_folder"]/(content_id+".png")),
                    ]
                    for mode, target in targets:
                        if target.is_file():
                            continue
                        image = ec.single(pipe, prompt, style=settings["style"], mode=mode)
                        ec.save_image(image, target)
                        meta["generated"] += 1
                del pipe
                ec.release()

        ec.run(output, meta, action)
    build_layout(output, args.display_height)
    print(f"四权重测试：{output}")


if __name__ == "__main__":
    main()
