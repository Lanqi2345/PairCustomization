"""D1 人物绘画：基础图、正交消融、完整方法，三行三列。

python evaluate_d1_man_painting.py --fp16
"""

import json
import evaluation_common as ec


PROMPTS = [("D1-1_dog", "A photo of a dog"), ("D1-2_horse", "A photo of a horse"),
           ("D1-3_cat", "A photo of a cat")]
STYLE = "in painting style"
GROUPS = ["01_base_sdxl", "02_no_cross_orthogonal", "03_full_method"]


def main():
    parser = ec.parser(__doc__)
    parser.add_argument("--training-root", default="example_loras/D1_man_painting")
    args = parser.parse_args()
    root, output = ec.locations(args, "D1_man_painting")
    training_root = ec.resolve(root, args.training_root)
    weights = {key: training_root/key/"pytorch_lora_weights.safetensors" for key in ["full", "ablation"]}
    if args.dry_run:
        print(json.dumps(dict(prompts=PROMPTS, style=STYLE, seed=1234123,
                             weights={key: str(path) for key, path in weights.items()}), ensure_ascii=False, indent=2))
        return
    if not args.layout_only:
        records = {}
        for key, path in weights.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            record = json.loads((training_root/(key+"_training_config.json")).read_text(encoding="utf-8"))
            if record.get("status") != "complete" or record.get("weight_sha256") != ec.file_hash(path):
                raise ValueError(f"{key} 训练未完成，或权重与记录不一致")
            records[key] = record
        if any(records["full"].get(key) != records["ablation"].get(key)
               for key in ["configuration", "input_hashes", "source_sha256", "gradient_checkpointing"]):
            raise ValueError("完整方法与消融必须使用相同的训练数据及参数")
        audit = json.loads((training_root/"ablation/D1_orthogonality_audit.json").read_text(encoding="utf-8"))
        training = json.loads((training_root/"ablation/D1_training_config.json").read_text(encoding="utf-8"))
        if training.get("status") != "complete" or audit.get("mode") != "independent_frozen_subspaces" or audit.get("optimizer", {}).get("down_matrices_in_optimizer") != 0:
            raise ValueError("需要已完成并通过核验的 D1 消融训练")
        ec.setup(root, args.cache_dir)
        meta = dict(experiment="D1_man_painting", seed=1234123, steps=50, cfg=5.0,
                    style=STYLE, style_guidance=4.0, adapter_scale=1.0, start_LoRA_step=800,
                    weights={key: str(path) for key, path in weights.items()}, ablation_audit=audit,
                    training=records, prompts=[dict(id=key, prompt=text) for key, text in PROMPTS])

        def action():
            pipe = ec.load_text(args.cache_dir, [(weights["full"], "style_weights")])
            for key, prompt in PROMPTS:
                ec.save_image(ec.single(pipe, prompt, style=STYLE), output/GROUPS[2]/(key+".png"))
                ec.save_image(ec.single(pipe, prompt, style=STYLE, mode="base"), output/GROUPS[0]/(key+".png"))
            del pipe
            ec.release()
            pipe = ec.load_text(args.cache_dir, [(weights["ablation"], "style_weights")])
            for key, prompt in PROMPTS:
                ec.save_image(ec.single(pipe, prompt, style=STYLE), output/GROUPS[1]/(key+".png"))
            del pipe
            ec.release()

        ec.run(output, meta, action)
    meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    rows = [[output/folder/(item["id"]+".png") for item in meta["prompts"]] for folder in GROUPS]
    ec.stitch(rows, output/"04_comparisons/D1_man_painting_comparison.png", args.display_height)
    print(f"D1 人物绘画：{output}")


if __name__ == "__main__":
    main()
