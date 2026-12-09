"""D1：基础图、正交消融权重、B1 完整权重。"""

import json
import evaluation_common as ec

PROMPTS = [("D1-1_dog","A photo of a dog"),("D1-2_horse","A photo of a horse"),("D1-3_cat","A photo of a cat")]
GROUPS = ["01_base_sdxl","02_no_cross_orthogonal","03_full_B1"]


def main():
    parser = ec.parser(__doc__)
    parser.add_argument("--ablation-weight",default="example_loras/D1_no_cross_orthogonal/pytorch_lora_weights.safetensors")
    parser.add_argument("--full-weight",default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    args = parser.parse_args()
    root,output = ec.locations(args,"D1")
    if args.dry_run:
        print(json.dumps(dict(prompts=PROMPTS,seed=1234123,weights=[args.ablation_weight,args.full_weight]),ensure_ascii=False,indent=2))
        return
    if not args.layout_only:
        ablation,full = [ec.resolve(root,p) for p in [args.ablation_weight,args.full_weight]]
        if ablation == full:
            raise ValueError("消融和完整模型必须使用不同权重")
        for path in [ablation,full]:
            if not path.is_file():
                raise FileNotFoundError(path)
        audit = json.loads((ablation.parent/"D1_orthogonality_audit.json").read_text(encoding="utf-8"))
        training = json.loads((ablation.parent/"D1_training_config.json").read_text(encoding="utf-8"))
        if training.get("status") != "complete" or audit.get("mode") != "independent_frozen_subspaces" or audit.get("optimizer",{}).get("down_matrices_in_optimizer") != 0:
            raise ValueError("需要已完成并通过核验的 D1 消融训练")
        ec.setup(root,args.cache_dir)
        meta = dict(experiment="D1",seed=1234123,steps=50,cfg=5.0,style_guidance=4.0,
                    weights=dict(ablation=str(ablation),full_B1=str(full)),ablation_audit=audit,
                    prompts=[dict(id=key,prompt=text) for key,text in PROMPTS])
        def action():
            pipe = ec.load_text(args.cache_dir,[(full,"style_weights")])
            for key,prompt in PROMPTS:
                ec.save_image(ec.single(pipe,prompt),output/GROUPS[2]/(key+".png"))
                ec.save_image(ec.single(pipe,prompt,mode="base"),output/GROUPS[0]/(key+".png"))
            del pipe
            ec.release()
            pipe = ec.load_text(args.cache_dir,[(ablation,"style_weights")])
            for key,prompt in PROMPTS:
                ec.save_image(ec.single(pipe,prompt),output/GROUPS[1]/(key+".png"))
            del pipe
            ec.release()
        ec.run(output,meta,action)
    meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    ec.stitch([[output/folder/(row["id"]+".png") for row in meta["prompts"]] for folder in GROUPS],
              output/"04_comparisons/D1_all_comparison.png",args.display_height)
    print(f"D1：{output}")


if __name__ == "__main__":
    main()
