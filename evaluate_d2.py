"""D2：普通 LoRA 与 Style Guidance，对狗、马各测试一个种子。"""

import json
import evaluation_common as ec

PROMPTS = [("D2-1_dog","A photo of a dog"),("D2-2_horse","A photo of a horse")]
GROUPS = ["01_base_sdxl","02_ordinary_lora_0p5","03_ordinary_lora_1p0",
          "04_style_guidance_2","05_style_guidance_4","06_style_guidance_6"]


def main():
    parser = ec.parser(__doc__,metrics=True)
    parser.add_argument("--weight",default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    args = parser.parse_args()
    root,output = ec.locations(args,"D2")
    if args.dry_run:
        print(json.dumps(dict(prompts=PROMPTS,groups=GROUPS,seed=1234123,weight=args.weight),ensure_ascii=False,indent=2))
        return
    if not args.layout_only and not args.metrics_only:
        weight = ec.resolve(root,args.weight)
        if not weight.is_file():
            raise FileNotFoundError(weight)
        ec.setup(root,args.cache_dir)
        meta = dict(experiment="D2",seed=1234123,steps=50,cfg=5.0,weight=str(weight),
                    prompts=[dict(id=key,prompt=text) for key,text in PROMPTS])
        def action():
            pipe = ec.load_text(args.cache_dir,[(weight,"style_weights")])
            for key,prompt in PROMPTS:
                for folder,strength in zip(GROUPS[3:],[2.0,4.0,6.0]):
                    ec.save_image(ec.single(pipe,prompt,scale=strength),output/folder/(key+".png"))
                ec.save_image(ec.single(pipe,prompt,mode="base"),output/GROUPS[0]/(key+".png"))
            del pipe
            ec.release()
            # 普通 LoRA 使用完整提示词和原生 CFG 推理。
            import torch
            pipe = ec.load_text(args.cache_dir,[(weight,"style_weights")],native=True)
            for folder,scale in zip(GROUPS[1:3],[0.5,1.0]):
                for key,prompt in PROMPTS:
                    pipe.set_adapters(["style_weights"],scale)
                    torch.manual_seed(1234123)
                    image = pipe(prompt=f"{prompt} {ec.STYLE}",num_inference_steps=50,guidance_scale=5.0).images[0]
                    ec.save_image(image,output/folder/(key+".png"))
            del pipe
            ec.release()
            for key,prompt in PROMPTS:
                for folder in GROUPS[1:]:
                    meta["metric_pairs"].append(dict(content_id=key,prompt=prompt,seed=1234123,setting=folder,
                        reference=f"{GROUPS[0]}/{key}.png",result=f"{folder}/{key}.png"))
        ec.run(output,meta,action)
    if not args.metrics_only:
        meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
        # 每行一个内容，每列一种推理设置。
        rows = [[output/folder/(row["id"]+".png") for folder in GROUPS] for row in meta["prompts"]]
        ec.stitch(rows,output/"07_comparisons/D2_all_comparison.png",args.display_height)
        ec.stitch([[row[i] for i in [0,3,4,5]] for row in rows],output/"07_comparisons/D2_style_strength_comparison.png",args.display_height)
    if not args.layout_only and not args.skip_dreamsim:
        ec.score(args,output)
    print(f"D2：{output}")


if __name__ == "__main__":
    main()
