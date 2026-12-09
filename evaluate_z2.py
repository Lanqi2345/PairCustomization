"""Z2：基础图、B1、Visual Sliders、DreamBooth LoRA。"""

import importlib.util
import json
import math
import sys
import evaluation_common as ec

PROMPTS = [("Z2-1_dog","A photo of a dog"),("Z2-2_cat","A photo of a cat")]
GROUPS = ["01_base_sdxl","02_ours_B1","03_concept_sliders","04_db_lora"]


def main():
    parser = ec.parser(__doc__,metrics=True)
    parser.add_argument("--ours-weight",default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    parser.add_argument("--sliders-weight",default="example_loras/Z2_sliders/sliders.safetensors")
    parser.add_argument("--db-weight",default="example_loras/Z2_db_lora/pytorch_lora_weights.safetensors")
    parser.add_argument("--sliders-repo",default="external/sliders")
    parser.add_argument("--sliders-scale",type=float,default=1.0)
    parser.add_argument("--db-scale",type=float,default=1.0)
    parser.add_argument("--precheck",action="store_true")
    args = parser.parse_args()
    if not all(math.isfinite(value) for value in [args.sliders_scale,args.db_scale]):
        parser.error("缩放系数必须为有限数值")
    root,output = ec.locations(args,"Z2_precheck" if args.precheck else "Z2")
    prompts = [("precheck_fox","A photo of a fox")] if args.precheck else PROMPTS
    if args.dry_run:
        print(json.dumps(dict(prompts=prompts,seed=1234123,db_scale=args.db_scale,sliders_scale=args.sliders_scale),ensure_ascii=False,indent=2))
        return
    if not args.layout_only and not args.metrics_only:
        weights = {key: ec.resolve(root,getattr(args,key+"_weight")) for key in ["ours","sliders","db"]}
        for path in weights.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        training = {}
        for key in ["sliders","db"]:
            record = json.loads((weights[key].parent/"Z2_training_config.json").read_text(encoding="utf-8"))
            if record.get("status") != "complete" or record.get("method") != key or record.get("model") != ec.MODEL or record.get("vae") != ec.VAE:
                raise ValueError(f"{key} 的训练配置不匹配或尚未完成")
            if record.get("weight_sha256") != ec.file_hash(weights[key]):
                raise ValueError(f"{key} 权重与训练记录不同")
            training[key] = record
        slider_source = ec.resolve(root,args.sliders_repo)/"trainscripts/imagesliders/lora.py"
        if not slider_source.is_file() or ec.file_hash(slider_source) != training["sliders"]["slider_lora_sha256"]:
            raise ValueError("Sliders 加载代码必须与训练时一致")
        pair = {key:root/"data/dog_digital_art_style"/path for key,path in [("content","real/dog.png"),("styled","styled/dog.png")]}
        for key,path in pair.items():
            if any(record["input_hashes"][key] != ec.file_hash(path) for record in training.values()):
                raise ValueError("基线训练图片对与当前图片不同")
        ec.setup(root,args.cache_dir)
        meta = dict(experiment="Z2",seed=1234123,steps=50,cfg=5.0,precheck=args.precheck,
                    weights={key:str(value) for key,value in weights.items()},training=training,
                    prompts=[dict(id=key,prompt=text) for key,text in prompts],
                    settings=dict(ours_guidance=4.0,db_scale=args.db_scale,sliders_scale=args.sliders_scale))
        def action():
            for key,path in pair.items():
                ec.input_copy(path,output/"00_training_pair"/(key+".png"))
            pipe = ec.load_text(args.cache_dir,[(weights["ours"],"style_weights")])
            for key,prompt in prompts:
                ec.save_image(ec.single(pipe,prompt),output/GROUPS[1]/(key+".png"))
                ec.save_image(ec.single(pipe,prompt,mode="base"),output/GROUPS[0]/(key+".png"))
            del pipe
            ec.release()
            import torch
            pipe = ec.load_text(args.cache_dir,[(weights["db"],"db_weights")],native=True)
            for key,prompt in prompts:
                pipe.set_adapters(["db_weights"],args.db_scale)
                torch.manual_seed(1234123)
                image = pipe(prompt=f"{prompt} {ec.STYLE}",num_inference_steps=50,guidance_scale=5.0).images[0]
                ec.save_image(image,output/GROUPS[3]/(key+".png"))
            del pipe
            ec.release()
            # Sliders 权重由其原始 LoRANetwork 加载。
            from safetensors.torch import load_file
            pipe = ec.load_text(args.cache_dir,native=True)
            spec = importlib.util.spec_from_file_location("_z2_sliders_lora",slider_source)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            record = training["sliders"]
            network = module.LoRANetwork(pipe.unet,rank=record["sliders_rank"],alpha=record["sliders_alpha"],
                                        multiplier=1.0,train_method=record["sliders_training_method"])
            network.load_state_dict(load_file(str(weights["sliders"])),strict=True)
            network.to(device="cuda",dtype=torch.float16).eval()
            network.set_lora_slider(args.sliders_scale)
            for key,prompt in prompts:
                torch.manual_seed(1234123)
                with network:
                    image = pipe(prompt=prompt,num_inference_steps=50,guidance_scale=5.0).images[0]
                ec.save_image(image,output/GROUPS[2]/(key+".png"))
            del network,pipe
            ec.release()
            if not args.precheck:
                for key,prompt in prompts:
                    for folder in GROUPS[1:]:
                        meta["metric_pairs"].append(dict(content_id=key,prompt=prompt,seed=1234123,setting=folder,
                            reference=f"{GROUPS[0]}/{key}.png",result=f"{folder}/{key}.png"))
        ec.run(output,meta,action)
    if not args.metrics_only:
        meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
        ec.stitch([[output/folder/(row["id"]+".png") for folder in GROUPS] for row in meta["prompts"]],
                  output/"05_comparisons/Z2_all_comparison.png",args.display_height)
        ec.stitch([[output/"00_training_pair/content.png",output/"00_training_pair/styled.png"]],
                  output/"05_comparisons/Z2_training_pair.png",args.display_height)
    meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    if args.metrics_only and meta.get("precheck"):
        raise ValueError("预检查结果不计算正式实验距离")
    if not args.layout_only and not args.skip_dreamsim and not meta.get("precheck"):
        ec.score(args,output)
    print(f"Z2：{output}")


if __name__ == "__main__":
    main()
