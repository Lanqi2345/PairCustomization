"""E：真实照片重建、风格强度和加入时间。"""

import json
import shutil
from PIL import Image
import evaluation_common as ec

CASES = [
    dict(id="E1_cat", path="data/realimage/cat.jpg",
         prompt="A photo of a tabby cat sitting on a paved path outdoors"),
    dict(id="E2_dog", path="data/realimage/dog.jpg",
         prompt="A photo of a golden retriever puppy with its head tilted"),
    dict(id="E3_scenery", path="data/realimage/scenery.jpg",
         prompt="A photo of snow-capped mountains, a pine forest and a grassy meadow with white yurts and grazing horses"),
]
SETTINGS = [
    dict(id="E-0", folder="04_E0_strength0_start1000", scale=0.0, start=1000),
    dict(id="E-a", folder="05_Ea_strength2_start1000", scale=2.0, start=1000),
    dict(id="E-b", folder="06_Eb_strength4_start1000", scale=4.0, start=1000),
    dict(id="E-c", folder="07_Ec_strength6_start1000", scale=6.0, start=1000),
    dict(id="E-d", folder="08_Ed_strength4_start800", scale=4.0, start=800),
    dict(id="E-e", folder="09_Ee_strength4_start600", scale=4.0, start=600),
    dict(id="E-f", folder="10_Ef_strength6_start600", scale=6.0, start=600),
]


def prepare_image(path, long_edge):
    """按 A3 的方式等比缩放，宽高取为 8 的倍数，不裁剪。"""
    with Image.open(path) as image:
        scale = long_edge / max(image.size)
        size = tuple(max(8, round(length * scale / 8) * 8) for length in image.size)
        return image.copy() if image.size == size else image.resize(size, Image.Resampling.LANCZOS)


def main():
    parser = ec.parser(__doc__,metrics=True)
    parser.add_argument("--lora-path",default="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors")
    parser.add_argument("--long-edge",type=int,default=1024,help="输入长边目标尺寸，需为 8 的倍数")
    args = parser.parse_args()
    if args.long_edge < 64 or args.long_edge % 8:
        parser.error("输入长边需至少为 64，且为 8 的倍数")
    root,output = ec.locations(args,"E")
    if args.dry_run:
        print(json.dumps(dict(cases=CASES,settings=SETTINGS,seed=7865,weight=args.lora_path,
                             input_long_edge=args.long_edge,expected_inversions=3,expected_results=21),ensure_ascii=False,indent=2))
        return
    if not args.layout_only and not args.metrics_only:
        weight = ec.resolve(root,args.lora_path)
        for path in [weight]+[root/case["path"] for case in CASES]:
            if not path.is_file():
                raise FileNotFoundError(path)
        ec.setup(root,args.cache_dir)
        meta = dict(experiment="E",seed=7865,steps=50,cfg=5.0,weight=str(weight),
                    cases=[dict(case) for case in CASES],settings=SETTINGS,
                    preprocessing="keep_aspect_long_edge",input_long_edge=args.long_edge,
                    input_size_multiple=8,inverted=0,generated=0)
        def action():
            import torch
            for case in meta["cases"]:
                key,prompt = case["id"],case["prompt"]
                source = root/case["path"]
                original = output/"01_originals"/(key+source.suffix.lower())
                original.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,original)
                with Image.open(source) as image:
                    case["original_size"] = list(image.size)
                prepared = prepare_image(source,args.long_edge)
                input_path = output/"02_inputs"/(key+".png")
                ec.save_image(prepared,input_path)
                case.update(input_size=list(prepared.size),input_file=str(input_path.relative_to(output)))
                latent = ec.invert(input_path,prompt)
                path = output/"03_inversion_latents"/(key+".pt")
                path.parent.mkdir(parents=True,exist_ok=True)
                torch.save(latent.detach().cpu(),path)
                meta["inverted"] += 1
                pipe = ec.load_real(args.cache_dir,weight)
                for setting in SETTINGS:
                    # 参数对照共用同一次反演的起点，各自使用独立副本。
                    image = ec.edit(pipe,latent.clone(),prompt,scale=setting["scale"],start=setting["start"])
                    result = f"{setting['folder']}/{key}.png"
                    ec.save_image(image,output/result)
                    meta["metric_pairs"].append(dict(content_id=key,prompt=prompt,seed=7865,setting=setting["id"],
                        style_strength=setting["scale"],start_timestep=setting["start"],reference=f"02_inputs/{key}.png",result=result))
                    meta["generated"] += 1
                del pipe,latent
                ec.release()
        ec.run(output,meta,action)
    if not args.metrics_only:
        meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
        for title,indices in [("strength",[0,1,2,3]),("start_timestep",[2,4,5,6])]:
            rows = [[output/"02_inputs"/(case["id"]+".png") for case in meta["cases"]]]
            rows += [[output/meta["settings"][i]["folder"]/(case["id"]+".png") for case in meta["cases"]] for i in indices]
            ec.stitch(rows,output/"11_comparisons"/f"E_{title}_all.png",args.display_height)
    if not args.layout_only and not args.skip_dreamsim:
        ec.score(args,output)
    print(f"E：{output}")


if __name__ == "__main__":
    main()
