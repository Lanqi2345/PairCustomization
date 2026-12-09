"""简单水墨狗：基础图、纯文本风格图、自训练风格图。"""

import json
import evaluation_common as ec

PROMPTS = [("01_dog","A photo of a dog"),("02_cat","A photo of a cat"),("03_horse","A photo of a horse")]
STYLE = "in traditional Chinese ink painting style"
GROUPS = ["01_base_sdxl","02_text_only_style","03_trained_ink"]


def main():
    parser = ec.parser(__doc__)
    parser.add_argument("--lora-path",default="example_loras/dog_ink_style_simple/pytorch_lora_weights.safetensors")
    args = parser.parse_args()
    root,output = ec.locations(args,"simple_ink")
    if args.dry_run:
        print(json.dumps(dict(prompts=PROMPTS,style=STYLE,weight=args.lora_path,seed=1234123),ensure_ascii=False,indent=2))
        return
    if not args.layout_only:
        weight = ec.resolve(root,args.lora_path)
        if not weight.is_file():
            raise FileNotFoundError(weight)
        ec.setup(root,args.cache_dir)
        meta = dict(experiment="simple_ink",seed=1234123,steps=50,cfg=5.0,style=STYLE,
                    weight=str(weight),prompts=[dict(id=key,prompt=text) for key,text in PROMPTS])
        def action():
            pipe = ec.load_text(args.cache_dir,[(weight,"style_weights")])
            for key,prompt in PROMPTS:
                for mode,folder in [("style",GROUPS[2]),("base",GROUPS[0]),("text",GROUPS[1])]:
                    ec.save_image(ec.single(pipe,prompt,style=STYLE,mode=mode),output/folder/(key+".png"))
            del pipe
            ec.release()
        ec.run(output,meta,action)
    meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    ec.stitch([[output/folder/(item["id"]+".png") for item in meta["prompts"]] for folder in GROUPS],
              output/"04_comparisons/simple_ink_all_comparison.png",args.display_height)
    print(f"水墨测试：{output}")


if __name__ == "__main__":
    main()
