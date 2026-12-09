"""Z1：学校、室内教室、室外教学楼的提示词测试。"""

import json
import evaluation_common as ec

PROMPTS = [
    ("Z1-1_school","A photo of a school"),
    ("Z1-2_classroom","A photo of an empty school classroom with rows of desks, windows on both sides, viewed from the back of the room"),
    ("Z1-3_building","A photo of a school building viewed from the front, with a central entrance and a lawn"),
]
GROUPS = [("01_base_sdxl","base"),("02_digital_art","art"),("03_painting","painting"),("04_both_styles","mixed")]


def main():
    parser = ec.parser(__doc__)
    parser.add_argument("--art-lora",default="example_loras/lora-dog-digital-art-style.safetensors")
    parser.add_argument("--painting-lora",default="example_loras/lora-man-painting-style.safetensors")
    args = parser.parse_args()
    root,output = ec.locations(args,"Z1")
    if args.dry_run:
        print(json.dumps(dict(prompts=PROMPTS,seed=1234123,groups=GROUPS),ensure_ascii=False,indent=2))
        return
    if not args.layout_only:
        weights = [(ec.resolve(root,args.art_lora),ec.ART_NAME),(ec.resolve(root,args.painting_lora),ec.PAINT_NAME)]
        for path,_ in weights:
            if not path.is_file():
                raise FileNotFoundError(path)
        ec.setup(root,args.cache_dir)
        meta = dict(experiment="Z1",seed=1234123,steps=50,cfg=7.5,prompts=[dict(id=k,prompt=p) for k,p in PROMPTS],
                    single_style_guidance=5.5,mixed_style_guidance=[4.5,4.5])
        def action():
            pipe = ec.load_text(args.cache_dir,weights)
            for key,prompt in PROMPTS:
                images = ec.multi_outputs(pipe,prompt)
                for folder,mode in GROUPS:
                    ec.save_image(images[mode],output/folder/(key+".png"))
            del pipe
            ec.release()
        ec.run(output,meta,action)
    meta = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
    ec.stitch([[output/folder/(row["id"]+".png") for row in meta["prompts"]] for folder,_ in GROUPS],
              output/"05_comparisons/Z1_all_comparison.png",args.display_height)
    print(f"Z1：{output}")


if __name__ == "__main__":
    main()
