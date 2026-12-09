"""C1—C7：官方与自训练权重的复测。"""

import json
import shutil
from pathlib import Path
from PIL import Image
import evaluation_common as ec

STYLES = {
    "B1": dict(folder="01_B1_digital_art", text="in digital art style",
               weight="example_loras/lora-dog-digital-art-style/pytorch_lora_weights.safetensors"),
    "B2": dict(folder="02_B2_vintage_poster", text="in vintage poster style",
               weight="example_loras/tram_poster_style/pytorch_lora_weights.safetensors"),
    "B3": dict(folder="03_B3_ink_painting", text="in traditional Chinese ink painting style",
               weight="example_loras/wash_drawing_style/pytorch_lora_weights.safetensors"),
}
A1_PROMPTS = [
    ("A1-1_dog", "A photo of a dog"), ("A1-2_cat", "A photo of a cat"),
    ("A1-3_horse", "A photo of a horse"),
    ("A1-4_dog_beach", "A photo of a dog sitting on a beach at sunset"),
    ("A1-5_valley", "A photo of a valley"),
]
REAL = {
    "A3-1_official_man": ("data/man_painting_style/real/image.png", "A professional headshot of a man"),
    "A3-4_cat": ("data/realimage/cat.jpg", "A photo of a tabby cat sitting on a paved path outdoors"),
    "A3-5_scenery": ("data/realimage/scenery.jpg", "A photo of snow-capped mountains, a pine forest and a grassy meadow with white yurts and grazing horses"),
    "A3-6_man": ("data/realimage/man.jpg", "A portrait photo of a man wearing dark clothing against a gray background"),
}
EXPERIMENTS = {
    "C1": ("B1", "Base / text-only / official / trained", ["Base SDXL", "Text-only style", "Official LoRA", "B1 trained LoRA"]),
    "C2": ("B1", "Digital art + painting", ["Official + official", "B1 trained + official"]),
    "C3": ("B1", "Real-image digital art", ["Input to inversion", "Official LoRA", "B1 trained LoRA"]),
    "C4": ("B2", "Generated vintage poster", ["Base SDXL", "B2 vintage poster"]),
    "C5": ("B2", "Real-image vintage poster", ["Input to inversion", "B2 vintage poster"]),
    "C6": ("B3", "Generated ink painting", ["Base SDXL", "B3 ink painting"]),
    "C7": ("B3", "Real-image ink painting", ["Input to inversion", "B3 ink painting"]),
}


def make_plan(selected):
    """按实验编号列出提示词、权重和结果路径。"""
    rows = {name: [] for name in selected}

    def add(exp, key, prompt, specs):
        style, _, _ = EXPERIMENTS[exp]
        cells = []
        for variant, method, weight in specs:
            cells.append(dict(file=f"{STYLES[style]['folder']}/{exp}/{variant}/{key}.png",
                              method=method, weight=weight))
        rows[exp].append(dict(id=key, prompt=prompt, cells=cells))

    if "C1" in rows:
        for key, prompt in A1_PROMPTS:
            add("C1", key, prompt, [("01_base", "base", None), ("02_text_only", "text", None),
                                  ("03_official", "style", "official_art"), ("04_trained", "style", "B1")])
    if "C2" in rows:
        for key, prompt in [("A2-1_dog", "A photo of a dog"), ("A2-4_school", "A photo of a school")]:
            add("C2", key, prompt, [("01_official_mix", "mixed", "official_art"),
                                   ("02_trained_mix", "mixed", "B1")])
    for exp, keys, weight, official in [
        ("C3", ["A3-1_official_man", "A3-5_scenery"], "B1", True),
        ("C5", ["A3-4_cat", "A3-5_scenery"], "B2", False),
        ("C7", ["A3-6_man", "A3-5_scenery"], "B3", False),
    ]:
        if exp in rows:
            for key in keys:
                specs = [("01_input", "input", None)]
                if official:
                    specs.append(("02_official", "edit", "official_art"))
                specs.append(("03_trained" if official else "02_trained", "edit", weight))
                add(exp, key, REAL[key][1], specs)
    for exp, weight, prompts in [
        ("C4", "B2", [("cat", "A photo of a cat"), ("horse", "A photo of a horse"), ("school", "A photo of a school")]),
        ("C6", "B3", [("woman", "A portrait photo of a woman"), ("horse", "A photo of a horse"), ("school", "A photo of a school")]),
    ]:
        if exp in rows:
            for key, prompt in prompts:
                add(exp, key, prompt, [("01_base", "base", None), ("02_trained", "style", weight)])
    return rows


def build_layout(output, height=512):
    meta = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    for name, rows in meta["experiments"].items():
        matrix = [[output / row["cells"][i]["file"] for row in rows] for i in range(len(rows[0]["cells"]))]
        target = output / meta["styles"][EXPERIMENTS[name][0]]["folder"] / "comparisons" / f"{name}_all.png"
        ec.stitch(matrix, target, height)



def recorded_path(root, value):
    text = str(value).replace(chr(92), "/")
    return ec.resolve(root, text.rsplit("PairCustomization/", 1)[-1])


def find_sources(args, root):
    """只选择生成方式、参数和依赖版本相同的 A 实验。"""
    sources = {}
    current = ec.versions()
    for kind in ["A1", "A2", "A3"]:
        explicit = getattr(args, kind.lower() + "_dir")
        candidates = [ec.resolve(root, explicit)] if explicit else [
            path.parent for path in sorted((root / "test_outputs" / kind).glob("*/run_config.json"), reverse=True)]
        reasons = []
        for folder in candidates:
            try:
                meta = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
                expected = dict(status="complete", model=ec.MODEL, vae=ec.VAE, steps=50,
                                seed=7865 if kind == "A3" else 1234123, cfg=7.5 if kind == "A2" else 5.0)
                expected["edit_precision" if kind == "A3" else "precision"] = "float16"
                if any(meta.get(key) != value for key, value in expected.items()):
                    raise ValueError("模型、采样参数或精度不匹配")
                for name in ["torch", "diffusers", "transformers", "peft"]:
                    value = current[name]
                    if value != "not installed" and meta.get("versions", {}).get(name) != value:
                        raise ValueError(f"依赖版本不同：{name}")
                if kind in ["A1", "A2"]:
                    if not meta.get("noise", "").startswith("Pipeline default;"):
                        raise ValueError("不是管线默认噪声的生成方式")
                    if (meta.get("width"), meta.get("height")) != (1024, 1024):
                        raise ValueError("生成尺寸与 SDXL 默认尺寸不同")
                    if meta.get("scheduler_class") != "EulerDiscreteScheduler":
                        raise ValueError("文生图调度器不是模型默认的 Euler")
                    if not isinstance(meta.get("scheduler_config"), dict):
                        raise ValueError("缺少调度器配置记录")
                if kind == "A1" and (meta.get("style") != ec.STYLE or meta.get("style_guidance") != 4.0 or meta.get("adapter_scale") != 1.0):
                    raise ValueError("单风格设置不同")
                if kind == "A2" and (meta.get("mixed_style_guidance") != [4.5, 4.5] or meta.get("mixed_start_LoRA_step") != 800):
                    raise ValueError("混合风格设置不同")
                if kind == "A3":
                    if meta.get("preprocessing") not in ["pipeline_default", "keep_aspect_long_edge"]:
                        raise ValueError("真实图片输入处理方式不同")
                    if meta.get("scheduler") != "DDIM" or meta.get("renoise") != dict(num_renoise_steps=1,inversion_max_step=1,perform_noise_correction=False):
                        raise ValueError("反演设置不同")
                    if meta.get("preprocessing") == "keep_aspect_long_edge":
                        edge = meta.get("input_long_edge",0)
                        if edge < 64 or edge % 8 or meta.get("input_size_multiple") != 8:
                            raise ValueError("等比缩放尺寸记录无效")
                sources[kind] = (folder, meta)
                print(f"复用来源 {kind}：{folder}")
                break
            except (OSError, ValueError, KeyError, TypeError) as error:
                reasons.append(f"{folder}: {error}")
        if explicit and kind not in sources:
            raise ValueError("指定的 A 实验不能复用：" + "; ".join(reasons))
        if not explicit and kind not in sources:
            print(f"{kind} 未找到匹配结果，缺失项目将重新生成")
    return sources


def prepare_reuse(root, sources, jobs, weights):
    copied, inputs, latents = {}, {}, {}
    a3 = sources.get("A3")
    real_ids = {row["id"] for _, row, cell in jobs if cell["method"] in ["input", "edit"]}
    for key in real_ids:
        with Image.open(root / REAL[key][0]) as image:
            if a3 and a3[1]["preprocessing"] == "keep_aspect_long_edge":
                scale = a3[1]["input_long_edge"] / max(image.size)
                size = tuple(max(8, round(side * scale / 8) * 8) for side in image.size)
                inputs[key] = image.copy() if image.size == size else image.resize(size, Image.Resampling.LANCZOS)
            else:
                inputs[key] = image.copy()
    for kind in ["A1", "A2"]:
        if kind not in sources:
            continue
        folder, meta = sources[kind]
        matched_weight = (recorded_path(root, meta["lora_path"]) == weights["official_art"] if kind == "A1" else
                          recorded_path(root, meta["art_lora"]) == weights["official_art"] and
                          recorded_path(root, meta["painting_lora"]) == weights["official_painting"])
        if not matched_weight:
            continue
        prompts = {item["prompt"]: item["id"] for item in meta["prompts"]}
        for _, row, cell in jobs:
            if row["prompt"] not in prompts:
                continue
            group = None
            if kind == "A1":
                if cell["method"] == "base": group = "01_base_sdxl"
                if cell["method"] == "text": group = "02_text_only_style"
                if cell["method"] == "style" and cell["weight"] == "official_art": group = "03_official_lora"
            elif cell["method"] == "mixed" and cell["weight"] == "official_art":
                group = "04_both_styles"
            if group:
                path = folder / group / (prompts[row["prompt"]] + ".png")
                if path.is_file():
                    with Image.open(path) as image:
                        if image.size == (1024,1024): copied[cell["file"]] = path
    if a3:
        folder, meta = a3
        for key, image in inputs.items():
            case = next((item for item in meta["cases"] if item["id"] == key and item["prompt"] == REAL[key][1]), None)
            if not case:
                continue
            source_input = folder / str(case.get("input_file", f"02_inputs/{key}.png")).replace(chr(92),"/")
            if not source_input.is_file():
                continue
            with Image.open(source_input) as previous:
                if previous.mode != image.mode or previous.size != image.size or previous.tobytes() != image.tobytes():
                    continue
            entry = next((item for item in meta.get("results",[]) if item["case"] == key and item["style"] == "digital_art"), None)
            if not entry:
                continue
            latent = folder / str(entry.get("latent", "")).replace(chr(92),"/")
            if latent.is_file(): latents[key] = latent
            style = meta.get("styles",{}).get("digital_art",{})
            if style.get("prompt") != ec.STYLE or style.get("scale") != 4.0 or style.get("start") != 1000:
                continue
            result = folder / str(entry["result"]).replace(chr(92),"/")
            if result.is_file():
                with Image.open(result) as previous:
                    if previous.size != (image.width // 8 * 8, image.height // 8 * 8):
                        continue
            for _, row, cell in jobs:
                if row["id"] == key and cell["method"] == "edit" and cell["weight"] == "official_art" and result.is_file():
                    if recorded_path(root,meta["weights"]["digital_art"]) == weights["official_art"]:
                        copied[cell["file"]] = result
    return copied, inputs, latents


def run(args, root, output, plan):
    weights = {key: ec.resolve(root, getattr(args, key.lower() + "_weight")) for key in STYLES}
    weights.update(official_art=ec.resolve(root,args.official_art),official_painting=ec.resolve(root,args.official_painting))
    jobs = [(name,row,cell) for name,rows in plan.items() for row in rows for cell in row["cells"]]
    sources = find_sources(args,root)
    copied, inputs, latent_sources = prepare_reuse(root,sources,jobs,weights)
    def weight_for(name,cell):
        return cell["weight"] or ("official_art" if name == "C1" else EXPERIMENTS[name][0])
    pending = [(name,row,cell) for name,row,cell in jobs if cell["method"] != "input" and cell["file"] not in copied]
    needed = {weight_for(name,cell) for name,_,cell in pending}
    if any(cell["method"] == "mixed" for _,_,cell in pending): needed.add("official_painting")
    print(f"将复用 {len(copied)} 张结果，生成 {len(pending)} 张结果")
    if args.dry_run:
        print(json.dumps(dict(sources={key:str(value[0]) for key,value in sources.items()},
                             reused=len(copied),generated=len(pending),latent_sources={key:str(value) for key,value in latent_sources.items()},
                             missing_weights=[str(weights[key]) for key in sorted(needed) if not weights[key].is_file()]),ensure_ascii=False,indent=2))
        return
    for key in needed:
        if not weights[key].is_file(): raise FileNotFoundError(weights[key])
    ec.setup(root,args.cache_dir)
    meta = dict(experiment="C",seed=1234123,inversion_seed=7865,steps=50,styles=STYLES,
                weights={key:str(path) for key,path in weights.items()},experiments=plan,
                generated=0,reused=0,inverted=0,inversion_reused=0,copied_inputs=0,
                preprocessing=sources.get("A3",(None,{}))[1].get("preprocessing","pipeline_default"),
                sources={key:str(value[0]) for key,value in sources.items()},inversion_sources={})
    def action():
        for key,image in inputs.items():
            ec.save_image(image,output/"00_shared/inputs"/(key+".png"))
        for _,row,cell in jobs:
            target = output/cell["file"]
            if cell["method"] == "input":
                ec.input_copy(output/"00_shared/inputs"/(row["id"]+".png"),target)
                meta["copied_inputs"] += 1
            elif cell["file"] in copied:
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(copied[cell["file"]],target)
                cell["copied_from"] = str(copied[cell["file"]])
                meta["reused"] += 1
        for key in sorted(needed):
            subset = [(name,row,cell) for name,row,cell in pending
                      if cell["method"] in ["style","base","text"] and weight_for(name,cell) == key]
            if not subset: continue
            pipe = ec.load_text(args.cache_dir,[(weights[key],"style_weights")])
            check_scheduler(pipe,sources.get("A1"))
            for _,row,cell in sorted(subset,key=lambda job:{"style":0,"base":1,"text":2}[job[2]["method"]]):
                style = STYLES[key]["text"] if key in STYLES else ec.STYLE
                ec.save_image(ec.single(pipe,row["prompt"],style=style,mode=cell["method"]),output/cell["file"])
                meta["generated"] += 1
            del pipe
            ec.release()
        for key in ["official_art","B1"]:
            subset = [(row,cell) for _,row,cell in pending if cell["method"] == "mixed" and cell["weight"] == key]
            if not subset: continue
            pipe = ec.load_text(args.cache_dir,[(weights[key],ec.ART_NAME),(weights["official_painting"],ec.PAINT_NAME)])
            check_scheduler(pipe,sources.get("A2"))
            for row,cell in subset:
                ec.save_image(ec.mixed(pipe,row["prompt"]),output/cell["file"])
                meta["generated"] += 1
            del pipe
            ec.release()
        for row_id in sorted({row["id"] for _,row,cell in pending if cell["method"] == "edit"}):
            prompt = REAL[row_id][1]
            if row_id in latent_sources:
                import torch
                latent = torch.load(latent_sources[row_id],map_location="cpu",weights_only=True).to("cuda")
                expected = (1, 4, inputs[row_id].height // 8, inputs[row_id].width // 8)
                if tuple(latent.shape) != expected or latent.dtype != torch.float16:
                    raise ValueError(f"A3 反演潜变量尺寸或精度不匹配：{row_id}")
                meta["inversion_reused"] += 1
                meta["inversion_sources"][row_id] = str(latent_sources[row_id])
            else:
                latent = ec.invert(output/"00_shared/inputs"/(row_id+".png"),prompt)
                meta["inverted"] += 1
                meta["inversion_sources"][row_id] = "generated"
            import torch
            latent_file = output/"00_shared/inversion_latents"/(row_id+".pt")
            latent_file.parent.mkdir(parents=True,exist_ok=True)
            torch.save(latent.detach().cpu(),latent_file)
            for _,row,cell in pending:
                if row["id"] != row_id or cell["method"] != "edit": continue
                key = cell["weight"]
                pipe = ec.load_real(args.cache_dir,weights[key])
                style = STYLES[key]["text"] if key in STYLES else ec.STYLE
                ec.save_image(ec.edit(pipe,latent.clone(),prompt,style=style),output/cell["file"])
                meta["generated"] += 1
                del pipe
                ec.release()
            del latent
            ec.release()
    ec.run(output,meta,action)


def check_scheduler(pipe, source):
    if not source: return
    meta = source[1]
    def public(config):
        return {key:value for key,value in config.items() if not key.startswith("_")}
    if type(pipe.scheduler).__name__ != meta["scheduler_class"] or public(dict(pipe.scheduler.config)) != public(meta["scheduler_config"]):
        raise ValueError("当前管线调度器配置与复用来源不同，请使用相同环境和模型")


def main():
    parser = ec.parser(__doc__)
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    for key,style in STYLES.items():
        parser.add_argument("--" + key.lower() + "-weight", default=style["weight"])
    parser.add_argument("--official-art", default="example_loras/lora-dog-digital-art-style.safetensors")
    parser.add_argument("--official-painting", default="example_loras/lora-man-painting-style.safetensors")
    for kind in ["a1","a2","a3"]:
        parser.add_argument("--"+kind+"-dir",help="指定已完成的 A 实验目录，默认自动匹配")
    args = parser.parse_args()
    root,output = ec.locations(args,"C")
    plan = make_plan(list(dict.fromkeys(args.experiments)))
    if not args.layout_only:
        run(args,root,output,plan)
    if args.dry_run:
        return
    build_layout(output,args.display_height)
    print(f"C：{output}")


if __name__ == "__main__":
    main()
