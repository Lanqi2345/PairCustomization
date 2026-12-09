"""使用 v2 权重执行 C4—C7。"""

import argparse
from datetime import datetime
from pathlib import Path
import sys
import evaluate_c as evaluation


def main():
    evaluation.STYLES["B2"].update(weight="example_loras/tram_poster_style_v2/pytorch_lora_weights.safetensors")
    evaluation.STYLES["B3"].update(weight="example_loras/wash_drawing_style_v2/pytorch_lora_weights.safetensors",
                                   text="in traditional Chinese ink painting style")
    arguments = sys.argv[1:]
    flags = {item.split("=",1)[0] for item in arguments if item.startswith("--")}
    if "--experiments" not in flags:
        arguments = ["--experiments","C4","C5","C6","C7"] + arguments
    if "--output-dir" not in flags and "--layout-only" not in flags:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parent)
        options,_ = parser.parse_known_args(arguments)
        output = options.project_root.resolve() / "test_outputs/C_retrain_v2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        arguments += ["--output-dir",str(output)]
    sys.argv = [str(Path(evaluation.__file__))] + arguments
    evaluation.main()


if __name__ == "__main__":
    main()
