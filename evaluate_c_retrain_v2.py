"""Retest C4-C7 with the NEW B2/B3 weights and matching training style wording.

python evaluate_c_retrain_v2.py
python evaluate_c_retrain_v2.py --experiments C4 C5
python evaluate_c_retrain_v2.py --dry-run

Reuses evaluate_c.py without editing it. Outputs go to test_outputs/C_retrain_v2.
"""

import argparse
from datetime import datetime
from pathlib import Path
import sys


def main():
    import evaluate_c as evaluation
    evaluation.STYLES["B2"].update(weight="example_loras/tram_poster_style_v2/pytorch_lora_weights.safetensors",
                                   text="in vintage poster style")
    evaluation.STYLES["B3"].update(weight="example_loras/wash_drawing_style_v2/pytorch_lora_weights.safetensors",
                                   text="in traditional Chinese ink painting style")
    # Only change in-memory defaults. The original C script and all old results remain intact.
    arguments = sys.argv[1:]
    flag_names = {item.split("=", 1)[0] for item in arguments if item.startswith("--")}
    if "--experiments" not in flag_names:
        arguments = ["--experiments", "C4", "C5", "C6", "C7"] + arguments
    if "--output-dir" not in flag_names and "--layout-only" not in flag_names:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
        options, _ = parser.parse_known_args(arguments)
        output = options.project_root.resolve() / "test_outputs/C_retrain_v2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        arguments += ["--output-dir", str(output)]
    sys.argv = [str(Path(__file__).with_name("evaluate_c.py"))] + arguments
    evaluation.main()


if __name__ == "__main__":
    main()
