"""One-command launcher for SO-101 Zero-Shot OOD Real-Robot Validation (IEEE T-NNLS Section VI.C).

Suites:
  1) cloth_bg   : Visual/background OOD (drape unseen cloth over tabletop; normal prompts for Task A & B)
  2) paraphrase : Language-paraphrase OOD (normal tabletop; unseen rephrased prompt for Task B)

All 4 merged checkpoints in real_robot/checkpoints_fp32/ are evaluated directly with ZERO retraining.
Results are saved cleanly under real_robot/eval_runs_ood/<suite>/<method>/task_<A|B>/
without touching the completed 80-trial main evaluation directory (real_robot/eval_runs/).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from so101_common import DEFAULT_FOLLOWER_PORT, REAL_ROBOT_DIR, TASKS

CKPT_MAP = {
    "la_ns_vla": REAL_ROBOT_DIR / "checkpoints_fp32" / "la_ns_vla" / "merged_policy",
    "standard_lora": REAL_ROBOT_DIR / "checkpoints_fp32" / "standard_lora" / "merged_policy",
    "full_ft": REAL_ROBOT_DIR / "checkpoints_fp32" / "full_ft" / "merged_policy",
    "frozen_vlm": REAL_ROBOT_DIR / "checkpoints_fp32" / "frozen_vlm" / "merged_policy",
}

OOD_PROMPTS = {
    ("cloth_bg", "A"): TASKS["A"],
    ("cloth_bg", "B"): TASKS["B"],
    ("paraphrase", "A"): "Grab the yellow fruit and set it onto the white dish.",
    ("paraphrase", "B"): "Grab the crimson cube and drop it inside the black container.",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("cloth_bg", "paraphrase"), required=True,
                   help="OOD suite: cloth_bg (unseen cloth background) or paraphrase (unseen language prompt)")
    p.add_argument("--method", choices=tuple(CKPT_MAP.keys()), required=True)
    p.add_argument("--task", choices=("A", "B"), required=True)
    p.add_argument("--num-trials", type=int, default=10)
    p.add_argument("--follower-port", default=DEFAULT_FOLLOWER_PORT)
    args = p.parse_args()

    ckpt = CKPT_MAP[args.method]
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Missing merged checkpoint: {ckpt}")

    prompt = OOD_PROMPTS[(args.suite, args.task)]
    cmd = [
        sys.executable,
        str(REAL_ROBOT_DIR / "eval_so101_policy.py"),
        "--checkpoint", str(ckpt),
        "--method-name", args.method,
        "--task", args.task,
        "--num-trials", str(args.num_trials),
        "--suite-tag", args.suite,
        "--prompt-override", prompt,
        "--out-dir", str(REAL_ROBOT_DIR / "eval_runs_ood"),
        "--follower-port", args.follower_port,
    ]
    print(f"\n=== SO-101 OOD EVAL | Suite: {args.suite} | Method: {args.method} | Task {args.task} ===")
    print(f"Prompt: {prompt}")
    print(f"Output: {REAL_ROBOT_DIR / 'eval_runs_ood' / args.suite / args.method / ('task_' + args.task)}\n", flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
