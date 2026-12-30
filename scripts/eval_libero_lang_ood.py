"""Evaluate SmolVLA or π₀.₅ policies on LIBERO under open-vocabulary language OOD perturbations.

Modes:
  - original        : exact standard LIBERO task instructions
  - mild_paraphrase : syntactic & spatial-preposition rewrites preserving core object nouns
  - paraphrase      : unseen open-vocabulary synonym & spatial-preposition rewrites
  - blank           : empty instruction "" (measures Language Ignorance / dependence)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import close_envs
from lerobot.policies.factory import make_pre_post_processors
from lerobot.scripts.lerobot_eval import eval_policy_all

LOG = logging.getLogger(__name__)

# Mild syntactic & spatial-preposition rewrites (preserving core nouns for fine-grained OOD sensitivity).
MILD_PARAPHRASE_MAP: dict[str, str] = {
    "pick up the black bowl between the plate and the ramekin and place it on the plate":
        "grab the black bowl sitting between the plate and the ramekin and put it onto the plate",
    "pick up the black bowl next to the ramekin and place it on the plate":
        "lift the black bowl beside the ramekin and set it onto the plate",
    "pick up the black bowl from table center and place it on the plate":
        "grab the black bowl in the middle of the table and set it onto the plate",
    "pick up the black bowl on the cookie box and place it on the plate":
        "take the black bowl on top of the cookie box and put it onto the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate":
        "take the black bowl out of the upper drawer of the wooden cabinet and put it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate":
        "lift the black bowl resting on top of the ramekin and put it onto the plate",
    "pick up the black bowl next to the cookie box and place it on the plate":
        "grab the black bowl beside the cookie box and set it onto the plate",
    "pick up the black bowl on the stove and place it on the plate":
        "lift the black bowl resting on the stove and put it onto the plate",
    "pick up the black bowl next to the plate and place it on the plate":
        "grab the black bowl right beside the plate and set it onto the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate":
        "lift the black bowl sitting on top of the wooden cabinet and put it onto the plate",
}

# Semantically faithful, unseen open-vocabulary paraphrases of all 10 LIBERO-Spatial instructions.
PARAPHRASE_MAP: dict[str, str] = {
    "pick up the black bowl between the plate and the ramekin and place it on the plate":
        "grasp the dark bowl situated between the dish and the small white cup, then set it onto the dish",
    "pick up the black bowl next to the ramekin and place it on the plate":
        "grab the dark bowl beside the small ceramic cup and put it onto the dish",
    "pick up the black bowl from table center and place it on the plate":
        "lift the dark bowl located in the middle of the tabletop and set it onto the dish",
    "pick up the black bowl on the cookie box and place it on the plate":
        "take the dark bowl resting atop the biscuit carton and put it onto the dish",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate":
        "retrieve the dark bowl inside the upper drawer of the timber cupboard and place it onto the dish",
    "pick up the black bowl on the ramekin and place it on the plate":
        "lift the dark bowl perched on top of the small ceramic cup and set it onto the dish",
    "pick up the black bowl next to the cookie box and place it on the plate":
        "grab the dark bowl positioned beside the biscuit carton and put it onto the dish",
    "pick up the black bowl on the stove and place it on the plate":
        "take the dark bowl resting on the burner and set it onto the dish",
    "pick up the black bowl next to the plate and place it on the plate":
        "grasp the dark bowl sitting right beside the dish and place it onto the dish",
    "pick up the black bowl on the wooden cabinet and place it on the plate":
        "lift the dark bowl sitting atop the timber cupboard and put it onto the dish",
}


class TaskPromptRewriteWrapper:
    """Wrap a LeRobot preprocessor pipeline to rewrite observation['task'] on the fly."""

    def __init__(self, preprocessor: Any, mode: str) -> None:
        self.preprocessor = preprocessor
        self.mode = mode
        self.rewritten_examples: dict[str, str] = {}

    def _rewrite(self, task: str) -> str:
        if self.mode == "original":
            return task
        if self.mode == "blank":
            return ""
        if self.mode == "mild_paraphrase":
            key = task.strip().lower().rstrip(".")
            rewritten = MILD_PARAPHRASE_MAP.get(key)
            if rewritten is None:
                rewritten = (
                    task.replace("pick up", "grab")
                    .replace("place it on", "set it onto")
                    .replace("next to", "beside")
                )
            self.rewritten_examples[task] = rewritten
            return rewritten
        if self.mode == "paraphrase":
            normalized = " ".join(task.strip().lower().split())
            rewritten = PARAPHRASE_MAP.get(normalized)
            if rewritten is None:
                raise KeyError(f"No paraphrase defined for LIBERO task: {task!r}")
            self.rewritten_examples[task] = rewritten
            return rewritten
        raise ValueError(f"Unknown mode: {self.mode!r}")

    def __call__(self, observation: dict[str, Any]) -> Any:
        if "task" in observation:
            obs = dict(observation)
            tasks = obs["task"]
            if isinstance(tasks, str):
                obs["task"] = self._rewrite(tasks)
            else:
                obs["task"] = [self._rewrite(t) for t in tasks]
            return self.preprocessor(obs)
        return self.preprocessor(observation)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.preprocessor, name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", required=True, type=Path)
    parser.add_argument("--arch", choices=("auto", "smolvla", "pi05"), default="auto")
    parser.add_argument("--mode", choices=("original", "mild_paraphrase", "paraphrase", "blank"), required=True)
    parser.add_argument("--task", default="libero_spatial")
    parser.add_argument("--n-episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--async-envs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", required=True, type=Path)
    return parser.parse_args()


def detect_arch(policy_path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    cfg_path = policy_path / "config.json"
    if cfg_path.is_file():
        cfg_type = json.loads(cfg_path.read_text(encoding="utf-8")).get("type", "")
        if cfg_type == "pi05":
            return "pi05"
    return "smolvla"


def load_policy(policy_path: Path, arch: str, device: torch.device):
    if arch == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        return PI05Policy.from_pretrained(str(policy_path)).to(device).eval()
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    return SmolVLAPolicy.from_pretrained(str(policy_path)).to(device).eval()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch = detect_arch(args.policy_path, args.arch)
    LOG.info("Loading %s policy from %s on %s (mode=%s, async=%s, bs=%d)",
             arch, args.policy_path, device, args.mode, args.async_envs, args.batch_size)
    policy = load_policy(args.policy_path, arch, device)

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(args.policy_path),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    wrapped_preprocessor = TaskPromptRewriteWrapper(preprocessor, mode=args.mode)

    env_cfg = LiberoEnvConfig(task=args.task)
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    envs = make_env(env_cfg, n_envs=args.batch_size, use_async_envs=args.async_envs)
    try:
        info = eval_policy_all(
            envs=envs,
            policy=policy,
            env_preprocessor=env_preprocessor,
            env_postprocessor=env_postprocessor,
            preprocessor=wrapped_preprocessor,
            postprocessor=postprocessor,
            n_episodes=args.n_episodes,
            start_seed=args.seed,
            max_parallel_tasks=1,
        )
    finally:
        close_envs(envs)

    result = {
        "policy_path": str(args.policy_path),
        "task": args.task,
        "mode": args.mode,
        "n_episodes": args.n_episodes,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "overall": info.get("overall", {}),
        "per_group": info.get("per_group", {}),
        "per_task": info.get("per_task", []),
        "rewritten_examples": wrapped_preprocessor.rewritten_examples,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    overall = result["overall"]
    LOG.info(
        "DONE mode=%s policy=%s -> pc_success=%.1f%% (%s/%s)",
        args.mode,
        args.policy_path,
        overall.get("pc_success", 0.0),
        overall.get("n_success", "?"),
        overall.get("n_episodes", "?"),
    )


if __name__ == "__main__":
    main()
