"""Evaluate a checkpoint of the stepping stones tasks at fixed levels of the curriculum difficulty.

Usage:
    python experiments/eval.py CHECKPOINT [--num-envs 64] [--output difficulty_sweep.json]
        [--max-eval-steps 6000] [--levels 0.25 0.5 0.75 1.0] [--ablate-memory reversal|newcorridor]

CHECKPOINT is a local model_*.pt or a W&B URI (wandb://entity/project/run_id/model_00100.pt).
The environments are split over the levels. The output JSON holds the success rates of each level.
"""

import argparse
import dataclasses
import json
from pathlib import Path

from forget_me_not.utils import memory_demand
from forget_me_not.utils.eval_utils import CheckpointConfig, init_eval_logging, load_checkpoint, load_saved_experiment_config
from holosoma.utils.experiment_paths import get_experiment_dir, get_timestamp

EPISODE_LENGTH_S = 40.0


def record_settings(output: str, settings: dict) -> None:
    path = Path(output)
    if path.exists():
        result = json.loads(path.read_text())
        result["settings"] = settings
        path.write_text(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--num-envs", type=int, default=None, help="default 64")
    parser.add_argument("--max-eval-steps", type=int, default=6000, help="control steps; 6000 = 120 s = 3 episodes of 40 s")
    parser.add_argument("--levels", type=float, nargs="+", default=None, help="default 0.25 0.5 0.75 1.0")
    parser.add_argument("--output", default="difficulty_sweep.json")
    parser.add_argument("--ablate-memory", choices=("reversal", "newcorridor"), default=None,
                        help="what to destroy during the episode: the actor's memory once at the step the return starts "
                             "(reversal), or the stones - a new corridor drawn at the reversal with the memory kept "
                             "(newcorridor). Run the same levels with and without it and compare the round-trip success")
    return parser


def configure(args, saved_cfg):
    num_envs = args.num_envs or 64
    levels = args.levels or [0.25, 0.5, 0.75, 1.0]
    eval_cfg = memory_demand.with_full_box_range(saved_cfg.get_eval_config())
    eval_cfg = dataclasses.replace(
        eval_cfg,
        training=dataclasses.replace(
            eval_cfg.training, num_envs=num_envs, headless=True, max_eval_steps=args.max_eval_steps, export_onnx=False
        ),
        simulator=dataclasses.replace(
            eval_cfg.simulator,
            config=dataclasses.replace(
                eval_cfg.simulator.config,
                sim=dataclasses.replace(eval_cfg.simulator.config.sim, max_episode_length_s=EPISODE_LENGTH_S),
            ),
        ),
        logger=dataclasses.replace(eval_cfg.logger, base_dir="logs/eval"),
    )
    from forget_me_not.environments.jax.camera_noise_spec import camera_noise_of

    settings = {
        "checkpoint": args.checkpoint, "num_envs": num_envs, "levels": levels, "max_eval_steps": args.max_eval_steps,
        "camera_noise": camera_noise_of(eval_cfg), "ablate_memory": args.ablate_memory,
        **memory_demand.describe(eval_cfg),
    }
    print(f"MEMORY_DEMAND {json.dumps(settings)}", flush=True)
    return eval_cfg, settings, levels, num_envs


def main() -> None:
    args = build_parser().parse_args()
    init_eval_logging()
    checkpoint_cfg = CheckpointConfig(checkpoint=args.checkpoint)
    saved_cfg, _ = load_saved_experiment_config(checkpoint_cfg)
    eval_cfg, settings, levels, num_envs = configure(args, saved_cfg)
    from forget_me_not.environments.jax.evaluate import SweepOptions, evaluate_checkpoint

    eval_log_dir = get_experiment_dir(eval_cfg.logger, eval_cfg.training, get_timestamp(), task_name="eval")
    eval_log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = load_checkpoint(args.checkpoint, str(eval_log_dir))
    evaluate_checkpoint(
        eval_cfg,
        str(checkpoint_path),
        levels,
        num_envs,
        args.max_eval_steps,
        args.output,
        log_dir=str(eval_log_dir),
        options=SweepOptions(ablate=args.ablate_memory, end_causes=True),
    )
    record_settings(args.output, settings)


if __name__ == "__main__":
    main()
