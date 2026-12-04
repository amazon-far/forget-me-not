"""Train from an experiment config and optionally resume its newest W&B run.

Usage:
    python experiments/run.py CONFIG.yaml               # fresh run
    python experiments/run.py CONFIG.yaml --resume      # continue the newest W&B run
    python experiments/run.py CONFIG.yaml --devices 8   # split num_envs evenly over 8 GPUs
--resume takes the newest run with the same W&B group and seed that has a checkpoint.
On a job of several nodes --devices counts the GPUs of all nodes.
"""

import argparse
import dataclasses
import os
import re
import subprocess
import time
from pathlib import Path

import yaml

from holosoma.config_types.experiment import ExperimentConfig
from forget_me_not.config_values.task_presets import with_task_preset

CHECKPOINT_RE = re.compile(r"model_(\d+)\.pt$")
JAX_ENV_TAG = "env=jax"
# Must match TRAIN_STATE_NAME of jax_env_trainer.py
TRAIN_STATE_PATTERN = "train_state_latest.npz"


def with_jax_env_identity(config: ExperimentConfig) -> ExperimentConfig:
    """Return the config with the W&B tag env=jax."""
    logger_cfg = config.logger
    if hasattr(logger_cfg, "tags"):
        tags = tuple(logger_cfg.tags or ())
        if JAX_ENV_TAG not in tags:
            tags += (JAX_ENV_TAG,)
        logger_cfg = dataclasses.replace(logger_cfg, tags=tags)
    return dataclasses.replace(config, logger=logger_cfg)


def list_files_with_retries(run, attempts: int = 6) -> list:
    for attempt in range(attempts):
        try:
            return list(run.files(per_page=500))
        except Exception as e:  # noqa: BLE001
            wait = 15 * (attempt + 1)
            if attempt == attempts - 1:
                print(f"[resume] giving up on run {run.id} after {attempts} attempts ({e}); treating it as unresumable")
                return []
            print(f"[resume] listing files of run {run.id} failed ({e}); retrying in {wait} s")
            time.sleep(wait)
    return []


def latest_wandb_checkpoint(config: ExperimentConfig, companions: tuple[str, ...] = ()) -> tuple[str, str, str] | None:
    """Return (run_id, run_name, checkpoint_path) of the newest run with a checkpoint, else None."""
    import wandb

    from holosoma.utils.wandb import experiment_group

    entity = os.environ.get("WANDB_ENTITY") or config.logger.entity
    project = config.training.project or config.logger.project
    group = experiment_group(config)
    api = wandb.Api(timeout=120)
    try:
        runs = [
            run
            for run in api.runs(f"{entity}/{project}", filters={"group": group}, order="-created_at")
            if run.config.get("training", {}).get("seed") == config.training.seed
        ]
    except ValueError as e:
        print(f"[resume] no W&B project to resume from: {e}")
        return None
    for run in runs:
        checkpoints = {}
        files_by_name = {}
        for f in list_files_with_retries(run):
            files_by_name[f.name] = f
            m = CHECKPOINT_RE.search(f.name)
            if m:
                checkpoints[int(m.group(1))] = f
        if not checkpoints:
            print(f"[resume] run {run.id} ({run.name}) has no checkpoints, skipping")
            continue
        iteration = max(checkpoints)
        target_dir = Path("logs/resume") / run.id
        target_dir.mkdir(parents=True, exist_ok=True)
        local = checkpoints[iteration].download(root=str(target_dir), replace=True)
        print(f"[resume] run {run.id} ({run.name}): resuming from iteration {iteration} ({local.name})")
        for pattern in companions:
            name = str(Path(checkpoints[iteration].name).with_name(pattern.format(iteration=iteration)))
            if name in files_by_name:
                files_by_name[name].download(root=str(target_dir), replace=True)
                print(f"[resume] downloaded {name} next to the checkpoint")
            else:
                print(f"[resume] run {run.id} has no {name}; the environment will restart from the checkpoint alone")
        return run.id, run.name, str(Path(local.name).resolve())
    return None


XLA_HEADROOM_GIB = float(os.environ.get("HOLOSOMA_XLA_HEADROOM_GIB", 4.0))
COORDINATOR_PORT = int(os.environ.get("HOLOSOMA_COORDINATOR_PORT", 8476))


def initialize_distributed() -> int:
    count = int(os.environ.get("JAX_PROCESS_COUNT") or os.environ.get("SKYPILOT_NUM_NODES") or 1)
    if count <= 1:
        return 1
    process_id = int(os.environ.get("JAX_PROCESS_ID") or os.environ["SKYPILOT_NODE_RANK"])
    address = os.environ.get("JAX_COORDINATOR_ADDRESS") or f"{os.environ['SKYPILOT_NODE_IPS'].split()[0]}:{COORDINATOR_PORT}"
    if not 0 <= process_id < count:
        raise ValueError(f"process {process_id} of {count}")
    import jax

    # The nodes reach this line at different times, so wait longer than JAX's default
    jax.distributed.initialize(coordinator_address=address, num_processes=count, process_id=process_id, initialization_timeout=1800)
    os.environ["HOLOSOMA_PROCESS_ID"] = str(process_id)
    os.environ["HOLOSOMA_PROCESS_COUNT"] = str(count)
    print(f"[run.py] jax.distributed: process {process_id} of {count}, coordinator {address}, host {os.uname().nodename}", flush=True)
    return count


def gpu_memory_gib() -> tuple[float, float] | None:
    try:
        query = ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"]
        total, free = subprocess.run(query, capture_output=True, text=True, timeout=30, check=True).stdout.split("\n")[0].split(",")
        return float(total) / 1024.0, float(free) / 1024.0
    except Exception:  # noqa: BLE001
        return None


def xla_memory_fraction(config: ExperimentConfig) -> float:
    pinned = os.environ.get("HOLOSOMA_XLA_MEM_FRACTION")
    if pinned:
        print(f"[run.py] XLA_PYTHON_CLIENT_MEM_FRACTION={float(pinned):.3f} (pinned by HOLOSOMA_XLA_MEM_FRACTION)")
        return float(pinned)
    wanted = float(config.algo.config.jax_memory_fraction)
    memory = gpu_memory_gib()
    if memory is None:
        print(f"[run.py] no GPU query available; XLA_PYTHON_CLIENT_MEM_FRACTION={wanted} (config)")
        return wanted
    total_gib, free_gib = memory
    fraction = min(1.0, max(wanted, 1.0 - XLA_HEADROOM_GIB / total_gib))
    print(f"[run.py] card {total_gib:.1f} GiB ({free_gib:.1f} free), headroom {XLA_HEADROOM_GIB:.1f} GiB -> "
          f"XLA_PYTHON_CLIENT_MEM_FRACTION={fraction:.3f} = {fraction * total_gib:.1f} GiB (config asked {wanted})")
    return fraction


TASK_SWITCHES = {
    "stones": {
        "HOLOSOMA_CNN_NHWC_FLATTEN": "1",
        "HOLOSOMA_CONV_FWDGRAD": "1",
        "HOLOSOMA_HQ_BARRIER": "1",
        "HOLOSOMA_HQ_CULL": "32",
        "HOLOSOMA_DEFER_CRITIC": "1",
        "HOLOSOMA_HEIGHT_CNN_KERNEL": "1",
        "XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async",
    },
    "tracking": {
        "HOLOSOMA_SPEED_BUNDLE_TRACKING": "1",
        "NCCL_SHM_USE_CUDA_MEMCPY": "1",
        "HOLOSOMA_CROUCH_LOG": "1",
    },
}
# Must match WBT_ENV_CLASS of tracking/config.py
TRACKING_ENV_CLASS = "holosoma.envs.wbt.wbt_manager.WholeBodyTrackingManager"


def apply_task_switches(config: ExperimentConfig) -> str:
    task = "tracking" if str(config.env_class) == TRACKING_ENV_CLASS else "stones"
    for name, value in TASK_SWITCHES[task].items():
        os.environ.setdefault(name, value)
    return task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--resume", action="store_true", help="continue the newest W&B run of this experiment")
    parser.add_argument("--env", choices=("jax",), default="jax", help="the environment to train in, JAX is the only one")
    parser.add_argument("--impl", choices=("warp", "jax"), default="warp", help="MJX physics implementation")
    parser.add_argument("--devices", type=int, default=1, help="data-parallel over this many local devices")
    parser.add_argument("--seed", type=int, default=None, help="the training seed, default: the seed of the config")
    args = parser.parse_args()
    config = ExperimentConfig(**with_task_preset(yaml.safe_load(Path(args.config).read_text())))
    if args.seed is not None:
        name = f"{config.training.name}_seed{args.seed}"
        config = dataclasses.replace(config, training=dataclasses.replace(config.training, seed=args.seed, name=name))
    # Set the XLA memory fraction and the task switches before anything imports JAX
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{xla_memory_fraction(config):.3f}"
    apply_task_switches(config)
    assert config.training.checkpoint is None, "a config must not set training.checkpoint"
    config = with_jax_env_identity(config)
    if args.resume and config.logger.type != "wandb":
        parser.error("--resume needs logger.type: wandb in the config")
    if args.resume:
        found = latest_wandb_checkpoint(config, companions=(TRAIN_STATE_PATTERN,))
        if found is not None:
            run_id, run_name, checkpoint = found
            config = dataclasses.replace(
                config,
                training=dataclasses.replace(config.training, checkpoint=checkpoint),
                logger=dataclasses.replace(config.logger, id=run_id, name=run_name, resume="must"),
            )
        else:
            print("[resume] nothing to resume, starting fresh")
    if config.training.checkpoint is None and config.training.init_checkpoint:
        print(f"[run.py] starting from the checkpoint {config.training.init_checkpoint}")
        config = dataclasses.replace(config, training=dataclasses.replace(config.training, checkpoint=config.training.init_checkpoint))
    # Start jax.distributed before anything touches a device
    processes = initialize_distributed()
    from forget_me_not.algorithms.ppo.jax_env_trainer import train_jax_env

    try:
        train_jax_env(config, impl=args.impl, num_devices=args.devices)
    finally:
        if processes > 1:
            import jax
            from jax.experimental import multihost_utils

            multihost_utils.sync_global_devices("run_complete")
            jax.distributed.shutdown()


if __name__ == "__main__":
    main()
