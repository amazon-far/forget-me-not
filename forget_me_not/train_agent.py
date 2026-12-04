from __future__ import annotations

import dataclasses
import logging
import os
import sys
from pathlib import Path
from typing import Any, TypedDict

from loguru import logger

from holosoma.config_types.experiment import ExperimentConfig


class MultGPUConfig(TypedDict):
    global_rank: int
    local_rank: int
    world_size: int


def configure_logging(distributed_conf: MultGPUConfig | None = None, log_dir: Path | None = None):
    # Configure logging.
    from forget_me_not.utils.logging import LoguruLoggingBridge

    logger.remove()
    is_main_process = distributed_conf is None or distributed_conf["global_rank"] == 0

    # logging to file (from all ranks)
    if log_dir is not None:
        fname = f"train_rank_{distributed_conf['global_rank']:02d}.log" if distributed_conf is not None else "train.log"
        log_path = log_dir / fname
        logger.add(str(log_path), level="DEBUG")

    # Get log level from LOGURU_LEVEL environment variable or use INFO as default in rank0
    if is_main_process:
        console_log_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()
    else:
        console_log_level = "ERROR"
    logger.add(sys.stdout, level=console_log_level, colorize=True)
    logging.basicConfig(level=logging.DEBUG if is_main_process else logging.ERROR)
    logging.getLogger().addHandler(LoguruLoggingBridge())


def setup_wandb(tyro_config: ExperimentConfig, experiment_dir: Path, git_commit_hash: str, timestamp: str) -> str | None:
    """Start the W&B run and return its run path (entity/project/id), or None."""
    import wandb

    from holosoma.config_types.logger import WandbLoggerConfig
    from holosoma.utils.wandb import experiment_group, experiment_run_name

    wandb_cfg = tyro_config.logger
    assert isinstance(wandb_cfg, WandbLoggerConfig), "Logger config must be WandbLoggerConfig when type is wandb"
    # Use training config for project/name, fallback to logger config, then defaults
    default_project = tyro_config.training.project or wandb_cfg.project or "default_project"
    group = experiment_group(tyro_config)
    default_run_name = experiment_run_name(tyro_config, timestamp)
    wandb_dir = Path(wandb_cfg.dir or (experiment_dir / ".wandb"))
    wandb_dir.mkdir(exist_ok=True, parents=True)
    logger.info(f"Saving wandb logs to {wandb_dir}")

    # Only pass optional parameters when specified so wandb can fall back to environment defaults.
    wandb_kwargs: dict[str, Any] = {
        "project": wandb_cfg.project or default_project,
        "name": wandb_cfg.name or default_run_name,
        "config": dataclasses.asdict(tyro_config),
        "dir": str(wandb_dir),
        "mode": wandb_cfg.mode,
    }
    wandb_entity = os.getenv("WANDB_ENTITY") or wandb_cfg.entity
    if wandb_entity:
        wandb_kwargs["entity"] = wandb_entity
    wandb_kwargs["group"] = group
    if wandb_cfg.id:
        wandb_kwargs["id"] = wandb_cfg.id
    if wandb_cfg.tags:
        wandb_kwargs["tags"] = list(wandb_cfg.tags)
    if wandb_cfg.resume is not None:
        wandb_kwargs["resume"] = wandb_cfg.resume

    wandb.init(**wandb_kwargs)
    # A resumed run may continue from a newer commit
    wandb.config.update({"git_commit_hash": git_commit_hash}, allow_val_change=True)
    wandb.save(str(experiment_dir / "git_commit_hash.txt"), base_path=experiment_dir, policy="now")
    wandb.save(str(experiment_dir / "diff.patch"), base_path=experiment_dir, policy="now")
    if wandb.run is not None:
        return f"{wandb.run.entity}/{wandb.run.project}/{wandb.run.id}"
    return None
