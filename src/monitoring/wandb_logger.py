# src/monitoring/wandb_logger.py
"""Small W&B helpers. Training uses start_run() now; logging of live app predictions is added later."""
import os

import wandb

from src.config import WANDB_PROJECT

# The team that owns the public project. Override it with the WANDB_ENTITY environment variable if needed.
ENTITY = os.environ.get("WANDB_ENTITY", "fz-sekehal-cole-sup-rieure-en-informatique-sidi-bel-abbes")


def start_run(name: str, config: dict | None = None, job_type: str = "train", tags: list | None = None):
    """Open one run in the shared project. Run names follow <member>-<model>-<purpose>."""
    return wandb.init(entity=ENTITY, project=WANDB_PROJECT, name=name,
                      config=config or {}, job_type=job_type, tags=tags or [])