"""Checkpoint files: model, optimizer, scheduler, step and RNG; written to a temporary
file and renamed. The last three steps and the named steps are kept.
Used by the IKEA ASM joint and activity-only trainers."""

import os
import random
import torch
import numpy as np


def save_checkpoint(path, model, optim, sched, step, args, extra=None):
    """Write to tmp then rename (atomic)."""
    state = {
        "model": model.state_dict(),
        "optimizer": optim.state_dict() if optim is not None else None,
        "scheduler": sched.state_dict() if sched is not None else None,
        "step": int(step),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_random": random.getstate(),
        "args": vars(args) if hasattr(args, "__dict__") else args,
    }
    if extra:
        state.update(extra)
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def prune_checkpoints(ckdir, keep_last=3, keep_steps=()):
    """Keep the last `keep_last` step_*.pth (by integer step) plus the named steps."""
    steps = sorted(int(f[5:-4]) for f in os.listdir(ckdir) if f.startswith("step_") and f.endswith(".pth"))
    keep = set(steps[-keep_last:]) | set(keep_steps)
    for s in steps:
        if s not in keep:
            os.remove(os.path.join(ckdir, f"step_{s}.pth"))


def load_rng(state):
    if state.get("rng_torch") is not None:
        torch.set_rng_state(state["rng_torch"].cpu())
    if state.get("rng_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu().to(torch.uint8) for x in state["rng_cuda"]])
    if state.get("rng_numpy") is not None:
        np.random.set_state(state["rng_numpy"])
    if state.get("rng_random") is not None:
        random.setstate(state["rng_random"])
