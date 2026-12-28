"""Reproducible seeding for training and evaluation."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed torch, numpy and python RNGs before model construction and data loading."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
