import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed the global torch / random / numpy RNGs (the velocity net's initialisation). The
    known-motion noise has its own generator, seeded with the same seed."""
    torch.manual_seed(seed)
    random.seed(seed + 1)
    np.random.seed(seed + 2)
