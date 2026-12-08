"""Shared inference utilities."""

import logging
import random

import numpy as np
import torch


def get_logger(name=__name__):
    return logging.getLogger(name)


def seed_everything(seed, verbose=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if verbose:
        get_logger().info("Random seed set to %s.", seed)
    return seed
