"""Compute and cache the co-evolution prior using the inference environment."""

import hashlib
import os
import tempfile
from pathlib import Path

import esm
import numpy as np
import torch

from .utils import get_categorical_jacobian, jac_to_con


def cal_con(sequence, device=None):
    """Compute the original centered, symmetric, APC-corrected Jacobian prior."""
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.to(target).eval()
    jacobian = get_categorical_jacobian(sequence, model, alphabet, target)
    esm_alphabet = "".join(alphabet.all_toks[4:24])
    alphabet_map = [esm_alphabet.index(aa) for aa in "AFILVMWYDEKRHNQSTGPC"]
    return jac_to_con(jacobian, alphabet_map)["contacts"]


def get_prior(sequence, device=None):
    """Reuse a sequence-specific cached prior, or compute it on first use."""
    cache_root = Path(os.environ.get("SPURS_CACHE_DIR", Path.home() / ".cache" / "spurs"))
    cache = cache_root / "jacobian"
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(("esm2_t33_650M_UR50D:categorical-v1:" + sequence).encode()).hexdigest()
    path = cache / (key + ".npy")
    if path.exists():
        prior = np.load(str(path), allow_pickle=False)
    else:
        prior = cal_con(sequence, device=device)
        handle, temporary = tempfile.mkstemp(prefix=key, suffix=".npy", dir=str(cache))
        os.close(handle)
        try:
            np.save(temporary, prior)
            os.replace(temporary, str(path))
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    if prior.shape != (len(sequence), len(sequence)) or not np.isfinite(prior).all():
        raise ValueError("Invalid co-evolution prior in " + str(path))
    return prior
