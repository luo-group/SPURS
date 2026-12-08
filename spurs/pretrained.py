"""One loading interface for all SPURS generations, inspired by esm.pretrained.

Every loader returns (model, config); parse_pdb accepts the returned config.
Imports are deferred so loading one generation does not load the others.
"""


def spurs1(device=None, repo_id="cyclization9/SPURS"):
    """Original SPURS stability model."""
    from .inference import get_SPURS_from_hub
    return get_SPURS_from_hub(repo_id=repo_id, device=device)


def spurs2(device=None, repo_id="cyclization9/SPURS"):
    """Unified single- and double-mutation stability model."""
    from .inference import get_SPURS2_from_hub
    return get_SPURS2_from_hub(repo_id=repo_id, device=device)


def spursx(device=None, repo_id="cyclization9/SPURS", scale=1.69):
    """SPURS2 + ESM-2 for function-preserving stabilization."""
    from .spursx import SPURSxESM
    model = SPURSxESM(scale=scale, device=device, repo_id=repo_id)
    return model, model.cfg
