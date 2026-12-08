"""Checkpoint loading, structure parsing, and legacy SPURS entry points."""

from importlib import import_module
from inspect import signature
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from spurs.utils import seed_everything

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_REPO = "cyclization9/SPURS"


def _device(device):
    return device if device is not None else "cuda" if torch.cuda.is_available() else "cpu"


def _load(config_path, checkpoint_path, model_name, device):
    cfg = OmegaConf.load(config_path)
    cfg.model.pop("_target_", None)
    seed_everything(cfg.train.seed)
    module_name, class_name = {
        "spurs": ("spurs", "SPURS"),
        "spurs2": ("spurs2", "SPURS2"),
        "spurs_multi": ("spurs_multi", "SPURSMulti"),
    }[model_name]
    model_class = getattr(import_module("spurs.models.stability." + module_name), class_name)
    model = model_class(cfg.model)
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    checkpoint = torch.load(str(checkpoint_path), **load_kwargs)
    state_dict = {
        key[len("model."):]: value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith("model.")
    }
    model.load_state_dict(state_dict, strict=True)
    return model.to(_device(device)).eval(), cfg


def _from_hub(model_name, repo_id, device):
    config = hf_hub_download(repo_id=repo_id, filename=model_name + "/.hydra/config.yaml")
    checkpoint = hf_hub_download(repo_id=repo_id, filename=model_name + "/checkpoints/best.ckpt")
    return _load(config, checkpoint, model_name, device)


def _from_directory(ckpt_path, model_name, device):
    root = Path(ckpt_path)
    return _load(root / ".hydra/config.yaml", root / "checkpoints/best.ckpt", model_name, device)


def get_SPURS(ckpt_path, device=None):
    """Load the original SPURS model from an experiment directory."""
    return _from_directory(ckpt_path, "spurs", device)


def get_SPURS_from_hub(repo_id=DEFAULT_REPO, device=None):
    """Load the original SPURS model; returns (model, config)."""
    return _from_hub("spurs", repo_id, device)


def get_SPURS_multi_from_hub(repo_id=DEFAULT_REPO, device=None):
    """Load the original separate multi-mutation model."""
    return _from_hub("spurs_multi", repo_id, device)


def get_SPURS2(ckpt_path, device=None):
    """Load SPURS2 from an experiment directory."""
    return _from_directory(ckpt_path, "spurs2", device)


def get_SPURS2_from_hub(repo_id=DEFAULT_REPO, device=None):
    """Load SPURS2 for single and double mutations; returns (model, config)."""
    return _from_hub("spurs2", repo_id, device)


def parse_pdb(pdb_path, pdb_name, chain, cfg, device=None):
    """Parse one PDB chain into the shared SPURS input dictionary.

    Mutation positions refer to the parsed chain sequence, starting at 1.
    Model output row indices start at 0 and exclude special tokens.
    """
    from spurs.datamodules.datasets.data_utils import Alphabet
    from spurs.datamodules.datasets.utils import alt_parse_PDB, get_pdb

    structures = alt_parse_PDB(str(pdb_path), chain)
    if not structures:
        raise ValueError("No protein backbone found for chain {!r}.".format(chain))
    pdb = get_pdb(structures[0], pdb_name, pdb_name, check_assert=False)
    if any(aa not in ALPHABET for aa in pdb["seq"]):
        raise ValueError("The parsed chain must contain only the 20 standard amino acids.")
    pdb["mut_ids"] = torch.tensor([0])
    pdb["ddG"] = torch.tensor([[0]])
    pdb["append_tensors"] = torch.tensor([0])
    pdb["dataset"] = ["0"]
    pdb = Alphabet(**cfg["datamodule"]["alphabet"]).featurize([pdb])

    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(_device(device))
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        return value

    return move(pdb)


def parse_pdb_for_mutation(mut_info_list):
    """Encode the original SPURS multi-mutation input, e.g. [['V2C', 'P3T']]."""
    mut_ids, append_tensors = [], []
    for mutations in mut_info_list:
        positions, amino_acids = [], []
        for mutation in mutations:
            positions.append(int(mutation[1:-1]) - 1)
            amino_acids.extend([ALPHABET.index(mutation[0]), ALPHABET.index(mutation[-1])])
        mut_ids.append(positions)
        append_tensors.append(amino_acids)
    return torch.tensor(mut_ids), torch.tensor(append_tensors)


