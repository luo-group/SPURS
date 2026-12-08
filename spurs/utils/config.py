# Adapted from ByProt (Apache-2.0); modified for inference-only use.
# See THIRD_PARTY.md and licenses/byprot.txt.
"""Configuration helpers used by pretrained model adapters."""

from omegaconf import OmegaConf


def compose_config(**kwargs):
    return OmegaConf.create(kwargs)


def merge_config(default_cfg, override_cfg):
    return OmegaConf.merge(default_cfg, override_cfg)
