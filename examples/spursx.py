"""Run SPURSx on the included structure: python examples/spursx.py."""

import argparse

import pyrootutils
import torch

root = pyrootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)

from spurs import pretrained
from spurs.inference import ALPHABET, parse_pdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, cfg = pretrained.spursx(device=args.device)
    pdb = parse_pdb(root / "data/inference_example/DOCK1_MOUSE.pdb", "DOCK1_MOUSE", "A", cfg, device=args.device)
    scores = model(pdb)
    print("SPURSx score matrix:", scores.shape)
    print("W1A SPURSx score:", float(scores[0, ALPHABET.index("A")]))


if __name__ == "__main__":
    main()
