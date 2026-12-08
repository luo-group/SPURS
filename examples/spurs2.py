"""Run SPURS2 on the included structure: python examples/spurs2.py [--double]."""

import argparse

import pyrootutils
import torch

root = pyrootutils.setup_root(__file__, indicator="pyproject.toml", pythonpath=True)

from spurs import pretrained
from spurs.inference import ALPHABET, parse_pdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--double", action="store_true", help="Also predict two double mutants.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, cfg = pretrained.spurs2(device=args.device)
    pdb = parse_pdb(root / "data/inference_example/DOCK1_MOUSE.pdb", "DOCK1_MOUSE", "A", cfg, device=args.device)
    with torch.no_grad():
        ddg = model(pdb, return_logits=True)
    print("Single-mutation matrix:", tuple(ddg.shape))
    print("W1A ddG (kcal/mol):", ddg[0, ALPHABET.index("A")].item())
    if args.double:
        mutations = [["V2C", "P3T"], ["W1A", "V2Y"]]
        with torch.no_grad():
            values = model(pdb, return_logits=True, mutations=mutations)
        for mutation, value in zip(mutations, values.reshape(-1).tolist()):
            print(":".join(mutation), "ddG (kcal/mol):", value)


if __name__ == "__main__":
    main()
