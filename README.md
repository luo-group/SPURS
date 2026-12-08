# SPURS

**Protein stability prediction and function-preserving stabilization with pretrained protein models.**

[SPURS1 manuscript](https://www.nature.com/articles/s41467-025-67609-4) ·
[Hugging Face models and checkpoints](https://huggingface.co/cyclization9/SPURS/tree/main)

**The SPURSx manuscript will be out soon.**

![SPURS1, SPURS2, and SPURSx model overview](assets/overview.png)

One package, three model generations. Load a model with `spurs.pretrained`, parse
a structure once, and predict mutation effects.

| Model | Entry point | Use | Paper |
| --- | --- | --- | --- |
| **SPURSx** | `pretrained.spursx()` | Rank single substitutions with stability and sequence experts. | Coming soon. |
| **SPURS2** | `pretrained.spurs2()` | Predict stability changes for single and double mutations. | SPURSx manuscript, coming soon. |
| SPURS1 | `pretrained.spurs1()` | Original stability model, retained for compatibility. | [Nature Communications](https://www.nature.com/articles/s41467-025-67609-4) |

The original SPURS1 code and workflows are preserved at
[commit `45cf3d4`](https://github.com/luo-group/SPURS/commit/45cf3d40431f32ee503e2956df08fd3eb0517250)
([browse that version](https://github.com/luo-group/SPURS/tree/45cf3d40431f32ee503e2956df08fd3eb0517250)).
This release contains inference code and two minimal examples.

## Installation

Use Python 3.11. From a checkout of this release:

```bash
conda create -n spurs-inference python=3.11 pip -y
conda activate spurs-inference
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

For CPU inference, install the PyTorch wheel from
`https://download.pytorch.org/whl/cpu` instead. The examples select CUDA when
available; use `--device cpu` to select CPU explicitly.

Weights download automatically from
[Hugging Face](https://huggingface.co/cyclization9/SPURS) and
[Meta ESM](https://github.com/facebookresearch/esm) on first use. SPURS2 uses the
released stability checkpoint and ESM-2 backbone; SPURSx additionally loads the
ESM-2 650M sequence expert. A GPU is recommended.

## SPURS2: stability prediction

Run from the repository root:

```python
import torch
from spurs import pretrained
from spurs.inference import ALPHABET, parse_pdb

device = "cuda" if torch.cuda.is_available() else "cpu"
model, cfg = pretrained.spurs2(device=device)
pdb = parse_pdb(
    "data/inference_example/DOCK1_MOUSE.pdb",
    "DOCK1_MOUSE", "A", cfg, device=device,
)

with torch.no_grad():
    ddg = model(pdb, return_logits=True)  # (sequence_length, 20)

print(ddg[0, ALPHABET.index("A")].item())  # W1A, in kcal/mol
```

**Negative ddG indicates stabilization; positive ddG indicates destabilization.**
Wild-type substitutions have zero ddG. Columns follow
`ACDEFGHIKLMNPQRSTVWY`.

For double mutations, use the same model:

```python
mutations = [["V2C", "P3T"], ["W1A", "V2Y"]]
with torch.no_grad():
    ddg_double = model(pdb, return_logits=True, mutations=mutations)
print(ddg_double)  # one ddG per double mutant
```

The first double-mutation call computes a co-evolution prior with ESM-2 and
caches it by sequence in `~/.cache/spurs/jacobian/`. Set `SPURS_CACHE_DIR` to
choose another cache directory. The inference environment is sufficient;
no separate Jacobian environment is needed. The released combined-mutation
interface currently supports **exactly two substitutions per variant**.

Runnable example: `python examples/spurs2.py`, or
`python examples/spurs2.py --double`.

## SPURSx: function-preserving stabilization

```python
import torch
from spurs import pretrained
from spurs.inference import ALPHABET, parse_pdb

device = "cuda" if torch.cuda.is_available() else "cpu"
model, cfg = pretrained.spursx(device=device)
pdb = parse_pdb(
    "data/inference_example/DOCK1_MOUSE.pdb",
    "DOCK1_MOUSE", "A", cfg, device=device,
)

scores = model(pdb)  # NumPy array, shape (sequence_length, 20)
print(float(scores[0, ALPHABET.index("A")]))  # W1A combined score
```

**Higher SPURSx scores are preferred.** The score combines the stability expert
with ESM-2 mutant-minus-wild-type sequence logits:

```text
SPURSx score = 0.5 × (-1.69 × predicted ddG + ESM-2 logit difference)
```

Scores are relative to the wild type, whose score is zero. They are combined
expert scores, not ddG values. This example scores single substitutions.
Runnable example: `python examples/spursx.py`.

## Indexing and compatibility

Mutation strings use **1-based positions in the parsed chain sequence**.
These positions may differ from residue numbers in the PDB file. Both
single-substitution matrices exclude special tokens: sequence position `p`
maps to row `p - 1`, and the column is `ALPHABET.index(mutant_aa)`.

All three loaders return `(model, cfg)` and use the same `parse_pdb` interface.
Existing entry points remain available:
`get_SPURS`, `get_SPURS_from_hub`, `get_SPURS_multi_from_hub`,
`parse_pdb_for_mutation`, `get_SPURS2`, `get_SPURS2_from_hub`, and
`spurs.spursx.SPURSxESM`. The original SPURS1 keyword `return_logist=True`
is accepted alongside `return_logits=True`.

## Citation and acknowledgments

Please cite the SPURS1 manuscript:
[Generalizable and scalable protein stability prediction with rewired protein generative models](https://www.nature.com/articles/s41467-025-67609-4)
by Ziang Li and Yunan Luo, published in *Nature Communications*.

The SPURSx manuscript will be out soon.

```bibtex
@article{li2026spurs,
  title={Generalizable and scalable protein stability prediction with rewired protein generative models},
  author={Li, Ziang and Luo, Yunan},
  journal={Nature Communications},
  volume={17},
  pages={891},
  year={2026},
  doi={10.1038/s41467-025-67609-4}
}
```

Built on [ProteinMPNN](https://github.com/dauparas/ProteinMPNN),
[ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN),
[ESM](https://github.com/facebookresearch/esm),
[ByProt](https://github.com/BytedProtein/ByProt), and 
[pLMs-interpretability](https://github.com/zzhangzzhang/pLMs-interpretability)
See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY.md).
