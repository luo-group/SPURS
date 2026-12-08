# Third-party code and assets

SPURS code is distributed under the original public repository's [MIT license](LICENSE).
Adapted components retain their upstream terms and attribution:

| Upstream | Components | License |
| --- | --- | --- |
| [ESM](https://github.com/facebookresearch/esm) | Adapted ESM-2 architecture and structural adapters | [MIT](licenses/esm.txt) |
| [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | Backbone parsing, featurization, graph model components | [MIT](licenses/mpnn.txt) |
| [ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) | Transfer-model implementation | [MIT](licenses/thermo.txt) |
| [ByProt](https://github.com/BytedProtein/ByProt) | Configuration, alphabet, model base, coordinate batching | [Apache-2.0](licenses/byprot.txt) |
| [ColabBio](https://github.com/sokrypton/ColabBio/blob/main/categorical_jacobian_esm2.ipynb) | Categorical Jacobian and contact-prior calculation | Source attribution retained in the adapted files |

Inference preparation removes training and plotting utilities from adapted files;
model parameters and scoring equations are preserved. The README overview reuses
architecture panels from the [original public SPURS1 figure](https://github.com/luo-group/SPURS/blob/45cf3d40431f32ee503e2956df08fd3eb0517250/figs/fig1_v2.png)
and the SPURS2 model schematic. The SPURSx panel uses Figure 1b from the SPURSx
model overview; only that figure panel is included in the release assets.

Pretrained weights are downloaded from their respective providers and remain
subject to those providers' terms.
