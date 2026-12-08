"""SPURSx: combine the SPURS2 stability expert with an ESM-2 sequence expert."""

import esm
import torch

from spurs.inference import ALPHABET, DEFAULT_REPO, get_SPURS2_from_hub


class SPURSxESM(torch.nn.Module):
    """Score single substitutions with the released product-of-experts model.

    The returned NumPy matrix has shape (sequence_length, 20), in ALPHABET
    order. Higher scores favor function-preserving stabilization. Scores are
    relative to the wild type and are not ddG values.

    The existing SPURSxESM(scale=1.69) constructor remains supported.
    """

    def __init__(self, scale=1.69, device=None, repo_id=DEFAULT_REPO):
        super().__init__()
        self.scale = scale
        self.spurs2_model, self.cfg = get_SPURS2_from_hub(repo_id=repo_id, device=device)
        self.esm_model, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        self.esm_model.to(next(self.spurs2_model.parameters()).device)
        self.batch_converter = self.alphabet.get_batch_converter()
        self.eval()

    @torch.no_grad()
    def get_esm2_pred(self, sequence):
        """Compute ESM-2 mutant-minus-wild-type logits for the parent sequence."""
        _, _, tokens = self.batch_converter([("protein", sequence)])
        tokens = tokens.to(next(self.esm_model.parameters()).device)
        logits = self.esm_model(tokens, return_contacts=False)["logits"][0, 1:len(sequence) + 1]
        logits = logits[:, [self.alphabet.get_idx(aa) for aa in ALPHABET]]
        wt_indices = [ALPHABET.index(aa) for aa in sequence]
        wt = logits[torch.arange(len(sequence), device=logits.device), wt_indices].unsqueeze(1)
        return (logits - wt).cpu().numpy()

    @torch.no_grad()
    def forward(self, pdb):
        stability = self.spurs2_model(pdb, return_logits=True).detach().cpu().numpy()
        sequence = self.get_esm2_pred(pdb["seq"])
        return 0.5 * (-self.scale * stability + sequence)
