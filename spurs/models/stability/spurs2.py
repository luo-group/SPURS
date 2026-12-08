from dataclasses import dataclass, field
from typing import List

import torch
from spurs.models import register_model
from spurs.models.stability.basemodel import BaseModel
from spurs.models.stability.protein_mpnn import ProteinMPNNConfig

from spurs.models.stability.modules.esm2 import ESM2
from spurs import utils
from spurs.models.stability.org_transfer_model import get_protein_mpnn
import torch.nn.functional as F
from spurs.models.stability.modules.esm2_adapter import ESM2WithStructuralAdatper
import torch.nn as nn
from .mlp import MLP, MLPConfig
from torch.nn import LayerNorm


log = utils.get_logger(__name__)


@dataclass
class SPURSMultiConfig:
    encoder: ProteinMPNNConfig = field(default_factory=ProteinMPNNConfig)
    adapter_layer_indices: List = field(default_factory=lambda: [-1, ])
    separate_loss: bool = True
    name: str = 'esm2_t33_650M_UR50D'
    dropout: float = 0.1
    mlp: MLPConfig = field(default_factory=MLPConfig)
    multi: MLPConfig = field(default_factory=MLPConfig)
    agg_type: str = 'sum'
    agg_dim: int = 128
    tune_multi_only: bool = False
    mlp_7: MLPConfig = field(default_factory=MLPConfig)
    up_dim: int = 256
    init_bias: float = -2.0
    alpha: float = 1
    sigmoid_shift: float = 0.0
    use_eps_gate: bool = False
    dddg_fit_mode: str = 'sum'
    ddg_fit_mode: str = 'sum'


@register_model('spurs2')
class SPURS2(BaseModel):
    _default_cfg = SPURSMultiConfig()

    def __init__(self, cfg) -> None:
        super().__init__(cfg)

        self.tune = cfg.encoder.tune
        self.use_input_decoding_order = cfg.encoder.use_input_decoding_order
        self.encoder = get_protein_mpnn(tune=cfg.encoder.tune)

        self.cfg.encoder.d_model = self.cfg.mlp.input_dim
        self.decoder = ESM2WithStructuralAdatper.from_pretrained(args=self.cfg, name=self.cfg.name)
        self.input_dim = self.cfg.mlp.input_dim


        self.cfg.mlp.input_dim = self.cfg.mlp.input_dim+1280 if self.cfg.mlp.flat_dim < 0 else self.cfg.mlp.input_dim+self.cfg.mlp.flat_dim
        self.mlp = MLP(self.cfg.mlp)

        if self.cfg.mlp.flat_dim > 0:
            self.flat_layers = nn.Linear(1280, self.cfg.mlp.flat_dim)
            self.dp = nn.Dropout(self.cfg.dropout)

        self.padding_idx = self.decoder.padding_idx
        self.mask_idx = self.decoder.mask_idx
        self.cls_idx = self.decoder.cls_idx
        self.eos_idx = self.decoder.eos_idx


        agg_dim = self.cfg.agg_dim if self.cfg.agg_type == 'concate' else self.cfg.mlp.input_dim

        self.aa_embedding = nn.Embedding(20, agg_dim)
        self.agg_type = self.cfg.agg_type
        if self.agg_type == 'concate':
            self.cfg.multi.input_dim = self.cfg.mlp.input_dim + agg_dim
        self.multi = MLP(self.cfg.multi)

        # 新增：根据参数冻结除 multi 以外的参数
        if getattr(self.cfg, "tune_multi_only", False):
            for name, param in self.named_parameters():
                if not name.startswith("multi."):
                    param.requires_grad = False



        self.alpha = self.cfg.alpha
        self.sigmoid_shift = self.cfg.sigmoid_shift
        self.activation_func = self.sigmoid_
        self.use_eps_gate = self.cfg.use_eps_gate
        self.dddg_fit_mode = self.cfg.dddg_fit_mode
        self.ddg_fit_mode = self.cfg.ddg_fit_mode

        self.flag = False
    def forward(self, batch, **kwargs):
        if 'mutations' in kwargs:
            for pair in kwargs['mutations']:
                if len(pair) != 2:
                    raise ValueError("SPURS2 currently supports exactly two substitutions per combined variant.")
                positions = []
                for mutation in pair:
                    position = int(mutation[1:-1]) - 1
                    if not 0 <= position < len(batch['seq']) or mutation[0] != batch['seq'][position]:
                        raise ValueError("Mutation does not match the parsed sequence: " + mutation)
                    if mutation[-1] not in 'ACDEFGHIKLMNPQRSTVWY':
                        raise ValueError("Unknown mutant amino acid: " + mutation)
                    positions.append(position)
                if positions[0] == positions[1]:
                    raise ValueError("Double mutations must target two different positions.")
        if 'multi' in batch['dataset'] or 'mutations' in kwargs:
            return self.forward_multi(batch, **kwargs)
        else:
            return self.forward_single(batch, **kwargs)

    def sigmoid_(self,x):
            # return torch.max(torch.sigmoid(x*self.alpha)-self.sigmoid_shift,torch.zeros_like(x))
            return torch.sigmoid(x*self.alpha)

    def forward_encoder(self,batch):
        X = batch['X']
        S = batch['S']
        mask = batch['mask']
        chain_M = batch['chain_M']
        chain_M_chain_M_pos = batch['chain_M_chain_M_pos']
        residue_idx = batch['residue_idx']
        chain_encoding_all = batch['chain_encoding_all']
        randn_1 = batch['randn_1']
        all_mpnn_hid, mpnn_embed, _ = self.encoder(X, S, mask, chain_M, residue_idx, chain_encoding_all, None,self.use_input_decoding_order)

        all_mpnn_hid = torch.cat([all_mpnn_hid[0],mpnn_embed,all_mpnn_hid[1],all_mpnn_hid[2]],dim=-1)

        return all_mpnn_hid



    def _parse_pdb_inference(self, batch, mutations,con_array):
        ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
        mut_ids = []
        append_tensors = []
        con_values = []
        for mut in mutations:
            assert len(mut) == 2
            mut_id1 = int(mut[0][1:-1])-1
            mut_id2 = int(mut[1][1:-1])-1
            mut_ids.append([mut_id1, mut_id2])


            wt1 = mut[0][0]
            mut1 = mut[0][-1]
            wt2 = mut[1][0]
            mut2 = mut[1][-1]
            append_tensor = torch.LongTensor([
                ALPHABET.index(wt1),
                ALPHABET.index(mut1),
                ALPHABET.index(wt2),
                ALPHABET.index(mut2)])
            append_tensor = append_tensor.int()
            append_tensors.append(append_tensor)

            con_value1, con_value2 = con_array[mut_id1,mut_id2], con_array[mut_id2,mut_id1]
            con_value = (con_value1 + con_value2) / 2.0
            con_values.append(con_value)
        batch['mut_ids'] = torch.tensor(mut_ids).to(batch['feats'].device)
        batch['append_tensors'] = torch.stack(append_tensors, dim=0).to(batch['feats'].device)
        batch['con_value'] = torch.tensor(con_values).float().to(batch['feats'].device)
        return batch

    def forward_multi(self,batch, **kwargs):
        batch['feats'] = self.forward_encoder(batch)

        batch['feats'] = batch['feats'][:,:,:self.input_dim]
        encoder_out = {'feats':F.pad(batch['feats'], (0, 0, 1, 1))}

        init_pred = batch['tokens']
        # need to rethink
        decoder_out = self.decoder(
            tokens=init_pred,
            encoder_out=encoder_out,
        )

        representation = decoder_out['representations'][-1]
        if self.cfg.mlp.flat_dim > 0:

            flat_representation = self.flat_layers(representation)
            flat_representation = self.dp(flat_representation)
            flat_representation = F.gelu(flat_representation)
            representation = flat_representation

        representation = torch.cat([representation, encoder_out['feats']], dim=-1)

        if 'return_logits' in kwargs and kwargs['return_logits']:
            from spurs.jacobian.cal_eps import get_prior
            jacobian = get_prior(batch['seq'], device=batch['tokens'].device)
            batch = self._parse_pdb_inference(batch, kwargs['mutations'], jacobian)



        batch['mut_ids'] = batch['mut_ids'] if isinstance(batch['mut_ids'], torch.Tensor) else torch.tensor(batch['mut_ids'])
        mask = batch['mut_ids']>-1
        batch['mut_ids'] = torch.clamp(batch['mut_ids'], min=0)


        shifed_mut_ids = batch['mut_ids'].to(representation.device)+1
        muted_id_representation = representation[:, shifed_mut_ids.long()] # [B, H]
        batch['muted_id_representation'] = muted_id_representation

        pre_output = self.mlp(batch)

        ddg_out = pre_output.squeeze(0)
        batch['append_tensors'] = batch['append_tensors'].reshape(batch['append_tensors'].size(0),-1,2)


        indices = batch['append_tensors'].long()
        indices = torch.clamp(indices, min=0)  # 将 -1 替换为 0 或其他有效值
        ddg_out = torch.take_along_dim(ddg_out, indices, dim=-1)  # [B, 2, 2]
        ddg_out = ddg_out[:, :, 1] - ddg_out[:, :, 0]  # [B, 2]



        batch['append_tensors'] = torch.clamp(batch['append_tensors'], min=0)

        mut_aa_representation = self.aa_embedding(batch['append_tensors'][:,:,1].long())

        positional_representation = batch['muted_id_representation'].clone()
        if self.agg_type == 'sum':
            batch['muted_id_representation'] = batch['muted_id_representation']+ mut_aa_representation.unsqueeze(0)
        elif self.agg_type == 'concate':
            batch['muted_id_representation'] = torch.cat([batch['muted_id_representation'], mut_aa_representation.unsqueeze(0)], dim=-1)

        d_1,b,d_10,dim = batch['muted_id_representation'].shape
        batch['muted_id_representation'] = batch['muted_id_representation']*mask.unsqueeze(0).unsqueeze(-1).expand(-1,-1,-1,dim).to(batch['muted_id_representation'].device)

        ddg_out = ddg_out*mask.to(ddg_out.device)
        batch['muted_id_representation'] = batch['muted_id_representation'].sum(2)

        dddg_out = self.multi(batch)

        eps = batch['con_value']
        esp_gate = self.activation_func(eps)
        ddg = esp_gate* dddg_out.squeeze() + ddg_out.sum(1)

        # print(eps)
        if 'return_seperate' in kwargs and kwargs['return_seperate']:
            return esp_gate* dddg_out.squeeze(), ddg_out
        if torch.isnan(ddg).any():
            breakpoint()
        return ddg

    def forward_encoder_single(self,batch):
        X = batch['X']
        S = batch['S']
        mask = batch['mask']
        chain_M = batch['chain_M']
        chain_M_chain_M_pos = batch['chain_M_chain_M_pos']
        residue_idx = batch['residue_idx']
        chain_encoding_all = batch['chain_encoding_all']
        randn_1 = batch['randn_1']
        all_mpnn_hid, mpnn_embed, _ = self.encoder(X, S, mask, chain_M, residue_idx, chain_encoding_all, None,self.use_input_decoding_order)

        all_mpnn_hid = torch.cat([all_mpnn_hid[0],mpnn_embed,all_mpnn_hid[1],all_mpnn_hid[2]],dim=-1)

        return all_mpnn_hid

    def forward_single(self, batch, **kwargs):
        if not self.tune:
            with torch.no_grad():
                batch['feats'] = self.forward_encoder_single(batch)
        else:
            batch['feats'] = self.forward_encoder_single(batch)

        batch['feats'] = batch['feats'][:,:,:self.input_dim]
        encoder_out = {'feats':F.pad(batch['feats'], (0, 0, 1, 1))}

        init_pred = batch['tokens']

        decoder_out = self.decoder(
            tokens=init_pred,
            encoder_out=encoder_out,
        )

        representation = decoder_out['representations'][-1]
        if self.cfg.mlp.flat_dim > 0:

            flat_representation = self.flat_layers(representation)
            flat_representation = self.dp(flat_representation)
            flat_representation = F.gelu(flat_representation)
            representation = flat_representation

        representation = torch.cat([representation, encoder_out['feats']], dim=-1)

        if 'return_logits' in kwargs and kwargs['return_logits']:
            wt=batch['seq']

            # logits = decoder_out['logits'].squeeze()
            # return logits[1:-1]

            shifted_mut_ids = torch.repeat_interleave(torch.arange(1, 1+len(wt)), 20)
            muted_id_representation = representation[:, shifted_mut_ids.long()]
            batch['muted_id_representation'] = muted_id_representation
            pre_output = self.mlp(batch)

            ddg_out = pre_output.squeeze()[:,:20]
            mt_aa = torch.arange(20).repeat(len(wt))


            ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
            wt_aa = torch.repeat_interleave(torch.tensor([ALPHABET.index(s) for s in wt]), 20)
            num_classes = 20

            mt_aa_one_hot = F.one_hot(mt_aa, num_classes=num_classes).to(representation.device)
            wt_aa_one_hot = F.one_hot(wt_aa, num_classes=num_classes).to(representation.device)

            ddg_out_aa = (ddg_out*mt_aa_one_hot).sum(-1)
            ddg_out_wt_aa = (ddg_out*wt_aa_one_hot).sum(-1)
            ddg = ddg_out_aa - ddg_out_wt_aa

            if 'return_esm_logist' in kwargs and kwargs['return_esm_logist']:
                logits = decoder_out['logits'].squeeze()[1:-1]
                esm_token_2_idx = {'<cls>': 0, '<pad>': 1, '<eos>': 2, '<unk>': 3, 'L': 4, 'A': 5, 'G': 6, 'V': 7, 'S': 8, 'E': 9, 'R': 10, 'T': 11, 'I': 12, 'D': 13, 'P': 14, 'K': 15, 'Q': 16, 'N': 17, 'F': 18, 'Y': 19, 'M': 20, 'H': 21, 'W': 22, 'C': 23, 'X': 24, 'B': 25, 'U': 26, 'Z': 27, 'O': 28, '.': 29, '-': 30, '<null_1>': 31, '<mask>': 32}
                logits = logits[:, [esm_token_2_idx[s] for s in ALPHABET]]
                wt_logits = logits[torch.arange(len(wt)), [ALPHABET.index(s) for s in batch['seq']]].unsqueeze(-1)
                logits = logits - wt_logits
                return ddg.reshape(-1,20), logits
            return ddg.reshape(-1,20)

        batch['mut_ids'] = batch['mut_ids'] if isinstance(batch['mut_ids'], torch.Tensor) else torch.tensor(batch['mut_ids'])
        shifed_mut_ids = batch['mut_ids'].to(representation.device)+1
        muted_id_representation = representation[:, shifed_mut_ids.long()] # [B, H]
        batch['muted_id_representation'] = muted_id_representation
        pre_output = self.mlp(batch)

        ddg_out = pre_output.squeeze()[:,:-1]

        ddg_out_aa = (ddg_out*batch['append_tensors'][:,20:]).sum(-1)
        ddg_out_wt_aa = (ddg_out*batch['append_tensors'][:,:20]).sum(-1)
        ddg = ddg_out_aa - ddg_out_wt_aa
        ddg[torch.isnan(ddg)] = 10000

        return ddg
