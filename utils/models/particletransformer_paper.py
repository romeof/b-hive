# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0
#
# Portions of this file are derived from:
#   - Particle Transformer, https://github.com/hqucms/weaver-core
#     SPDX-FileCopyrightText: Copyright (c) 2020 Huilin Qu
#     SPDX-License-Identifier: MIT
#   - PyTorch Image Models (timm), https://github.com/huggingface/pytorch-image-models
#     SPDX-FileCopyrightText: Copyright 2019 Ross Wightman
#     SPDX-License-Identifier: Apache-2.0
# Modified by the b-hive authors. Full license texts in LICENSES/.

"""Paper-faithful Particle Transformer (arXiv:2202.03772 / weaver ParticleTransformer).

Architecture matches official JetClass ParT:
  - particle embed (128, 512, 128) with LayerNorm + GELU
  - pair embed (64, 64, 64, 8) with BatchNorm + GELU, use_pre_activation_pair=False
  - pairwise features: log(clamp(x)) without +1
  - NormFormer-style Block with LN + GELU FFN
  - particle dropout 0.1; CLS dropout 0
  - 8 particle + 2 CLS blocks, d=128, 8 heads

Framework I/O follows ParticleTransformer2_JetClass (cpf name selection, JetClass ROC).
"""

from __future__ import annotations

import copy
import math
import warnings
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from scipy.special import softmax

from utils.models.base_model import Classifier_base


def delta_phi(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def delta_r2(eta1, phi1, eta2, phi2):
    return (eta1 - eta2) ** 2 + delta_phi(phi1, phi2) ** 2


def to_pt2(x, eps=1e-8):
    pt2 = x[:, :2].square().sum(dim=1, keepdim=True)
    if eps is not None:
        pt2 = pt2.clamp(min=eps)
    return pt2


def to_m2(x, eps=1e-8):
    m2 = x[:, 3:4].square() - x[:, :3].square().sum(dim=1, keepdim=True)
    if eps is not None:
        m2 = m2.clamp(min=eps)
    return m2


def to_ptrapphim(x, return_mass=True, eps=1e-8):
    # x: (N, 4, ...), dim1 : (px, py, pz, E)
    px, py, pz, energy = x[:, :4, :].split((1, 1, 1, 1), dim=1)
    pt = torch.sqrt(to_pt2(x, eps=eps))
    rapidity = 0.5 * torch.log((1 + (2 * pz) / (energy - pz).clamp(min=1e-20)).clamp(min=1e-21))
    phi = torch.atan2(py, px)
    if not return_mass:
        return torch.cat((pt, rapidity, phi), dim=1)
    m = torch.sqrt(to_m2(x, eps=eps))
    return torch.cat((pt, rapidity, phi, m), dim=1)


def pairwise_lv_fts_paper(xi, xj, num_outputs=4, eps=1e-8):
    """Paper / weaver pairwise_lv_fts_pp: log(clamp(x)), no +1."""
    pti, rapi, phii = to_ptrapphim(xi, False, eps=None).split((1, 1, 1), dim=1)
    ptj, rapj, phij = to_ptrapphim(xj, False, eps=None).split((1, 1, 1), dim=1)

    delta = delta_r2(rapi, phii, rapj, phij).sqrt()
    lndelta = torch.log(delta.clamp(min=eps))
    if num_outputs == 1:
        return lndelta

    ptmin = torch.minimum(pti, ptj)
    lnkt = torch.log((ptmin * delta).clamp(min=eps))
    lnz = torch.log((ptmin / (pti + ptj).clamp(min=eps)).clamp(min=eps))
    outputs = [lnkt, lnz, lndelta]

    if num_outputs > 3:
        xij = xi + xj
        lnm2 = torch.log(to_m2(xij, eps=eps))
        outputs.append(lnm2)

    assert len(outputs) == num_outputs
    return torch.cat(outputs, dim=1)


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in trunc_normal_.",
            stacklevel=2,
        )

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


class Embed(nn.Module):
    """Particle feature MLP: LN -> Linear -> GELU, dims e.g. (128, 512, 128)."""

    def __init__(self, input_dim, dims, normalize_input=True, activation="gelu"):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dim) if normalize_input else None
        module_list = []
        for dim in dims:
            module_list.extend(
                [
                    nn.LayerNorm(input_dim),
                    nn.Linear(input_dim, dim),
                    nn.GELU() if activation == "gelu" else nn.ReLU(),
                ]
            )
            input_dim = dim
        self.embed = nn.Sequential(*module_list)

    def forward(self, x):
        # x: (batch, seq_len, input_dim) from JetClass path, or (batch, C, P)
        if x.dim() == 3 and self.input_bn is not None and x.size(1) == self.input_bn.num_features:
            # (batch, C, P)
            x = self.input_bn(x)
            x = x.transpose(1, 2).contiguous()
        elif self.input_bn is not None:
            # (batch, P, C)
            x = self.input_bn(x.transpose(1, 2)).transpose(1, 2).contiguous()
        return self.embed(x)


class PairEmbed(nn.Module):
    """Pairwise 4-vector embed: BN + Conv1d + GELU, dims e.g. (64, 64, 64, num_heads)."""

    def __init__(
        self,
        pairwise_lv_dim,
        dims,
        remove_self_pair=False,
        use_pre_activation_pair=False,
        normalize_input=True,
        activation="gelu",
        eps=1e-8,
    ):
        super().__init__()
        self.pairwise_lv_dim = pairwise_lv_dim
        self.remove_self_pair = remove_self_pair
        self.out_dim = dims[-1]
        self.pairwise_lv_fts = partial(pairwise_lv_fts_paper, num_outputs=pairwise_lv_dim, eps=eps)

        input_dim = pairwise_lv_dim
        module_list = [nn.BatchNorm1d(input_dim)] if normalize_input else []
        for dim in dims:
            module_list.extend(
                [
                    nn.Conv1d(input_dim, dim, 1),
                    nn.BatchNorm1d(dim),
                    nn.GELU() if activation == "gelu" else nn.ReLU(),
                ]
            )
            input_dim = dim
        if use_pre_activation_pair:
            module_list = module_list[:-1]
        self.embed = nn.Sequential(*module_list)

    def forward(self, x):
        # x: (batch, 4, seq_len)
        batch_size, _, seq_len = x.size()
        offset = -1 if self.remove_self_pair else 0
        i, j = torch.tril_indices(seq_len, seq_len, offset=offset, device=x.device)
        xi = x[:, :, i]
        xj = x[:, :, j]
        pair_fts = self.pairwise_lv_fts(xi, xj)
        elements = self.embed(pair_fts)
        y = torch.zeros(
            batch_size, self.out_dim, seq_len, seq_len, dtype=elements.dtype, device=x.device
        )
        y[:, :, i, j] = elements
        y[:, :, j, i] = elements
        return y


class Block(nn.Module):
    """NormFormer-style transformer block with LayerNorm + GELU (paper ParT)."""

    def __init__(
        self,
        embed_dim=128,
        num_heads=8,
        ffn_ratio=4,
        dropout=0.1,
        attn_dropout=0.1,
        activation_dropout=0.1,
        scale_attn=True,
        scale_fc=True,
        scale_heads=True,
        scale_resids=True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.ffn_dim = embed_dim * ffn_ratio

        self.pre_attn_norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_dropout, batch_first=True
        )
        self.post_attn_norm = nn.LayerNorm(embed_dim) if scale_attn else nn.Identity()
        self.dropout = nn.Dropout(dropout)

        self.pre_fc_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, self.ffn_dim)
        self.act = nn.GELU()
        self.act_dropout = nn.Dropout(activation_dropout)
        self.post_fc_norm = nn.LayerNorm(self.ffn_dim) if scale_fc else nn.Identity()
        self.fc2 = nn.Linear(self.ffn_dim, embed_dim)

        self.c_attn = nn.Parameter(torch.ones(num_heads), requires_grad=True) if scale_heads else None
        self.w_resid = (
            nn.Parameter(torch.ones(embed_dim), requires_grad=True) if scale_resids else None
        )

    def forward(self, x, x_cls=None, padding_mask=None, attn_mask=None):
        if x_cls is not None:
            with torch.no_grad():
                padding_mask = torch.cat(
                    (torch.zeros_like(padding_mask[:, :1]), padding_mask), dim=1
                )
            residual = x_cls
            u = torch.cat((x_cls, x), dim=1)
            u = self.pre_attn_norm(u)
            x = self.attn(x_cls, u, u, key_padding_mask=padding_mask)[0]
        else:
            residual = x
            x = self.pre_attn_norm(x)
            # MultiheadAttention expects (L,L) or (B*num_heads, L, L)
            mask = None
            if attn_mask is not None:
                mask = attn_mask.reshape(-1, attn_mask.size(-2), attn_mask.size(-1))
            x = self.attn(x, x, x, key_padding_mask=padding_mask, attn_mask=mask)[0]

        if self.c_attn is not None:
            bsz, tgt_len, _ = x.size()
            x = x.view(bsz, tgt_len, self.num_heads, self.head_dim)
            x = x * self.c_attn.view(1, 1, self.num_heads, 1)
            x = x.reshape(bsz, tgt_len, self.embed_dim)
        x = self.post_attn_norm(x)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.pre_fc_norm(x)
        x = self.act(self.fc1(x))
        x = self.act_dropout(x)
        x = self.post_fc_norm(x)
        x = self.fc2(x)
        x = self.dropout(x)
        if self.w_resid is not None:
            residual = residual * self.w_resid
        x = x + residual
        return x


class ParticleTransformer_Paper_JetClass(Classifier_base):
    """JetClass ParT matching paper / weaver defaults, with b-hive I/O."""

    cpf_candidates = [
        "part_deta",
        "part_dphi",
        "part_logpt",
        "part_loge",
        "part_logpt_rel",
        "part_loge_rel",
        "part_deltaR",
        "part_charge",
        "part_isElectron",
        "part_isMuon",
        "part_isPhoton",
        "part_isChargedHadron",
        "part_isNeutralHadron",
        "part_tanhd0val",
        "part_tanhdzval",
        "part_d0err",
        "part_dzerr",
        "part_px",
        "part_py",
        "part_pz",
        "part_energy",
    ]

    classes = {
        "QCD": ["label_QCD"],
        "Hbb": ["label_Hbb"],
        "Hcc": ["label_Hcc"],
        "Hgg": ["label_Hgg"],
        "H4q": ["label_H4q"],
        "Hqql": ["label_Hqql"],
        "Zqq": ["label_Zqq"],
        "Wqq": ["label_Wqq"],
        "Tbqq": ["label_Tbqq"],
        "Tbl": ["label_Tbl"],
    }

    def __init__(
        self,
        config,
        num_classes=10,
        num_layers=8,
        num_cls_layers=2,
        num_heads=8,
        embed_dim=128,
        embed_dims=(128, 512, 128),
        pair_embed_dims=(64, 64, 64),
        for_inference=False,
        build_4v=False,
        **kwargs,
    ):
        # Notebook / scaling helpers pass num_enc; paper ParT uses num_layers.
        num_enc = kwargs.pop("num_enc", None)
        if num_enc is not None:
            num_layers = num_enc
        super().__init__(config, **kwargs)

        self.for_inference = for_inference
        self.build_4v = build_4v
        self.num_layers = num_layers
        self.num_cls_layers = num_cls_layers
        self.num_heads = num_heads
        self.embed_dim = embed_dims[-1] if embed_dims else embed_dim

        _, cpf_dim, _, _, _ = self.all_model_features_length()
        input_dim = cpf_dim - 4  # exclude trailing 4-vectors

        self.embed = Embed(input_dim, list(embed_dims), normalize_input=True, activation="gelu")
        self.pair_embed = PairEmbed(
            pairwise_lv_dim=4,
            dims=list(pair_embed_dims) + [num_heads],
            remove_self_pair=False,
            use_pre_activation_pair=False,
            normalize_input=True,
            activation="gelu",
        )

        block_cfg = dict(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            ffn_ratio=4,
            dropout=0.1,
            attn_dropout=0.1,
            activation_dropout=0.1,
            scale_attn=True,
            scale_fc=True,
            scale_heads=True,
            scale_resids=True,
        )
        self.blocks = nn.ModuleList([Block(**block_cfg) for _ in range(num_layers)])

        cls_cfg = copy.deepcopy(block_cfg)
        cls_cfg.update({"dropout": 0, "attn_dropout": 0, "activation_dropout": 0})
        self.cls_blocks = nn.ModuleList([Block(**cls_cfg) for _ in range(num_cls_layers)])

        self.norm = nn.LayerNorm(self.embed_dim)
        self.fc = nn.Linear(self.embed_dim, num_classes)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim), requires_grad=True)
        trunc_normal_(self.cls_token, std=0.02)

    def forward(self, inpt):
        _, cpf_features = inpt[0], inpt[1]
        cpf = cpf_features[:, :, :-4]
        cpf_4v = cpf_features[:, :, -4:]

        # padding: zero 4-momentum
        padding_mask = torch.eq(cpf_4v[:, :, 0], 0.0)  # True = pad
        mask = (~padding_mask).unsqueeze(1)  # (B, 1, P), True = real

        # embed: (B, P, C) -> BN expects (B, C, P)
        x = cpf.transpose(1, 2).contiguous()
        x = self.embed(x)
        x = x.masked_fill(~mask.transpose(1, 2), 0)

        v = cpf_4v.transpose(1, 2)  # (B, 4, P)
        attn_mask = self.pair_embed(v)  # (B, H, P, P)

        for block in self.blocks:
            x = block(x, x_cls=None, padding_mask=padding_mask, attn_mask=attn_mask)

        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        for block in self.cls_blocks:
            cls_tokens = block(x, x_cls=cls_tokens, padding_mask=padding_mask)

        output = self.fc(self.norm(cls_tokens.squeeze(1)))
        if self.for_inference:
            output = torch.softmax(output, dim=1)
        return output

    def calculate_roc_list(self, predictions, truth):
        if np.abs(np.mean(np.sum(predictions, axis=-1)) - 1) > 1e-3:
            predictions = softmax(predictions, axis=-1)

        preds = {}
        labels, discs, truths, vetos, xlabels, ylabels = [], [], [], [], [], []

        with np.errstate(divide="ignore", invalid="ignore"):
            for i_cl, class_name in enumerate(list(self.classes)):
                preds[class_name] = predictions[:, i_cl]
                if class_name == "QCD":
                    continue
                class_vs_QCD = np.where(
                    (preds[class_name] + preds["QCD"]) > 0,
                    preds[class_name] / (preds[class_name] + preds["QCD"]),
                    -1,
                )
                labels.append(class_name + "vsQCD")
                discs.append(class_vs_QCD)
                truths.append(truth == i_cl)
                vetos.append((truth == i_cl) | (truth == 0))
                xlabels.append(class_name + "-identification")
                ylabels.append("QCD mis-id.")

        return discs, truths, vetos, labels, xlabels, ylabels
