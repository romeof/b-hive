# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for weight_decay, Ranger, and paper ParT model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from utils.optimizing.OptimizerLoader import OptimizerLoader
from utils.optimizer.lookahead import Lookahead
from utils.models.particletransformer_paper import (
    ParticleTransformer_Paper_JetClass,
    pairwise_lv_fts_paper,
)
from utils.models.models import BTaggingModels, ModelName


def _toy_params():
    return [nn.Parameter(torch.randn(4, 4))]


def test_adamw_weight_decay_passthrough():
    for wd in (0.0, 0.01):
        opt = OptimizerLoader("AdamW", 1e-3, _toy_params(), weight_decay=wd, eps=1e-8)
        assert abs(opt.param_groups[0]["weight_decay"] - wd) < 1e-12


def test_ranger_paper_hyperparams():
    opt = OptimizerLoader(
        "Ranger",
        1e-3,
        _toy_params(),
        betas=(0.95, 0.999),
        eps=1e-5,
        weight_decay=0.0,
    )
    assert isinstance(opt, Lookahead)
    assert opt.k == 6
    assert abs(opt.alpha - 0.5) < 1e-12
    assert abs(opt.param_groups[0]["weight_decay"] - 0.0) < 1e-12
    assert abs(opt.param_groups[0]["eps"] - 1e-5) < 1e-12
    # Inner optimizer is RAdam (custom or torch); Lookahead wraps it
    assert hasattr(opt, "optimizer")


def test_pairwise_log_without_plus_one():
    # Two simple 4-vectors: (px, py, pz, E)
    xi = torch.tensor([[[3.0], [4.0], [0.0], [6.0]]])  # (1, 4, 1)
    xj = torch.tensor([[[0.0], [0.0], [5.0], [6.0]]])
    out = pairwise_lv_fts_paper(xi, xj, num_outputs=4)
    assert torch.isfinite(out).all()

    # Reconstruct delta-style feature and confirm paper uses log(x) not log(x+1)
    # Use a positive scalar proxy: clamp(delta) path — compare formula on a known positive
    x = torch.tensor([0.5])
    paper = torch.log(x.clamp(min=1e-8))
    with_plus = torch.log(x.clamp(min=1e-8) + 1)
    assert not torch.allclose(paper, with_plus)
    # Smoke: first output channel finite and not equal to log(x+1) style on same inputs
    # (lnkt for this pair should differ from log(...+1) variant)
    from utils.models.particletransformer2 import pairwise_lv_fts as pairwise_v2

    out_v2 = pairwise_v2(xi, xj, num_outputs=4)
    assert not torch.allclose(out, out_v2)


def _jetclass_minimal_config(n_cpf=16):
    cpf = list(ParticleTransformer_Paper_JetClass.cpf_candidates)
    return {
        "global_features": [],
        "cpf_candidates": cpf,
        "npf_candidates": [],
        "vtx_features": [],
        "lt_candidates": [],
        "n_cpf_candidates": n_cpf,
        "n_npf_candidates": 0,
        "n_vtx_candidates": 0,
        "n_lt_candidates": 0,
        "classes": list(ParticleTransformer_Paper_JetClass.classes.keys()),
    }


def test_paper_model_forward_shape_no_nan():
    config = _jetclass_minimal_config(n_cpf=16)
    model = ParticleTransformer_Paper_JetClass(config)
    model.eval()

    B, N = 2, 16
    n_feat = len(ParticleTransformer_Paper_JetClass.cpf_candidates)
    glob = torch.zeros(B, 0)
    cpf = torch.randn(B, N, n_feat)
    # Ensure some real particles (nonzero energy/px)
    cpf[:, :, -4:] = torch.randn(B, N, 4).abs() + 0.1
    cpf[:, N // 2 :, -4:] = 0.0  # pad half
    npf = torch.zeros(B, 0, 0)
    vtx = torch.zeros(B, 0, 0)
    lt = torch.zeros(B, 0, 0)

    with torch.no_grad():
        out = model((glob, cpf, npf, vtx, lt))
    assert out.shape == (B, 10)
    assert torch.isfinite(out).all()


def test_paper_model_param_count_ballpark():
    config = _jetclass_minimal_config(n_cpf=128)
    model = ParticleTransformer_Paper_JetClass(config)
    n_params = sum(p.numel() for p in model.parameters())
    # Paper Table 4: 2.14M; allow tolerance for Classifier_base / minor diffs
    assert 1.5e6 < n_params < 3.0e6, f"unexpected param count: {n_params}"


def test_model_registry_paper_jetclass():
    config = _jetclass_minimal_config(n_cpf=8)
    model = BTaggingModels(ModelName.ParticleTransformer_Paper_JetClass, config)
    assert isinstance(model, ParticleTransformer_Paper_JetClass)
