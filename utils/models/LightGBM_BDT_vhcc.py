# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

from utils.models.baseBDT_LightGBM import BaseLightBDTClassifier

# example BDTs of the VH(cc) analysis (in the 2L channel), config/BDT_ZLL.yml.

vhcc_class_colors = {
    "Top": "#00BFFF",
    "ZJets": "#ADFF2F",
    "WJets": "#F6D608",
    "VV": "#FFA07A",
    "WW": "#FFA07A",
    "QCD": "#D3D3D3",
    "STop": "#0000b2",
    "DY_bx": "#196f3d",
    "DY_cx": "#52be80",
    "DY_ll": "#ADFF2F",
    "WJets_bx": "#895800",
    "WJets_cx": "#e59400",
    "WJets_ll": "#F6D608",
    "Hcc": "#9d00ff",
    "Hbb": "#ff0000",
    "DYjets": "#23750B",
    "Wjets": "#F6D608",
}


# Used by tests/test_bdt.sh - Multiclass Test
class VHccBDT_multiclass_test(BaseLightBDTClassifier):
    class_colors = vhcc_class_colors
    classes = {
        "Top": ["isTT_dilep", "isTT_semilep"],
        "DYjets": ["is_DY_incl"],
        "Hcc": ["is2L_cc"],
    }
    features = [
        "V_candidate_pt", "dilep_dr", "dilep_deltaPhi", "dilep_deltaEta", "dijet_dr",
        "dijet_deltaPhi", "dijet_deltaEta", "VH_deltaPhi", "dijet_CvsL_max", "dijet_CvsL_min",
        "dijet_CvsB_max", "dijet_CvsB_min", "deltaR_l2_j1", "deltaR_l2_j2", "deltaR_l1_j1",
        "deltaR_l1_j2", "nJetGood", "pt_asymmetry", "c_centrality", "CvsL_over_CvsB_max",
        "CvsL_over_CvsB_min", "Cvsl_sum", "Cvsb_sum", "V_candidate_mass", "dijet_m", "dijet_pt",
        "dijet_pt_max", "dijet_pt_min", "VH_pt_ratio",
    ]


# Multiclass
class VHccBDT_3C_2L_incl(BaseLightBDTClassifier):
    class_colors = vhcc_class_colors
    classes = {
        "Hcc": ["is2L_cc"],
        "DYjets": ["is_DY_incl"],
        "Top": ["isTT_dilep", "isTT_semilep"],
    }
    features = [
        "V_candidate_pt", "dilep_dr", "dilep_deltaPhi", "dilep_deltaEta", "dijet_dr",
        "dijet_deltaPhi", "dijet_deltaEta", "dijet_CvsL_max", "dijet_CvsL_min", "dijet_CvsB_max",
        "dijet_CvsB_min", "VH_deltaPhi", "deltaR_l2_j1", "deltaR_l2_j2", "deltaR_l1_j1",
        "deltaR_l1_j2", "nJetGood", "pt_asymmetry", "c_centrality", "CvsL_over_CvsB_max",
        "CvsL_over_CvsB_min", "Cvsl_sum", "Cvsb_sum", "V_candidate_mass", "dijet_m", "dijet_pt",
        "dijet_pt_max", "dijet_pt_min", "VH_pt_ratio",
    ]


class VHccBDT_6C_2L_flav(BaseLightBDTClassifier):
    class_colors = vhcc_class_colors
    classes = {
        "Hcc": ["is2L_cc"],
        "Hbb": ["is2L_bb"],
        "DY_bx": ["is_DY_bx"],
        "DY_cx": ["is_DY_cx"],
        "DY_ll": ["is_DY_ll"],
        "Top": ["isTT_dilep", "isTT_semilep"],
    }
    features = [
        "V_candidate_pt", "dilep_dr", "dilep_deltaPhi", "dilep_deltaEta", "dijet_dr",
        "dijet_deltaPhi", "dijet_deltaEta", "dijet_CvsL_max", "dijet_CvsL_min", "dijet_CvsB_max",
        "dijet_CvsB_min", "VH_deltaPhi", "deltaR_l2_j1", "deltaR_l2_j2", "deltaR_l1_j1",
        "deltaR_l1_j2", "nJetGood", "pt_asymmetry", "c_centrality", "CvsL_over_CvsB_max",
        "CvsL_over_CvsB_min", "Cvsl_sum", "Cvsb_sum", "V_candidate_mass", "dijet_m", "dijet_pt",
        "dijet_pt_max", "dijet_pt_min", "VH_pt_ratio",
    ]
