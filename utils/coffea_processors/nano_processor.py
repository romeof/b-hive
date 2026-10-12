# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import awkward as ak
import numpy as np
from functools import reduce

from utils.coffea_processors.pf_candidate_and_vertex import PFCandidateAndVertexProcessing
from utils.coffea_processors.lz4_processor import LZ4Processing
from utils.dataset.structured_arrays import (
    structured_custom_array_from_event_tree,
    structured_array_from_event_truth_from_dict,
)

# BTV NanoAOD jet flavour: one integer code per jet in Jet_FlavSplit. Used for list truths;
# a name in this table wins over a branch of the same name in the file
flavour_code_nano = {
    "isG": 0,
    "isUD": 1,
    "isS": 2,
    "isC": 400,
    "isCC": 410,
    "isGCC": 411,
    "isB": 500,
    "isBB": 510,
    "isGBB": 511,
    "isLeptonicB": 520,
    "isLeptonicB_C": 521,
    "isTAU": 600,
    "isPU": 999,
    "isUndefined": 1000,
}


class NanoPFCandidateAndVertexProcessor(PFCandidateAndVertexProcessing):
    def callColumnAccumulator(self, output, events, flag, **kwargs):
        # flatten pT bins and eta bins for slicing
        pt_slice = np.logical_and(
            ak.to_numpy(ak.flatten(events[self.pt_key], axis=-1)) >= min(self.bins_pt),
            ak.to_numpy(ak.flatten(events[self.pt_key], axis=-1)) < max(self.bins_pt),
        )
        eta_slice = np.logical_and(
            ak.to_numpy(ak.flatten(events[self.eta_key], axis=-1)) >= min(self.bins_eta),
            ak.to_numpy(ak.flatten(events[self.eta_key], axis=-1)) < max(self.bins_eta),
        )

        truth_dict = (
            self.truths
            if isinstance(self.truths, dict)
            else {
                truth: (
                    [{"Jet_FlavSplit": [flavour_code_nano[truth]]}]
                    if truth in flavour_code_nano
                    # like the parent: any other name is a branch in the file, true where non-zero
                    else [{truth: [{"!=": 0}]}]
                )
                for truth in self.truths
            }
        )
        truth_arr = structured_array_from_event_truth_from_dict(
            events=events,
            truth_dict=truth_dict,
            jet_template=events[self.pt_key],
        )

        # no explicit gen match: jets whose flavour is in no truth (e.g. PU, undefined) are dropped by the truth OR
        data_slice = np.array(
            (pt_slice & eta_slice)
            & reduce(np.logical_or, [truth_arr[truth] for truth in truth_dict]),
            dtype=bool,
        )
        truth_arr = truth_arr[data_slice]
        # slice steps done in the structure array; custom features are appended after the base features
        global_arr = structured_custom_array_from_event_tree(
            events=events,
            data_slice=data_slice,
            keys=self.global_features,
            custom_keys=[
                key
                for dictionary in self.global_custom_features
                for key, value in dictionary.items()
            ],
            custom_formulas=[
                value
                for dictionary in self.global_custom_features
                for key, value in dictionary.items()
            ],
            precision=self.precision,
            feature_length=1,
            jet_template=events[self.pt_key],
        )
        cpf_arr = structured_custom_array_from_event_tree(
            events=events,
            data_slice=data_slice,
            keys=self.cpf,
            custom_keys=[
                key
                for dictionary in self.cpf_custom
                for key, value in dictionary.items()
            ],
            custom_formulas=[
                value
                for dictionary in self.cpf_custom
                for key, value in dictionary.items()
            ],
            precision=self.precision,
            feature_length=self.n_cpf,
            jet_template=events[self.pt_key],
        )
        npf_arr = structured_custom_array_from_event_tree(
            events=events,
            data_slice=data_slice,
            keys=self.npf,
            custom_keys=[
                key
                for dictionary in self.npf_custom
                for key, value in dictionary.items()
            ],
            custom_formulas=[
                value
                for dictionary in self.npf_custom
                for key, value in dictionary.items()
            ],
            precision=self.precision,
            feature_length=self.n_npf,
            jet_template=events[self.pt_key],
        )
        vtx_arr = structured_custom_array_from_event_tree(
            events=events,
            data_slice=data_slice,
            keys=self.vtx,
            custom_keys=[
                key
                for dictionary in self.vtx_custom
                for key, value in dictionary.items()
            ],
            custom_formulas=[
                value
                for dictionary in self.vtx_custom
                for key, value in dictionary.items()
            ],
            precision=self.precision,
            feature_length=self.n_vtx,
            jet_template=events[self.pt_key],
        )
        lt_arr = structured_custom_array_from_event_tree(
            events=events,
            data_slice=data_slice,
            keys=self.lt,
            custom_keys=[
                key
                for dictionary in self.lt_custom
                for key, value in dictionary.items()
            ],
            custom_formulas=[
                value
                for dictionary in self.lt_custom
                for key, value in dictionary.items()
            ],
            precision=self.precision,
            feature_length=self.n_lt,
            jet_template=events[self.pt_key],
        )

        # create an array with the process value
        process = np.ones(len(global_arr)) * flag

        glob_mask = reduce(
            np.logical_and,
            [~np.any(np.isnan(global_arr[key])) for key in global_arr.dtype.names],
        )
        if cpf_arr.dtype.names:
            cpf_mask = reduce(
                np.logical_and,
                [
                    ~np.any(np.isnan(cpf_arr[key]), axis=1)
                    for key in cpf_arr.dtype.names
                ],
            )
        else:
            cpf_mask = np.ones(len(global_arr))
        if npf_arr.dtype.names:
            npf_mask = reduce(
                np.logical_and,
                [
                    ~np.any(np.isnan(npf_arr[key]), axis=1)
                    for key in npf_arr.dtype.names
                ],
            )
        else:
            npf_mask = np.ones(len(global_arr))
        if vtx_arr.dtype.names:
            vtx_mask = reduce(
                np.logical_and,
                [~np.any(np.isnan(vtx_arr[key]), axis=1) for key in vtx_arr.dtype.names],
            )
        else:
            vtx_mask = np.ones(len(global_arr))
        if lt_arr.dtype.names:
            lt_mask = reduce(
                np.logical_and,
                [~np.any(np.isnan(lt_arr[key]), axis=1) for key in lt_arr.dtype.names],
            )
        else:
            lt_mask = np.ones(len(global_arr))

        nan_mask = reduce(np.logical_and, [glob_mask, cpf_mask, npf_mask, vtx_mask, lt_mask])

        return (
            global_arr[nan_mask],
            cpf_arr[nan_mask],
            npf_arr[nan_mask],
            vtx_arr[nan_mask],
            lt_arr[nan_mask],
            truth_arr[nan_mask],
            process[nan_mask],
        )


class LZ4NanoPFCandidateAndVertexProcessor(NanoPFCandidateAndVertexProcessor, LZ4Processing):
    pass
