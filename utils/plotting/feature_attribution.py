# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np


plt.style.use(hep.cms.style.CMS)


def create_structured_array(attributions, feature_keys):
    dtype = np.dtype([(key, np.float32) for key in feature_keys])
    structured_attributions = np.empty(1, dtype=dtype)

    for attribution, key in zip(attributions, feature_keys):
        structured_attributions[key] = attribution
    return structured_attributions


def reduce_and_normalize_attributions(attributions):
    reduced = np.concatenate([a.sum(axis=0) if a.ndim > 1 else a for a in attributions])
    return reduced / reduced.max()


def plot_feature_attribution(
    attributions,
    feature_names,
    integer_names,
    output_path="feature_attributions.pdf",
    energy="13.6 TeV",
):
    attributions = reduce_and_normalize_attributions(attributions)
    flat_feature_keys = np.concatenate(feature_names)
    integer_mask = np.isin(flat_feature_keys, integer_names)

    sorting = np.argsort(attributions)
    sorted_attributions = attributions[sorting]
    sorted_integer_mask = integer_mask[sorting]
    sorted_feature_keys = flat_feature_keys[sorting]

    color = np.where(sorted_integer_mask, "#264653", "#2A9D8F")
    plt.figure(
        figsize=(
            max(len(sorted_feature_keys) / 4, 8),
            max(len(sorted_feature_keys) / 2, 6),
        )
    )
    plt.barh(
        np.arange(len(sorted_attributions)),
        sorted_attributions,
        align="center",
        color=color,
    )
    plt.xscale("log")
    plt.ylim(-1, len(sorted_feature_keys))
    plt.yticks(range(len(sorted_attributions)), sorted_feature_keys)
    plt.xlabel("normalized feature attribution")
    plt.ylabel("model inputs")
    hep.cms.label("Preliminary", rlabel=energy, com=13)
    plt.grid(which="minor", alpha=0.85)
    plt.grid(which="major", alpha=0.95, color="black")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    return create_structured_array(attributions, flat_feature_keys)