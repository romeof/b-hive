# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

"""
Plots of a trained LightGBM BDT, made by ROCCurveTask (the ROC curves themselves come from
utils/plotting/roc.py). The calculations behind the plots are here too, as they only need the
predictions, the truth, the booster or the saved metrics, not the model class.
"""

import os
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib.cm import get_cmap

color_set_list = get_cmap("Dark2").colors
plt.style.use(hep.cms.style.CMS)


def _save(fig, output_dir, name):
    fig.tight_layout()
    path = os.path.join(output_dir, f"{name}.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"Saving to: {path}")
    plt.close(fig)


def _cms_label(ax):
    hep.cms.label("Preliminary", rlabel="13.6 TeV", ax=ax)


def _no_minor_ticks(ax):
    ax.tick_params(which="minor", left=False, right=False, bottom=False, top=False)


def get_class_colors(class_names, class_colors):
    cms_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = []
    fallback_idx = 0
    for name in class_names:
        if name in class_colors:
            colors.append(class_colors[name])
        else:
            colors.append(cms_colors[fallback_idx % len(cms_colors)])
            fallback_idx += 1
    return colors


# ======================================================================================================================
# Calculations
# ======================================================================================================================

def confusion_matrix(probabilities, truth, n_classes, normalize):
    """
    Confusion matrix (rows: true class, columns: predicted class = argmax of the probabilities).
    normalize "true": each row sums to 1 (efficiency), "pred": each column sums to 1 (purity).
    """
    cm = np.zeros((n_classes, n_classes))
    np.add.at(cm, (truth.astype(int), np.argmax(probabilities, axis=1)), 1)
    sums = cm.sum(axis={"true": 1, "pred": 0}[normalize], keepdims=True)
    return np.divide(cm, sums, out=np.zeros_like(cm), where=sums != 0)


def probabilities_by_true_class(probabilities, truth, class_names):
    if probabilities.shape[1] != len(class_names):
        raise ValueError(f"Predictions have {probabilities.shape[1]} columns, but the model has "
                         f"{len(class_names)} classes {class_names}")
    return {
        reference: {true: probabilities[truth == j, i] for j, true in enumerate(class_names)}
        for i, reference in enumerate(class_names)
    }


def feature_importances(booster, class_names):
    """
    Gain feature importances of a LightGBM booster (summed loss reduction of the splits on a feature).
    Returns {"global": (labels, values), class name: (labels, values), ...}, sorted by descending
    importance. Tree k of every iteration belongs to class k (LightGBM multiclass).
    """
    names = booster.feature_name()

    def _sorted(values):
        order = np.argsort(values, kind="stable")[::-1]
        return [names[i] for i in order], [values[i] for i in order]

    results = {"global": _sorted(booster.feature_importance(importance_type="gain"))}

    trees = booster.trees_to_dataframe()
    splits = trees[trees["split_feature"].notna()]
    for class_idx, class_name in enumerate(class_names):
        class_splits = splits[splits["tree_index"] % len(class_names) == class_idx]
        per_feature = class_splits.groupby("split_feature")["split_gain"].sum()
        results[class_name] = _sorted(per_feature.reindex(names, fill_value=0).to_numpy())

    return results


def load_training_curves(training_metrics_path, validation_metrics_path):
    """
    Loss and accuracy per boosting iteration from the training_metrics.npz and
    validation_metrics.npz of TrainingTask (law stores each dict as one pickled array).
    Returns {"logloss": {"train": array, "valid": array}, "accuracy": {...}}.
    """
    train = np.load(training_metrics_path, allow_pickle=True)["arr_0"].item()
    valid = np.load(validation_metrics_path, allow_pickle=True)["arr_0"].item()
    return {
        metric: {"train": np.asarray(train[f"{metric}_curve"]), "valid": np.asarray(valid[f"{metric}_curve"])}
        for metric in ("logloss", "accuracy")
    }


# ======================================================================================================================
# Plots
# ======================================================================================================================

def _heatmap(table, row_labels, column_labels, cbar_label, vmin, vmax, value_format, xlabel="", ylabel=""):
    n_rows, n_columns = table.shape
    width, height = plt.rcParams["figure.figsize"]
    fig, ax = plt.subplots(figsize=(max(width + 2, 1.3 * n_columns + 4), max(height, 1.0 * n_rows + 3)))

    cmap = get_cmap("Blues").copy()
    cmap.set_bad(color="lightgrey")
    im = ax.imshow(np.ma.masked_invalid(table), interpolation="nearest", cmap=cmap, aspect="auto",
                   vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    cbar.ax.tick_params(axis="y", which="minor", left=False, right=False)

    ax.set_xticks(np.arange(n_columns), column_labels)
    ax.set_yticks(np.arange(n_rows), row_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", length=0)
    _no_minor_ticks(ax)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = vmin + 0.5 * (vmax - vmin)
    for i in range(n_rows):
        for j in range(n_columns):
            if not np.isnan(table[i, j]):
                ax.text(j, i, format(table[i, j], value_format), ha="center", va="center",
                        color="white" if table[i, j] > threshold else "black")
    _cms_label(ax)
    return fig


def plot_confusion_matrix(cm, class_names, output_dir, normalize):
    cbar_label = {"true": "Fraction of true class", "pred": "Fraction of predicted class"}[normalize]
    fig = _heatmap(cm, class_names, class_names, cbar_label, vmin=0, vmax=1, value_format=".2f",
                   xlabel="Predicted class", ylabel="True class")
    _save(fig, output_dir, f"confusion_matrix_{normalize}_norm")


def plot_class_probabilities(probs_by_reference_class, output_dir, class_colors):
    """One plot per reference class: its predicted probability for the events of each true class."""
    true_class_names = list(next(iter(probs_by_reference_class.values())))
    colors = get_class_colors(true_class_names, class_colors)

    for reference_class, probs_by_true_class in probs_by_reference_class.items():
        fig, ax = plt.subplots()
        for (true_class, probs), color in zip(probs_by_true_class.items(), colors):
            ax.hist(probs, bins=50, range=(0, 1), histtype="step", color=color,
                    label=f"True {true_class} (n={len(probs)})")

        ax.set_xlabel(f"Probability of {reference_class}")
        ax.set_ylabel("Events")
        ax.set_yscale("log")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        _cms_label(ax)
        _save(fig, output_dir, f"class_probabilities_{reference_class}")


def _plot_importance_bar(labels, values, xlabel, color, output_dir, name):
    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(labels) + 1.5)), dpi=200)
    y = np.arange(len(labels))
    ax.barh(y, values, color=color)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15 * max(values))  # room for the value labels
    ax.set_xlabel(xlabel, fontsize=22)
    ax.tick_params(axis="both", labelsize=16)
    ax.tick_params(axis="y", length=0)
    _no_minor_ticks(ax)
    ax.grid(axis="x", alpha=0.3)
    for yi, v in zip(y, values):
        ax.text(v, yi, f" {v:.3g}", va="center", fontsize=12)
    _cms_label(ax)
    _save(fig, output_dir, name)


def plot_feature_importances(importances, output_dir, class_colors, top_k=15):
    """
    Bar plots of the `top_k` most important features, from `feature_importances`:
    feature_importance_gain_global and feature_importance_gain_<class> (trees of that class).
    """
    class_names = [name for name in importances if name != "global"]
    colors = dict(zip(class_names, get_class_colors(class_names, class_colors)))
    colors["global"] = color_set_list[0]

    for name, (labels, values) in importances.items():
        label = "Total gain" if name == "global" else f"Total gain ({name} trees)"
        _plot_importance_bar(labels[:top_k], values[:top_k], label, colors[name], output_dir,
                             f"feature_importance_gain_{name}")


def plot_training_curves(curves, output_dir):
    """Training and validation loss and accuracy per boosting iteration, from `load_training_curves`."""
    for metric, ylabel in (("logloss", "Log-loss"), ("accuracy", "Accuracy")):
        fig, ax = plt.subplots()
        for split, label, style in (("train", "Training", "-"), ("valid", "Validation", "--")):
            curve = curves[metric][split]
            ax.plot(np.arange(1, len(curve) + 1), curve, label=label, linestyle=style)
        ax.set_xlabel("Boosting iteration")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
        _cms_label(ax)
        _save(fig, output_dir, f"{metric}_curve")
