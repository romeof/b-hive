# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import os

import law
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from rich.progress import track
from scipy.special import softmax
from torch.utils.data import DataLoader

from tasks.base import BaseTask
from tasks.dataset import DatasetConstructorTask
from tasks.inference import InferenceTask
from tasks.parameter_mixins import (
    AttackDependency,
    DatasetDependency,
    TrainingDependency,
    TestAttackDependency,
    TestDatasetDependency,
    ValDatasetDependency,
    TrainingBDTDependency,
)
from tasks.training import TrainingTask
from utils.config.config_loader import ConfigLoader
from utils.plotting.roc import plot_roc_list, plot_losses
from utils.models.models import BTaggingModels
import torch



class ROCCurveTask(
    TrainingBDTDependency, TestAttackDependency, AttackDependency, TrainingDependency, TestDatasetDependency, DatasetDependency, ValDatasetDependency, BaseTask
):
    def store_parts(self):
        if self.model_type == "BDT":
            return self.bdt_store_parts()
        return super().store_parts()

    def requires(self):
        return {
            "training": TrainingTask.req(self),
            "inference": InferenceTask.req(self),
            "test_dataset": DatasetConstructorTask.req(
                self,
                dataset_version=self.test_dataset_version,
                filelist=self.test_filelist,
            ),
        }

    def output(self):
        return law.LocalDirectoryTarget(self.local_path())

    def run(self):
        if self.model_type == "BDT":
            return self.run_bdt()
        os.makedirs(self.local_path(), exist_ok=True)
        self.set_device()
        config = ConfigLoader.load_config(self.config)

        predictions = np.load(
            self.input()["inference"]["prediction"].path, allow_pickle=True
        )
        kinematics = np.load(
             self.input()["inference"]["kinematics"].path, allow_pickle=True
        )
        truth = np.load(self.input()["inference"]["truth"].path, allow_pickle=True)
        process = np.load(self.input()["inference"]["process"].path, allow_pickle=True)
        pts = kinematics[..., 0]
        etas = kinematics[..., 1]

        all_files = self.input()["test_dataset"]["file_list"].load()
        test_files = np.array([f for f in all_files if "test" in f])

        if issubclass(type(model := BTaggingModels(self.model_name, config)), torch.nn.Module):
            model = model.to(self.device)

        for proc_i, proc in enumerate(config["processes"]):
            print(f"Plotting ROC for {proc}")

            proc_mask = process == proc_i
            
            if (proc_mask==0).all():
                print(f'There is no {proc} process in your data!')
                continue
                
            pt_min = config.get(proc, {"pt_min": 0}).get("pt_min", 0)
            pt_max = config.get(proc, {"pt_max": np.inf}).get("pt_max", np.inf)

            eta_min = config.get(proc, {"eta_min": -np.inf}).get("eta_min", -np.inf)
            eta_max = config.get(proc, {"eta_max": np.inf}).get("eta_max", np.inf)

            if not (pt_min == 0 and pt_max == np.inf):
                pt_mask = np.logical_and(pts > pt_min, pts < pt_max)
            else:
                pt_mask = np.ones_like(proc_mask)
            if not (eta_min == -np.inf and eta_max == np.inf):
                eta_mask = np.logical_and(etas > eta_min, etas < eta_max)
            else:
                eta_mask = np.ones_like(proc_mask)
            mask = np.logical_and.reduce([proc_mask, pt_mask, eta_mask])

            discs, truths, vetos, labels, xlabels, ylabels = model.calculate_roc_list(
                predictions[mask], truth[mask]
            )

            labels = [label.replace(" (AUC)", "") for label in labels]  # Remove " (AUC)"

            plot_roc_list(
                discs=discs,
                truths=truths,
                vetos=vetos,
                labels=labels,
                xlabels=xlabels,
                ylabels=ylabels,
                output_directory=self.local_path(),
                pt_min=pt_min,
                pt_max=pt_max,
                name=proc,
                xmin=0, ymin=1e-5
            )

    def run_bdt(self):
        # BDT plotting is imported here so DNN runs do not load it
        from utils.plotting import bdt_plotting

        os.makedirs(self.local_path(), exist_ok=True)
        config = ConfigLoader.load_config(self.config)

        predictions = np.load(self.input()["inference"]["prediction"].path, allow_pickle=True)
        truth = np.load(self.input()["inference"]["truth"].path, allow_pickle=True)

        model = BTaggingModels(self.model_name, config)
        model.load(self.input()["training"]["best_model"].path)
        class_names = list(model.classes)

        print("Plotting ROC curves...")
        discs, truths, vetos, labels, xlabels, ylabels = model.calculate_roc_list(predictions, truth)
        plot_roc_list(
            discs=discs,
            truths=truths,
            vetos=vetos,
            labels=labels,
            xlabels=xlabels,
            ylabels=ylabels,
            output_directory=self.local_path(),
            pt_min=0,
            pt_max=np.inf,
            name=self.model_name,
            xmin=0,
            ymin=1e-5,
            object_label="",
        )

        print("Plotting confusion matrices...")
        for normalize in ("true", "pred"):
            cm = bdt_plotting.confusion_matrix(predictions, truth, len(class_names), normalize)
            bdt_plotting.plot_confusion_matrix(cm, class_names, self.local_path(), normalize)

        print("Plotting loss and accuracy curves...")
        curves = bdt_plotting.load_training_curves(
            self.input()["training"]["training_metrics"].path,
            self.input()["training"]["validation_metrics"].path,
        )
        bdt_plotting.plot_training_curves(curves, self.local_path())

        print("Plotting class probabilities...")
        probs = bdt_plotting.probabilities_by_true_class(predictions, truth, class_names)
        bdt_plotting.plot_class_probabilities(probs, self.local_path(), model.class_colors)

        print("Plotting feature importances...")
        importances = bdt_plotting.feature_importances(model.model, class_names)
        bdt_plotting.plot_feature_importances(importances, self.local_path(), model.class_colors)
