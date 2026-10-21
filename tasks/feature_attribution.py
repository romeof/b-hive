# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import json
import os
import warnings

import law
import luigi

from tasks.base import BaseTask
from tasks.dataset import DatasetConstructorTask
from tasks.parameter_mixins import (
    AttackDependency,
    DatasetDependency,
    TestAttackDependency,
    TestDatasetDependency,
    TrainingDependency,
    ValDatasetDependency,
)
from tasks.training import TrainingTask
from utils.adversarial_attacks.pick_attack import pick_attack
from utils.config.config_loader import ConfigLoader
from utils.loss.LossFunctionLoader import LossFunctionLoader
from utils.models.models import BTaggingModels
from utils.plotting.feature_attribution import plot_feature_attribution
from utils.torch.DatasetLoader import DatasetLoader
from utils.weighting.batches import expected_batches, sum_over_classes


def import_libraries():
    from torch.utils.data import DataLoader
    import numpy as np
    import torch

    return DataLoader, np, torch


warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="You are using `torch.load` with `weights_only=False`.*",
)

law.contrib.load("numpy")


class FeatureAttributionTask(
    TestAttackDependency,
    AttackDependency,
    TrainingDependency,
    TestDatasetDependency,
    DatasetDependency,
    ValDatasetDependency,
    BaseTask,
):
    ig_n_steps = luigi.IntParameter(
        default=50,
        description="Number of Integrated Gradients interpolation steps per batch. Lower values are faster.",
    )
    ig_method = luigi.Parameter(
        default="gausslegendre",
        description="Integrated Gradients approximation method (e.g. gausslegendre, riemann_right, riemann_left, riemann_middle, riemann_trapezoid).",
    )
    ig_internal_batch_size = luigi.IntParameter(
        default=0,
        description="Internal batch size used by Captum for interpolation steps. 0 disables internal chunking.",
    )
    ig_max_batches = luigi.IntParameter(
        default=-1,
        description="Maximum number of dataloader batches to process for attribution. -1 uses all batches.",
    )

    def store_parts(self):
        # the IG settings change the attribution values, so they must give a new output directory
        parts = super().store_parts()
        parts += (f"ig_{self.ig_method}",)
        parts += (f"ig_steps_{self.ig_n_steps}",)
        return parts

    def requires(self):
        return {
            "training": TrainingTask.req(self),
            "test_dataset": DatasetConstructorTask.req(
                self,
                dataset_version=self.test_dataset_version,
                filelist=self.test_filelist,
            ),
        }

    def output(self):
        return {
            "feature_attributions_array": self.local_target("feature_attributions.npy"),
            "feature_attributions_plot": self.local_target("feature_attributions.pdf"),
        }

    def run(self):
        DataLoader, np, torch = import_libraries()

        self.set_device()
        config = ConfigLoader.load_config(self.config)
        self.output()["feature_attributions_array"].parent.touch()

        print("Build model")
        if issubclass(type(model := BTaggingModels(self.model_name, config)), torch.nn.Module):
            model = model.to(self.device)
            model.create_integers_defaults()
            model.create_feature_shapes()
            model.mixed_precision = self.mixed_precision
            model.use_torch_compile = self.use_torch_compile
            best_model = torch.load(
                self.input()["training"]["best_model"].path,
                map_location=torch.device(self.device),
                weights_only=False,
            )
            model.load_state_dict(best_model["model_state_dict"])
        else:
            raise NotImplementedError("Feature attribution task currently supports only PyTorch models.")

        print(
            rf"Applying {self.test_attack} attack (attack_magnitude={self.test_attack_magnitude}, n_iterations={self.test_attack_iterations}, attack_uncertainty={self.test_attack_uncertainty})."
        )
        epsilon_dir = (
            self.input()["test_dataset"]["file_list"].path.strip("processed_files.txt")
            + "epsilons/"
        )

        attack = pick_attack(
            attack=self.test_attack,
            device=self.device,
            input_keys=model.input_feature_names(),
            integer_positions=model.integers,
            default_values=model.defaults,
            epsilon=self.test_attack_magnitude,
            epsilon_factors=self.test_attack_individual_factors,
            iterations=self.test_attack_iterations,
            reduce=self.test_attack_reduce,
            restrict_impact=self.test_attack_restrict_impact,
            number_classes=len(model.classes),
            overshoot=self.test_attack_overshoot,
            epsilon_dir=epsilon_dir,
            store_path=self.local_path(""),
            uncertainty=self.test_attack_uncertainty,
        )

        print("Loading dataset")
        files = self.input()["test_dataset"]["file_list"].load().split("\n")
        if files and (not os.path.exists(files[-1])):
            files = files[:-1]

        datasetClass = DatasetLoader(config["dataset"])
        weights_file = self.input()["test_dataset"]["weights"].path
        with open(weights_file, "r") as f:
            metadata = json.load(f)

        chunk_sizes = sum_over_classes(metadata["chunk_size_per_truth"], model.classes, list(config["truths"]))

        expected_test_number_of_batches, _ = expected_batches(
            chunk_sizes,
            self.batch_size,
            self.n_threads,
            mode="test",
        )

        test_data = datasetClass(
            files=files,
            model_classes=model.classes,
            config=config,
            data_type="inference",
            verbose=self.verbose,
            batch_size=self.batch_size,
            out_precision=self.testing_precision,
            add_kwargs=model.get_dataset_kwargs(),
        )
        test_dataloader = DataLoader(
            test_data,
            batch_size=None,
            num_workers=self.n_threads,
            pin_memory=True,
        )
        test_dataloader.nits_expected = expected_test_number_of_batches

        loss_function = LossFunctionLoader(self.loss_function)
        print(
            rf"Feature attribution settings: n_steps={self.ig_n_steps}, method={self.ig_method}, internal_batch_size={self.ig_internal_batch_size}, max_batches={self.ig_max_batches}"
        )
        attributions = model.feature_attribution(
            test_dataloader,
            self.device,
            attack=attack,
            loss_fn=loss_function,
            n_steps=self.ig_n_steps,
            method=self.ig_method,
            internal_batch_size=(
                None if self.ig_internal_batch_size <= 0 else self.ig_internal_batch_size
            ),
            max_batches=(None if self.ig_max_batches < 0 else self.ig_max_batches),
        )

        integer_names = [name for names in model.integer_features.values() for name in names]

        attributions = plot_feature_attribution(
            attributions,
            model.input_feature_names(),
            integer_names,
            self.output()["feature_attributions_plot"].path,
        )

        np.save(self.output()["feature_attributions_array"].path, attributions)
