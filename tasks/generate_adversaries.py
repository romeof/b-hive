# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import json
import os
import warnings

import law
import luigi
import yaml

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


class AdversaryGenerationTask(
    TestAttackDependency,
    AttackDependency,
    TrainingDependency,
    TestDatasetDependency,
    DatasetDependency,
    ValDatasetDependency,
    BaseTask,
):
    # not called chunk_size: law's .req would pass it on to the required DatasetConstructorTask
    adversarial_chunk_size = luigi.IntParameter(
        default=100000,
        description="Number of jets per adversarial output file. Default: 100000 (as DatasetConstructorTask)",
    )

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
            "file_list": self.local_target("processed_files.txt"),
            "histogram": self.local_target("histogram.npy"),
            "weights": self.local_target("weights.json"),
            "adversarial_config": self.local_target("config_adversarial.yml"),
        }

    def run(self):
        DataLoader, np, torch = import_libraries()
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.set_device()
        self.output()["histogram"].parent.touch()
        config = ConfigLoader.load_config(self.config)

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
            raise NotImplementedError("Adversary generation task currently supports only PyTorch models.")

        print("Loading dataset")
        files = self.input()["test_dataset"]["file_list"].load().split("\n")
        if files and (not os.path.exists(files[-1])):
            files = files[:-1]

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

        datasetClass = DatasetLoader(config["dataset"])
        weights_file = self.input()["test_dataset"]["weights"].path
        with open(weights_file, "r") as f:
            metadata = json.load(f)

        # one class per config truth: the dataset then yields the config-truth index, so the written
        # one-hot keeps the original sub-category (e.g. isGBB, not just "bb")
        truth_classes = {truth: [truth] for truth in config["truths"]}

        chunk_sizes = sum_over_classes(metadata["chunk_size_per_truth"], truth_classes, list(config["truths"]))

        expected_test_number_of_batches, _ = expected_batches(
            chunk_sizes,
            self.batch_size,
            self.n_threads,
            mode="test",
        )

        test_data = datasetClass(
            files=files,
            model_classes=truth_classes,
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

        print("Start adversary generation on", self.device)
        n_saved_files = model.generate_adversaries(
            test_dataloader,
            self.device,
            attack=attack,
            loss_fn=loss_function,
            chunk_size=self.adversarial_chunk_size,
            writeout_path=self.output()["histogram"].parent.path,
            verbose=self.verbose,
        )

        print(
            "Saved",
            n_saved_files,
            "files in",
            self.output()["histogram"].parent.path,
        )

        # config matching the model-view files: feature lists = model inputs, custom features are now stored fields.
        # Copy it to $B_HIVE_DIR/config/ to train on the files.
        adv_config = dict(config)
        for key, names in zip(
            ["global_features", "cpf_candidates", "npf_candidates", "vtx_features", "lt_candidates"],
            model.input_feature_names(),
        ):
            if key in config:  # keep absent groups absent: NumpyDataset treats a missing key as an empty group
                adv_config[key] = names
        for key in ["global_custom_features", "cpf_custom_features", "npf_custom_features", "vtx_custom_features", "lt_custom_features"]:
            adv_config.pop(key, None)
        for key in ["n_cpf_candidates", "n_npf_candidates", "n_vtx_candidates", "n_lt_candidates"]:
            # get_inpt slices [:, :n_model] on a tensor with n_config slots
            adv_config[key] = min(getattr(model, key), config[key])
        adv_config["dataset"] = "NumpyDataset"
        # not a valid data_format, only for adversarial samples:
        # DatasetConstructorTask fails instead of rebuilding a clean dataset
        adv_config["data_format"] = f"{self.test_attack}_{self.test_dataset_version}"
        # provenance only; not read by any task yet
        adv_config["adversarial"] = {
            "output": self.output()["histogram"].parent.path,
            **self.to_str_params(only_significant=True),
        }
        # sort_keys=False: a dict-style truths must keep its order (= one-hot column / class order)
        with open(self.output()["adversarial_config"].path, "w") as f:
            yaml.safe_dump(adv_config, f, sort_keys=False)
