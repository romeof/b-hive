# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import luigi
import law
from rich.console import Console

from utils.config.config_loader import ConfigLoader

class DatasetDependency(object):
    dataset_version = luigi.Parameter(
        default="dataset_version_01",
        description="Version Tag for dataset to save file with",
    )
    filelist = luigi.Parameter(
        description="txt file with input root files",
        significant=False,
        default="",
    )
    training_precision = luigi.Parameter(
        default="float32",
        description="The precision of data for training. Default: float32",
    )

    def store_parts(self):
        parts = super().store_parts()
        # append dataset-version to path
        parts += (self.dataset_version,)
        return parts


class ValDatasetDependency(object):
    val_dataset_version = luigi.Parameter(
        default=None,
        description="A version of validation dataset (optional). As default part (train_val_split) of training dataset will be used.",
    )
    val_filelist = luigi.Parameter(
        description="txt file with input root files",
        significant=False,
        default="",
    )
    val_precision = luigi.Parameter(
        default="float32",
        description="The precision of data for validation. Default: float32",
    )
    

class TestDatasetDependency(object):
    test_dataset_version = luigi.Parameter(
        default="dataset_version_01",
        description="Version Tag for dataset to save file with",
    )
    test_filelist = luigi.Parameter(
        description="txt file with input root files",
        significant=False,
        default="",
    )
    testing_precision = luigi.Parameter(
        default="float32",
        description="The precision of data for testing. Default: float32",
    )

    def store_parts(self):
        parts = super().store_parts()
        # append dataset-version to path
        parts += (self.test_dataset_version,)
        return parts


class TrainingDependency(object):
    training_version = luigi.Parameter(
        default="training_version_01",
        description="Version Tag for training to save file with",
    )
    epochs = luigi.IntParameter(default=1)
    model_name = luigi.Parameter()
    n_threads = luigi.IntParameter(
        default=4, description="Number of threads to use for dataloader. Default: 4"
    )
    batch_size = luigi.IntParameter(default=1024)
    learning_rate = luigi.FloatParameter(default=1e-3)
    optimizer = luigi.Parameter(
        default="AdamW",
        description=(
            "The optimizer to minimize loss. Default: AdamW. "
            "Use Ranger for paper ParT (Lookahead+RAdam)."
        ),
    )
    loss_function = luigi.Parameter(
        default="CrossEntropyLoss",
        description="The loss function to be used in training NN. Default: CrossEntropyLogCosh",
    )
    betas = law.CSVParameter(
        cls=luigi.FloatParameter,
        default=(0.95, 0.999),
        description="The comma-separated list of coefficients betas for optimizer (if applicable). Default: (0.95, 0.999)",
    )
    eps = luigi.FloatParameter(
        default=1e-6,
        description="The epsilon to use in optimizer. Default: 1e-6"
    )
    # Paper ParT (arXiv:2202.03772): --optimizer Ranger --weight-decay 0 --eps 1e-5
    weight_decay = luigi.FloatParameter(
        default=0.01,
        description=(
            "Weight decay for the optimizer. Default: 0.01 "
            "(matches prior implicit torch.optim.AdamW default). "
            "Use 0 for paper ParT / Ranger."
        ),
    )
    lr_scheduler = luigi.Parameter(
        default="epoch_lin_decay",
        description="The learning rate scheduler. Default: epoch_lin_decay",
    )
    lr_decay_factor = luigi.FloatParameter(
        default=1e-2,
        description="The factor to decrease the learning rate using scheduler. Default: 1e-2"
    )
    mixed_precision = luigi.BoolParameter(
        default=False,
        description="Decides whether to use Automatic Mixed Precision for training PyTorch models. Default: False",
    )
    use_torch_compile = luigi.BoolParameter(
        default=False,
        description="Decides whether to use torch.compile for acceleration of PyTorch training. Default: False",
    )
    torch_compile_mode = luigi.Parameter(
        default="default",
        description="The mode for torch.compile if used. Default: default",
    )
    track_mlflow = luigi.BoolParameter(
        default=False,
        description="Track system metrics, training parameters, and model metrics with MLFlow. Default: False",
    )
    gradient_accumulation_steps = luigi.IntParameter(
        default=1,
        description="The number of steps to accumulate gradients before updating the model. Default: 1",
    )

    def store_parts(self):
        parts = super().store_parts()

        parts += (self.training_version,)
        parts += (self.model_name,)
        parts += ("epochs_{0:d}".format(self.epochs),)

        return parts

    def set_device(self):
        c = Console()
        from utils.models.models import BTaggingModels
        from torch.nn import Module
        if issubclass(type(BTaggingModels(self.model_name, ConfigLoader.load_config(self.config))), Module):
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
                c.print(
                    "[black on yellow]Warning:", "CUDA device available. Running on cuda!"
                )
            else:
                self.device = "cpu"
        else:
            self.device = "cpu"
            c.print(
                "[black on yellow]Warning:", "No CUDA device available. Running on cpu..."
            )


class AttackDependency(object):

    attack = luigi.Parameter(
        default="nominal", description="Specify adversarial attack to use."
    )
    attack_magnitude = luigi.FloatParameter(
        default=0.0,
        description="Only use in combination with attack!=nominal. Set the magnitude for choosen attack.",
    )
    attack_iterations = luigi.IntParameter(
        default=1,
        description="Only use in combination with attack!=None and attack_magnitude!=0. Set the number of interations for choosen attack, if applicable.",
    )
    attack_individual_factors = luigi.BoolParameter(
        default=False,
        description="Decides whether individual attack magnitudes should be used per feature or not.",
    )
    attack_reduce = luigi.BoolParameter(
        default=True,
        description="Decides whether default values and integer values should be changed or not.",
    )
    attack_restrict_impact = luigi.FloatParameter(
        default=-1.0,
        description="Sets a maximal l-inf distance that each feature can be changed as a fraction of the nominal one. -1.0 means no restriction.",
    )
    attack_overshoot = luigi.FloatParameter(
        default=0.02,
        description="Only use in combination with attack==jetfool. Used to prevent vanishing updates.",
    )
    attack_uncertainty = luigi.FloatParameter(
        default=1.0,
        description="Only use in combination with attack==optimizer. Sets the allowed and scaled global uncertainty for input features.",
    )

    def store_parts(self):
        parts = super().store_parts()

        parts += (self.attack,)
        if self.attack_magnitude > 0.0:
            parts += ("epsilon_{}".format(self.attack_magnitude),)
            parts += ("iterations_{}".format(self.attack_iterations),)
        if self.attack == "jetfool":
            parts += ("overshoot_{}".format(self.attack_overshoot),)
        if self.attack == "optimizer":
            parts += ("uncertainty_{}".format(self.attack_uncertainty),)

        return parts


class TestAttackDependency(object):

    test_attack = luigi.Parameter(
        default="nominal", description="Specify adversarial attack to use for testing."
    )
    test_attack_magnitude = luigi.FloatParameter(
        default=0.0,
        description="Only use in combination with attack!=nominal. Set the magnitude for choosen attack for testing.",
    )
    test_attack_iterations = luigi.IntParameter(
        default=1,
        description="Only use in combination with attack!=None and attack_magnitude!=0. Set the number of interations for choosen attack, if applicable, for testing.",
    )
    test_attack_individual_factors = luigi.BoolParameter(
        default=False,
        description="Decides whether individual attack magnitudes should be used per feature or not, for testing.",
    )
    test_attack_reduce = luigi.BoolParameter(
        default=True,
        description="Decides whether default values and integer values should be changed or not, for testing.",
    )
    test_attack_restrict_impact = luigi.FloatParameter(
        default=-1.0,
        description="Sets a maximal l-inf distance that each feature can be changed as a fraction of the nominal one. -1.0 means no restriction, for testing.",
    )
    test_attack_overshoot = luigi.FloatParameter(
        default=0.02,
        description="Only use in combination with attack==jetfool. Used to prevent vanishing updates.",
    )
    test_attack_uncertainty = luigi.FloatParameter(
        default=1.0,
        description="Only use in combination with attack==optimizer. Sets the allowed and scaled global uncertainty for input features.",
    )

    def store_parts(self):
        parts = super().store_parts()

        parts += (f"test_attack_{self.test_attack}",)
        if self.test_attack_magnitude > 0.0:
            parts += ("test_epsilon_{}".format(self.test_attack_magnitude),)
            parts += ("test_iterations_{}".format(self.test_attack_iterations),)
        if self.test_attack == "jetfool":
            parts += ("test_overshoot_{}".format(self.test_attack_overshoot),)
        if self.test_attack == "optimizer":
            parts += ("uncertainty_{}".format(self.test_attack_uncertainty),)

        return parts


class TrainingBDTDependency(object):

    model_type = luigi.ChoiceParameter(
        choices=["DNN", "BDT"],
        default="DNN",
        description=(
            "Type of model to train: DNN (default) or BDT. With BDT, only the [BDT] parameters and the "
            "shared ones (model_name, training_version, batch_size, n_threads, loss_weighting, "
            "train_val_split, n_train_files, dataset parameters, config, debug, verbose, seed) may be "
            "set; any other parameter stops the run."
        ),
    )
    bdt_num_iterations = luigi.IntParameter(
        default=100,
        description="[BDT] Number of boosting rounds. With --optuna-metric: the maximum per trial (early stopping); the final model uses the best trial's number of rounds. Default: 100",
    )
    bdt_learning_rate = luigi.FloatParameter(
        default=0.1,
        description="[BDT] Learning rate shrinks the contribution of each tree by learning_rate. Not allowed with --optuna-metric (tuned there). Default: 0.1",
    )
    max_depth = luigi.IntParameter(
        default=-1,
        description="[BDT] Maximum depth of each tree, -1 = no limit. Not allowed with --optuna-metric (tuned there). Default: -1",
    )
    min_data_in_leaf = luigi.IntParameter(
        default=20,
        description="[BDT] Minimum number of data needed in a child (leaf). Not allowed with --optuna-metric (tuned there). Default: 20",
    )
    num_leaves = luigi.IntParameter(
        default=31,
        description="[BDT] Maximum number of leaves in one tree. Not allowed with --optuna-metric (tuned there). Default: 31",
    )
    max_bin = luigi.IntParameter(
        default=255,
        description="[BDT] Number of bins to use for histogram-based optimization. Default: 255",
    )
    bdt_early_stopping = luigi.BoolParameter(
        default=False,
        description="[BDT] Enable LightGBM early stopping on validation metrics. Default: False",
    )
    optuna_metric = luigi.ChoiceParameter(
        default="None",
        choices=["None", "macro", "weighted", "per_class_min"],
        description="[BDT] Metric to optimize during Optuna hyperparameter tuning of bdt_learning_rate, max_depth, num_leaves and min_data_in_leaf (the tuned values are in best_optuna_params.json). Options: 'None' (no tuning), 'macro' (equal weight per class, recommended for imbalanced), 'weighted' (weight by class frequency, default LightGBM), 'per_class_min' (optimize worst-case per-class performance). Default: 'None'",
    )
    optuna_n_trials = luigi.IntParameter(
        default=50,
        description="[BDT] Number of Optuna trials for hyperparameter tuning. Default: 50, Only if optuna_metric is not 'None'",
    )
    bdt_train_parity = luigi.ChoiceParameter(
        default="none",
        choices=["none", "even", "odd"],
        description="[BDT] Train and validate on the events with this event parity, run inference on the other ones. Needs the global custom feature 'event_parity' (0: even, 1: odd) in the config. Default: 'none' (all events)",
    )

    # Parameters outside this mixin that a BDT run may set
    bdt_allowed_params = (
        "model_name", "training_version", "batch_size", "n_threads",
        "loss_weighting", "train_val_split", "n_train_files",
        "dataset_version", "filelist", "training_precision",
        "val_dataset_version", "val_filelist", "val_precision",
        "test_dataset_version", "test_filelist", "testing_precision",
        "config", "debug", "verbose", "seed", "log_file",
    )
    optuna_tuned_params = ("bdt_learning_rate", "max_depth", "num_leaves", "min_data_in_leaf")

    @classmethod
    def modify_param_values(cls, params):
        # law hook, called before the task is created
        params = super().modify_param_values(params)
        bdt_params = [
            name for name, param in vars(TrainingBDTDependency).items()
            if isinstance(param, luigi.Parameter) and name != "model_type"
        ]
        if params["model_type"] == "BDT":
            allowed = {"model_type", *bdt_params, *cls.bdt_allowed_params, *cls.interactive_params}
            candidates = [name for name in params if name not in allowed]
        else:
            candidates = bdt_params
        # a value equal to the default cannot be told apart from "not given", and changes nothing
        unused = [name for name in candidates if params[name] != getattr(cls, name)._default]
        if unused:
            raise ValueError(f"Model type {params['model_type']} does not use: {', '.join(unused)}")
        if params["model_type"] == "BDT" and params["optuna_metric"] != "None":
            tuned = [name for name in cls.optuna_tuned_params if params[name] != getattr(cls, name)._default]
            if tuned:
                raise ValueError(f"--optuna-metric {params['optuna_metric']} tunes these, do not set: {', '.join(tuned)}")
        if params["model_type"] == "BDT" and params["bdt_train_parity"] != "none":
            custom = [list(d)[0] for d in ConfigLoader.load_config(params["config"]).get("global_custom_features", [])]
            if "event_parity" not in custom:
                raise ValueError(f"--bdt-train-parity needs the global custom feature 'event_parity' in config {params['config']}, "
                                 "e.g. 'global_custom_features: [event_parity: \"EventNr % 2\"]'")
        return params

    def bdt_store_parts(self):
        parts = super(TrainingDependency, self).store_parts()
        
        parts += (
            self.model_type,
            self.training_version,
            self.model_name,
            f"bdt_train_parity_{self.bdt_train_parity}",
            f"bdt_num_iterations_{self.bdt_num_iterations}",
        )
        if self.optuna_metric == "None":
            parts += (
                f"max_depth_{self.max_depth}",
                f"num_leaves_{self.num_leaves}",
                f"min_data_in_leaf_{self.min_data_in_leaf}",
                f"optuna_{self.optuna_metric}",
            )
        else:
            parts += (f"optuna_{self.optuna_metric}", f"optuna_ntrials_{self.optuna_n_trials}")
        return parts
