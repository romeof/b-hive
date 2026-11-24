# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import time
import numpy as np
import lightgbm as lgb
from typing import Tuple
import os

class BaseLightBDTClassifier:
    """
    Base class of every multiclass LightGBM BDT in b-hive: training (incl. Optuna), prediction, save/load and
    the ROC curve inputs (the other plots are in utils/plotting/bdt_plotting.py). A subclass only defines, like the DNN models,
      classes:  dict, output class -> list of config truths (dict order = output index)
      features: list of input features (names from config global_features)
    and may override the class attributes below.
    """

    boosting_type = "gbdt"
    # class name -> plot color; classes not listed get tab10 colors
    class_colors = {}
    early_stopping_rounds = 10
    # (low, high) of the parameters tuned by Optuna
    optuna_ranges = {
        "learning_rate": (0.05, 0.15),
        "num_leaves": (20, 100),
        "max_depth": (3, 10),
        "min_data_in_leaf": (10, 100),
    }

    def __init__(self, config: dict, num_iterations=100, bdt_learning_rate=0.1, max_depth=-1,
             random_state=0, bdt_early_stopping=False, num_leaves=31, min_data_in_leaf=20, max_bin=255,
             optuna_metric="None", optuna_n_trials=50, n_threads=4, train_parity="none", **kwargs):
        self.config = config
        self.random_state = random_state
        self.num_iterations = num_iterations
        self.bdt_learning_rate = bdt_learning_rate
        self.bdt_early_stopping = bdt_early_stopping
        self.max_bin = max_bin
        self.optuna_metric = optuna_metric  # "macro", "weighted", or "per_class_min"
        self.optuna_n_trials = optuna_n_trials
        self.train_parity = train_parity
        self.model = None

        model_features = getattr(self, "features", {}) or {}
        self.global_features = list(model_features)

        dataset_features = config["global_features"] + [list(d)[0] for d in config.get("global_custom_features", [])]
        if train_parity != "none":
            self.event_parity_index = dataset_features.index("event_parity")
        self.feature_indices = [dataset_features.index(f) for f in self.global_features]

        self.params = {
                'objective': 'multiclass',
                'num_class': len(self.classes),
                "num_iterations": num_iterations,
                'metric': 'multi_logloss',
                'learning_rate': bdt_learning_rate,
                'num_leaves': num_leaves,
                'max_depth': max_depth,
                'min_data_in_leaf': min_data_in_leaf,
                "boosting_type": self.boosting_type,
                'random_state': random_state,
                'num_threads': n_threads,
                "max_bin": max_bin,
                'verbose': -1,
        }

        print(f"Initialized LightGBM BDT with parameters: {self.params}")

    def save(self, path: str, num_iteration: int = -1) -> None:
        if self.model is None:
            raise ValueError("Cannot save model: self.model is None")

        out_dir = os.path.dirname(path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # LightGBM native text format; num_iteration -1: all iterations
        self.model.save_model(path, num_iteration=num_iteration)

    def _batches(self, dataset, parity: str):
        """
        Batches of a dataset as (x of the model features, class index), only events of `parity` unless "none".
        Reduced per batch, so only the model features of the selected events are kept in memory.
        """
        for x, y, _, _ in dataset:
            if parity != "none":
                keep = x[:, self.event_parity_index] == {"even": 0, "odd": 1}[parity]
                x, y = x[keep], y[keep]
            if len(y):
                yield x[:, self.feature_indices], y

    def _concatenate(self, x, y, parity: str, name: str, require_all_classes: bool) -> Tuple[np.ndarray, np.ndarray]:
        """
        Joins the per-batch x (features or predictions) and class indices.
        Raises if no event is left, and if a model class has no events (only a warning if not `require_all_classes`).
        """
        events = "all" if parity == "none" else parity
        if not x:
            raise ValueError(f"The {name} dataset has no {events} events of the model classes {list(self.classes)}. Check "
                             "that its files contain these truths (in debug mode only the first chunk_size entries are read).")
        x, y = np.concatenate(x), np.concatenate(y).astype(np.int64)
        print(f"Using {events} events of the {name} dataset: {len(y)}")

        counts = np.bincount(y, minlength=len(self.classes))
        missing = [c for c, n in zip(self.classes, counts) if n == 0]
        if missing:
            message = (f"The {name} dataset ({events} events) has no events of the model classes {missing}; "
                       f"events per class: {dict(zip(self.classes, counts.tolist()))}")
            if require_all_classes:
                raise ValueError(message)
            print(f"Warning: {message}")
        return x, y

    def _read(self, dataset, parity: str, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """All events of a dataset in memory (LightGBM trains on all of them at once), see `_batches`."""
        x, y = [], []
        for x_batch, y_batch in self._batches(dataset, parity):
            x.append(x_batch)
            y.append(y_batch)
        return self._concatenate(x, y, parity, name, require_all_classes=True)

    def _read_split(self, dataset, parity: str, train_val_split: float):
        """
        Training and validation events from one dataset, like `_read`: each event goes to training with
        probability `train_val_split`, else to validation (seeded; the files and their events are read in a
        seeded order, so the split is reproducible).
        """
        rng = np.random.default_rng(self.random_state)
        x_train, y_train, x_val, y_val = [], [], [], []
        for x, y in self._batches(dataset, parity):
            is_train = rng.random(len(y)) < train_val_split
            x_train.append(x[is_train])
            y_train.append(y[is_train])
            x_val.append(x[~is_train])
            y_val.append(y[~is_train])
        return (self._concatenate(x_train, y_train, parity, "training", require_all_classes=True),
                self._concatenate(x_val, y_val, parity, "validation", require_all_classes=True))
    # ======================================================================================================================

    def load(self, path: str) -> None:
        """Load the trained LightGBM booster (native .txt format) into this model."""
        self.model = lgb.Booster(model_file=path)
        # LightGBM only checks the number of features, not their names
        if self.global_features != self.model.feature_name():
            raise ValueError(f"{path} was trained with features {self.model.feature_name()}, "
                             f"but {type(self).__name__} defines {self.global_features}")

    @staticmethod
    def _per_class_auc_ovr(y_true, preds, n_classes, average="macro"):
        """One-vs-rest AUC per class; raises if a class is missing from y_true (AUC undefined)."""
        from sklearn.metrics import roc_auc_score

        aucs = []
        supports = []
        for c in range(n_classes):
            y_true_c = (y_true == c).astype(int)
            aucs.append(roc_auc_score(y_true_c, preds[:, c]))
            supports.append(y_true_c.sum())

        if average is None:
            return np.asarray(aucs)
        if average == "weighted":
            return float(np.average(aucs, weights=supports))
        return float(np.mean(aucs))  # "macro"

    @staticmethod
    def _class_sample_weight(y, class_weights):
        """Per-event weight = loss weight of the event's class; None (unweighted) without loss weighting."""
        if class_weights is None:
            return None
        return np.asarray(class_weights, dtype=np.float64)[y]

    def objective(self, trial, x_train_np, y_train_np, x_val_np, y_val_np, class_weights):
        print(f"[Optuna] Using metric: {self.optuna_metric}")
        param_grid = dict(
            self.params,
            learning_rate=trial.suggest_float('learning_rate', *self.optuna_ranges["learning_rate"]),
            num_leaves=trial.suggest_int('num_leaves', *self.optuna_ranges["num_leaves"]),
            max_depth=trial.suggest_int('max_depth', *self.optuna_ranges["max_depth"]),
            min_data_in_leaf=trial.suggest_int('min_data_in_leaf', *self.optuna_ranges["min_data_in_leaf"]),
        )

        # Create LightGBM datasets
        train_data = lgb.Dataset(x_train_np, label=y_train_np, weight=self._class_sample_weight(y_train_np, class_weights),
                                 feature_name=self.global_features,)
        valid_data = lgb.Dataset(x_val_np, label=y_val_np, weight=self._class_sample_weight(y_val_np, class_weights),
                                 reference=train_data, feature_name=self.global_features)

        bst = lgb.train(param_grid, train_data, num_boost_round=self.num_iterations,
                    valid_sets=[valid_data],
                        callbacks=[lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, first_metric_only=True)])
        trial.set_user_attr("best_iteration", bst.best_iteration)
        preds = bst.predict(x_val_np)

        n_classes = len(self.classes)
        if self.optuna_metric == "per_class_min":
            # worst-case per-class performance
            return float(np.min(self._per_class_auc_ovr(y_val_np, preds, n_classes, average=None)))
        # "macro": equal weight to each class, "weighted": weighted by the number of events per class
        return self._per_class_auc_ovr(y_val_np, preds, n_classes, average=self.optuna_metric)

    def _accuracy_feval(self, preds, dataset):
        """Custom LightGBM eval function computing classification accuracy per iteration."""
        y_true = dataset.get_label().astype(np.int64)
        accuracy = float(np.mean(np.argmax(preds, axis=1) == y_true))
        return "accuracy", accuracy, True

    def run_optuna(self, x_train_np, y_train_np, x_val_np, y_val_np, class_weights):
        print("Starting hyperparameter optimization with Optuna...")
        import optuna
        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=self.random_state))
        study.optimize(lambda trial: self.objective(trial, x_train_np, y_train_np, x_val_np, y_val_np, class_weights),
                       n_trials=self.optuna_n_trials)
        best_iteration = study.best_trial.user_attrs["best_iteration"]
        print(f"Best trial: {study.best_trial.value}, params: {study.best_trial.params}, best_iteration: {best_iteration}")
        return study.best_trial.params, best_iteration

    def train_model(self, training_data, validation_data, class_weights, train_val_split: float,
                    **kwargs) -> Tuple[dict, dict, dict]:
        """validation_data None: training and validation events are split from training_data (`_read_split`)."""
        print(f"[train_model] optuna_metric: {self.optuna_metric}")
        if validation_data is None:
            (x_train_np, y_train_np), (x_val_np, y_val_np) = self._read_split(
                training_data, self.train_parity, train_val_split)
        else:
            x_train_np, y_train_np = self._read(training_data, self.train_parity, "training")
            x_val_np, y_val_np = self._read(validation_data, self.train_parity, "validation")

        if self.optuna_metric != "None":
            best_params, best_iteration = self.run_optuna(x_train_np, y_train_np, x_val_np, y_val_np, class_weights)
            self.params.update(best_params)
            self.params["num_iterations"] = best_iteration
            self.num_iterations = best_iteration
            print(f"Updated model params with optimized values: {self.params}")

        # Create LightGBM datasets
        train_data = lgb.Dataset(x_train_np, label=y_train_np, weight=self._class_sample_weight(y_train_np, class_weights),
                                 feature_name=self.global_features,)
        valid_data = lgb.Dataset(x_val_np, label=y_val_np, weight=self._class_sample_weight(y_val_np, class_weights),
                                 reference=train_data, feature_name=self.global_features)

        # Setup callbacks and store per-iteration eval history
        callbacks = []
        evals_result = {}
        callbacks.append(lgb.record_evaluation(evals_result))
        if self.bdt_early_stopping:
            callbacks.append(lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, first_metric_only=True))

        t0 = time.time()
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=self.num_iterations,
            valid_sets=[train_data, valid_data],
            valid_names=["train", "valid"],
            feval=self._accuracy_feval,
            callbacks=callbacks,
        )
        train_time = time.time() - t0

        self.evals_result = evals_result

        train_hist = evals_result.get("train", {})
        valid_hist = evals_result.get("valid", {})

        train_logloss_curve = train_hist.get("multi_logloss", [])
        valid_logloss_curve = valid_hist.get("multi_logloss", [])

        train_accuracy_curve = train_hist.get("accuracy", [])
        valid_accuracy_curve = valid_hist.get("accuracy", [])

        # argmin would silently pick a NaN iteration as the best model; the DNN raises on NaN loss as well
        if np.isnan(valid_logloss_curve).any():
            raise ValueError("Validation loss contains NaN values.")
        self.best_iteration = int(np.argmin(valid_logloss_curve)) + 1

        train_metrics = {
            "accuracy": float(train_accuracy_curve[self.best_iteration - 1]),
            "time": float(train_time),
            "logloss_curve": list(train_logloss_curve),
            "accuracy_curve": list(train_accuracy_curve),
            "n_iterations_recorded": len(train_logloss_curve),
            "best_iteration": self.best_iteration,
        }

        validation_metrics = {
            "accuracy": float(valid_accuracy_curve[self.best_iteration - 1]),
            "logloss_curve": list(valid_logloss_curve),
            "accuracy_curve": list(valid_accuracy_curve),
            "n_iterations_recorded": len(valid_logloss_curve),
            "best_iteration": self.best_iteration,
        }

        # the LightGBM parameters of the final model (incl. the Optuna-tuned ones), with and without Optuna
        final_params = dict(self.params, best_iteration=self.best_iteration)
        return train_metrics, validation_metrics, final_params

    def predict_model(self, dataloader) -> Tuple[np.ndarray, np.ndarray]:
        test_parity = {"none": "none", "even": "odd", "odd": "even"}[self.train_parity]
        # batch by batch, so the test dataset is never fully in memory; only the class probabilities are kept
        probs, truth = [], []
        for x_batch, y_batch in self._batches(dataloader, test_parity):
            probs.append(self.model.predict(x_batch, num_threads=self.params["num_threads"]))
            truth.append(y_batch)
        return self._concatenate(probs, truth, test_parity, "test", require_all_classes=False)

    def calculate_roc_list(self, predictions, truth):
        """ROC inputs of each class vs all others; the discriminant is the class probability."""
        discs, truths, vetos, labels, xlabels, ylabels = [], [], [], [], [], []
        for i, class_name in enumerate(self.classes):
            discs.append(predictions[:, i])
            truths.append(truth == i)
            vetos.append(np.ones(truth.shape, dtype=bool))
            labels.append(f"{class_name.lower()}_vs_all")
            xlabels.append(f"{class_name} id.")
            ylabels.append("background mis-id.")
        return discs, truths, vetos, labels, xlabels, ylabels
