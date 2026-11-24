# Changelog

All notable changes to the b-hive machine learning framework will be documented in this file.

## [1.1.7] - BDT training - 2026-11

#### Added
- **BDT training with LightGBM**: `--model-type BDT` (default `DNN`) runs `TrainingTask`, `InferenceTask` and `ROCCurveTask` with a LightGBM BDT instead of a PyTorch model.
  - [baseBDT_LightGBM.py](utils/models/baseBDT_LightGBM.py): `BaseLightBDTClassifier`, the base of every multiclass BDT (training incl. Optuna, prediction, save/load, ROC curve inputs). A BDT model class only defines `classes` (output class → config truths, as for the DNN models) and `features` (names from `global_features` or `global_custom_features` of the config). It may override `boosting_type`, `early_stopping_rounds`, `optuna_ranges` and `class_colors` (plot colors per class name; others get tab10 colors).
  - [LightGBM_BDT_vhcc.py](utils/models/LightGBM_BDT_vhcc.py): BDTs of the VH(cc) 2-lepton analysis. Registered: `VHccBDT_multiclass_test` (used by `test_bdt.sh`), `VHccBDT_3C_2L_incl` and `VHccBDT_6C_2L_flav`.
  - Parameters (tagged `[BDT]` in `--help`): `--bdt-num-iterations`, `--bdt-learning-rate`, `--max-depth` (default -1 = no limit), `--num-leaves`, `--min-data-in-leaf`, `--max-bin`, `--bdt-early-stopping`, `--optuna-metric`, `--optuna-n-trials`, `--bdt-train-parity`. `--n-threads` sets LightGBM's threads, `--seed` makes a BDT training reproducible.
  - Output path: `.../<dataset_version>/BDT/<training_version>/<model_name>/bdt_train_parity_<p>/bdt_num_iterations_<N>/max_depth_<D>/num_leaves_<L>/min_data_in_leaf_<M>/optuna_None`, with Optuna `.../bdt_num_iterations_<N>/optuna_<metric>/optuna_ntrials_<T>`. `--bdt-learning-rate`, `--max-bin` and `--bdt-early-stopping` are not part of the path.
  - Outputs: `model.txt` (all iterations) and `best_model.txt` (iteration with the lowest validation loss, as `best_model.pt` for the DNN), `training_metrics.npz`, `validation_metrics.npz`, `best_optuna_params.json` (all LightGBM parameters of the final model and `best_iteration`, with and without Optuna); `prediction.npy` holds class probabilities.
  - Optuna (`--optuna-metric macro|weighted|per_class_min`) tunes learning rate, `num_leaves`, `max_depth` and `min_data_in_leaf`; setting these flags in an Optuna run stops it with an error. The tuned values are in `best_optuna_params.json`, not in the path. The final model is the best trial.
  - ROC plots ([bdt_plotting.py](utils/plotting/bdt_plotting.py)), all made by `ROCCurveTask` as png: ROC curve of each class vs all others (png and pdf, from the shared `plot_roc_list`), confusion matrices normalised by true class (efficiency) and by predicted class (purity), class probabilities, loss and accuracy curves, feature importances (gain, from the LightGBM booster) per class and global.
- **Training/validation split of a BDT**: without `--val-dataset-version`, the BDT reads all files of the dataset (or the first `--n-train-files`) and puts each event into training with probability `--train-val-split`, else into validation (seeded by `--seed`). Unlike the file split of the DNN, this does not depend on the chunk size: one large file or an unbalanced dataset still gives independent training and validation events of every class. With `--val-dataset-version` the training and validation files are used as given. Only training and validation are held in memory at once (LightGBM trains on all events together), reduced to the model features and parity per batch; inference predicts batch by batch.
- **Event parity**: with `--bdt-train-parity even|odd` a BDT trains and validates on the events of that parity and runs inference on the other ones, so one dataset gives independent training and test events. The flag needs the global custom feature `event_parity` (0: even, 1: odd) in the config, e.g. `event_parity: "EventNr % 2"` or a stored parity branch. Custom features are computed before the conversion to `data_precision`, so `EventNr % 2` is exact also for event numbers above 2^24.
- **Config** [BDT_ZLL.yml](config/BDT_ZLL.yml) and **test** [test_bdt.sh](tests/test_bdt.sh) (also in `run_all_tests.sh`).
- **Unused flags**: a run that sets a parameter its model type does not use (e.g. `--epochs` with `--model-type BDT`, or a BDT flag with a DNN) stops with an error.

#### Changed
- **Tasks**: `TrainingTask`, `InferenceTask` and `ROCCurveTask` get the mixin `TrainingBDTDependency` and one "if BDT" branch per method; the DNN code, paths and results are unchanged. The train/validation file split of `TrainingTask` moved unchanged into `_train_val_files()`, used by the DNN and by a BDT with `--val-dataset-version`.
- **Environment**: `lightgbm=4.6` and `optuna=4.5` in [env.yml](env.yml); both are only imported for BDTs.
- **Tests**: `test_MoD.sh` uses its own `test_version` (it was `test_offline`), `test_modjet.sh` copies its ntuple from the b-hive test-file area on EOS.

#### Notes for BDTs
- `--TrainingTask-loss-weighting True` gives class weights from the dataset histogram; without it the BDT is trained without weights. The pt/eta weighted sampling of the jet taggers is never used, because it would give every class the (`pt_key`, `eta_key`) shape of `reference_flavour`, and for an analysis BDT these are inputs.
- Events with a NaN/inf in any feature are dropped by the processor, so LightGBM never sees missing values.
- `--batch-size` changes which events a BDT sees: the dataset reads in batches and drops the last partial batch (up to `batch_size`-1 events) in training, validation and inference.
- `WorkingPointTask`, `FeatureAttributionTask` and `AdversaryGenerationTask` are DNN-only. BDT ROC curves use all test events (no per-process pt/eta cuts).

## [1.1.6] - Feature attribution and adversarial samples as tasks - 2026-10

#### Added
- **Feature attribution**: `FeatureAttributionTask` ([feature_attribution.py](tasks/feature_attribution.py)) computes Integrated Gradients (captum) of the trained `best_model.pt` on the test dataset and writes `feature_attributions.pdf` (one bar per model input, normalised to the largest) and `feature_attributions.npy` (the same values, one field per input name).
  - Per input feature: mean |attribution| over all jets; candidate features are summed over their slots, so padded slots (equal to the zero baseline) add exactly 0.
  - The names follow the model's own feature lists if the class defines them, otherwise the config features followed by the custom features (`Classifier_base.input_feature_names`).
  - Parameters: `--ig-n-steps` (default 50), `--ig-method` (default `gausslegendre`), `--ig-max-batches` (default -1 = all batches), `--ig-internal-batch-size` (default 0 = off; memory only, same result). `--ig-method` and `--ig-n-steps` are part of the output path; `--ig-max-batches` is not, so a different value needs a new `--training-version`.
- **Adversarial samples**: `AdversaryGenerationTask` ([generate_adversaries.py](tasks/generate_adversaries.py)) applies `--test-attack` (`pgd`, `jetfool`, `optimizer`, `nominal`) with the trained model to the test dataset and writes npz files that can be used as a dataset:
  - `file_<i>_adv.npz`: the attacked model inputs (fields = model input names, slots = the model's `n_*`), `truth` (one-hot over all config truths; the original sub-category such as `isGBB` is kept), `model_truth` (one-hot over the model classes, for analysis), `weight` and `process`. Jets whose truth is in no model class are dropped.
  - `processed_files.txt`, `histogram.npy` and `weights.json` in the same format as `DatasetConstructorTask`. The histogram is filled with the clean (pre-attack) `pt_key`/`eta_key`; the weights are those of the source dataset.
  - `config_adversarial.yml`: the config to read these files (feature lists = model inputs, no custom features, the model's `n_*`, `dataset: NumpyDataset`, `data_format: <test attack>_<test dataset version>`, e.g. `pgd_v1_test`) plus an `adversarial` block with the task parameters. This `data_format` is not a valid format, so `DatasetConstructorTask` fails if it is run with this config (e.g. links missing or under the wrong `debug/` path) instead of silently building a clean dataset from `--filelist`; an existing linked dataset is not affected.
  - `--adversarial-chunk-size`: jets per output file (default 100000, as `DatasetConstructorTask`).
  - Training on the files is manual for now: copy `config_adversarial.yml` to `config/<name>.yml` and link the three dataset files into `$DATA_PATH/DatasetConstructorTask/<name>/<dataset_version>/`. The files contain only the inputs of the model that generated them, so only that model (or one with the same inputs) can read them. The jets are those of `--test-dataset-version`: to train on adversarial files, generate them from a training sample, otherwise a later evaluation on that test dataset uses jets the model was trained on.
  - Two runs that differ only in the attack settings write the same jets in the same order (e.g. `--test-attack nominal` vs `pgd` for jet-by-jet comparisons), if `--seed`, `--n-threads`, `--batch-size` and `--adversarial-chunk-size` are the same.
  - Like the inference datasets, the files contain the duplicated leftover jets at source-file boundaries (up to `batch_size-1` per source file and DataLoader worker).
  - `LZ4PAIReDTagger` is not supported yet: its dataset yields no global features (so no `pt_key`/`eta_key` for the histogram), and its 4 input groups do not fit the npz layout.
- **Tests**: `test_modjet.sh` runs `FeatureAttributionTask` and `AdversaryGenerationTask` with MoDJet. `test_numpy.sh` runs `AdversaryGenerationTask` (nominal and pgd) and trains and evaluates `ParticleTransformer2` on the pgd files with [test_numpy_adv.yml](config/test_numpy_adv.yml).

#### Changed
- **Classifier_base** ([base_model.py](utils/models/base_model.py)): new methods `input_feature_names`, `feature_attribution`, `generate_adversaries` and `feature_writeout`. Training and inference are unchanged.
- **Tasks**: both new tasks are registered in [law.cfg](law.cfg) (run `law index`).
- **Environment**: `captum==0.8.0` in [env.yml](env.yml); it is only imported by `FeatureAttributionTask`. Removed a duplicate `yaml` entry and the commented-out torchaudio/torchvision lines.
- **InferenceTask and TrainingTask** ([inference.py](tasks/inference.py), [training.py](tasks/training.py)): pass the model's input names (`Classifier_base.input_feature_names`) as attack `input_keys`, so all tasks look up the per-feature epsilons of `--attack-individual-factors` / `--test-attack-individual-factors` by the names of the attacked columns.
  - Inference used the config lists: `--test-attack-individual-factors` now works for models with their own feature lists or custom features (before: crash), and `pgd` also attacks the lt group, as in training (changes attacked ROC curves of `ParticleTransformer2_LT`).
  - Training used the model's lists but the config lists without custom features as fallback: `--attack-individual-factors` now works for models without their own lists on configs with custom features (e.g. `DeepJet` on BTV NanoAOD; before: crash).
  - All other results are unchanged.
- **test_numpy.sh**: copies its ntuple to `$TESTDIRECTORY/data/numpy/` instead of `data/offline/`, where `test_offline.sh` and `test_iterations.sh` store a different ntuple under the same name.

---
## [1.1.5] - BTV NanoAOD input - 2026-10

#### Added
- **BTV NanoAOD processor**: `NanoPFCandidateAndVertexProcessor` ([nano_processor.py](utils/coffea_processors/nano_processor.py)) builds datasets from BTV NanoAOD, where each entry is an event with a list of jets. Select it with `processor: NanoPFCandidateAndVertexProcessor`. Output is npz, so pair it with `dataset: NumpyDataset`. The jet selection from `bins_pt`/`bins_eta` and the truth requirement are the same as in `PFCandidateAndVertexProcessing`.
- **LZ4 output for BTV NanoAOD**: `LZ4NanoPFCandidateAndVertexProcessor` reads like the Nano processor and writes LZ4 files like `LZ4Processing` (same row layout). Pair it with `dataset: LZ4Dataset`; see [deepjet_btvnano_lz4.yml](config/deepjet_btvnano_lz4.yml).
- **Candidate slots**: candidate features (cpf, npf, vtx, lt) are read from the per-slot branches `<feature>_0 … <feature>_{n-1}`. Slots that the file does not store are filled with 0 (the padding marker). `n_*_candidates: 1` is not supported (same as in the parent processor).
- **Truths**: `truths` can be given as
  - a list: names in the `Jet_FlavSplit` table (`isB`, `isBB`, `isGBB`, `isLeptonicB`, `isLeptonicB_C`, `isC`, `isCC`, `isGCC`, `isUD`, `isS`, `isG`, `isTAU`, `isPU`, `isUndefined`) use their FlavSplit code; any other name (e.g. `Jet_isU`) is read as a branch and is true where it is non-zero;
  - a dict of branch conditions, as in `hlt_run3_pnet.yml`. Conditions can use per-jet branches and event-level branches (e.g. `PV_npvs: [{">": 40}]`). An event-level condition applies to every jet of the event, including pileup jets that pass the pt/eta cut.
- **Custom features**: `*_custom_features` work as in the other processors and are appended after the base features. Formulas see per-jet branches, event-level branches (broadcast to the jets) and the stacked candidate slots `<feature>` with shape (jets, n). Custom values in empty candidate slots (all base features of the group are 0) are set to 0, so e.g. `np.log` or a ratio does not produce `-inf`/NaN for padding.
- **Config and test**: [deepjet_btvnano.yml](config/deepjet_btvnano.yml) (DeepJet inputs from BTV Nano, `Jet_logpt` as an example custom feature), its LZ4 copy [deepjet_btvnano_lz4.yml](config/deepjet_btvnano_lz4.yml), and [test_nano.sh](tests/test_nano.sh) (one test per config), also run by `tests/run_all_tests.sh`.

#### Changed
- **Structured array helpers**: [structured_arrays.py](utils/dataset/structured_arrays.py) gains event-structured readers for features, custom features and dict truths. Existing helpers and other processors are unchanged.

---
## [1.1.4] - Truth defaulting fix - 2026-10

#### Added
- **Per-truth metadata**: `weights.json` now also stores `chunk_size_per_truth` and `sum_weight_per_truth` (per file, in config `truths` order), written by [merging.py](utils/dataset/merging.py).

#### Changed
- **Unmatched truths are dropped**: `LZ4Dataset`, `NumpyDataset` and `LZ4PAIReDDataset` no longer assign jets whose config truth is not part of any model class to a default class (class 0 or 1 before). These jets are now removed in training, validation and inference.
- **Expected number of batches**: `TrainingTask` and `InferenceTask` count only the jets of truths used by the model classes (`sum_over_classes` in [batches.py](utils/weighting/batches.py)). This keeps the batch-wise LR schedulers (`batch_lin_decay`, `batch_exp_decay`, `batch_cosine_warmup`) and `--use-iterations` consistent with the dropped jets.
- **Rebuild required**: datasets built before this version have no per-truth metadata, so training/inference on them fails with a `KeyError`. Rebuild them with a new `--dataset-version`.

---
## [1.1.3] - Parquet data format support - 2026-04

#### Added
- **Parquet dataset input**: `DatasetConstructorTask` can now load parquet files via the `data_format` setting in the dataset config alongside ROOT input.
- **Format-aware field resolution**: Structured array helpers now resolve nested parquet fields explicitly, allowing inputs such as `Jet_is_B4`, `Jet_pt`, and `MET_pt` to be read from nested parquet schemas, when being seperated by an "_".
- **Data format handling**: Improved handling of different data formats with [DataFormatLoader.py](utils/dataset/DataFormatLoader.py) allows for easier extension to new formats in the future.
- New data formats can be added in [`data_formats.py`](utils/dataset/data_formats.py) by extending `DataFormatName` and  adding a corresponding `get_field` function.

#### Changed
- **Default format**: `root` is now the default `data_format` when no explicit format is configured.
- **Input validation**: Dataset construction now validates that a filelist contains a single supported format and rejects mixed ROOT/parquet inputs early.


---
## [1.1.2] - JetClass - 2026-01

#### Added
- **JetClass dataset**: Added code `Download_JetClass.py` to download [JetClass: A Large-Scale Dataset for Deep Learning in Jet Physics](https://zenodo.org/records/6619768).
- **Config for JetClass**: New configuration file `config/jet_class.yml` following the decription in the article [ParticleTransformer](https://arxiv.org/abs/2202.03772).
- **ParticleTransformer2_JetClass**: An adaptation of ParT_v2 to work with `jet_class` config.
- **Validation dataset**: When needed the validation dataset could be explicitly specified by setting `--val_dataset_version`. Otherwise it will be constructed from `--train_dataset_version` applying `--train-val-split` ratio.
- **Iterations**: Instead of running validation and saving the model each epoch, it can be done with custom frequency set as number of iterations (batches) proceed between saves. The feature is turned on by `--use-iterations True` and controlled by setting `--total-iterations` and `--n-iters-per-save`. Resuming training with this options is not yet implemented. To test the feature, run `tests/test_iterations.sh`.
- **batch_exp_decay**: Added batch exponential decay option for the learning rate scheduler.
- **One test to rule them all**: A grand test to run one-by-one all tests and report results: `tests/run_all_tests.sh`.
- **Speed of training**: Added a metric of speed (batches per second) to the training progress bar to easily check the timing performance of model through training.

#### Changed
- **Inference metrics**: Instead of saving just inference time in `inference_time.npy` now time, loss, and accuracy are saved in `inference_metrics.npz`.
- **datasetClass arguments**: `datasetClass` now accepts only `model_classes` instead of passing whole `model`. All required additional arguments can be passed as kwargs (see an example with the "PAIReD" model).
- **Mixing of files**: Training files are now mixed before splitting in train and validation dataset. This may bring small volatility in final results but ensure robustness and convergence.

---
## [1.1.1] - MLflow for b-hive
#### Added
- **MLflow Integration**: Added MLflow tracking support for model training.
- Available both with and without torch compilation
- Automatically logs system metrics and model performance metrics with a default directory `MLflow_output` in the bhive output folder or at Vanderbilt's MLTF server if a token is exported.
- See [`README.md`](README.md) for details on usage.

---

## [1.1.0] - AN Status, LZ4 Integration & Advanced Features - 2025

Details of this version are described in the CMS Analysis Note [coming soon]().

#### Added
- **Classifier base class**: New base class [`Classifier_base`](utils/models/base_model.py) and abstract base class [`Classifier`](utils/models/abstract_base_models.py) to standardize the b-hive API and improve model consistency
- **torch.compile Support**: PyTorch 2.0 compilation for improved training performance (use `--use-torch-compile True`)
- **LZ4 data format**: Full support for LZ4-compressed data in `DatasetConstructorTask` for smaller file sizes and faster I/O
- **UParTv2 Model**: Implementation of UParT version 2 model
- **Lost Tracks inputs**: New "lost tracks" (lt) feature category for improved jet characterization
- **Adversarial Attacks**: Framework for testing model robustness (PGD, FGSM, JetFool, Optimizer-based attacks) in the [`adversarial_attacks`](utils/adversarial_attacks) module

#### Changed
- **Data Format**: LZ4 compression is now the default format for dataset processing (previously NumPy)
- **Model Interface**: All models now inherit from standardized base classes for consistent API

---

## [1.0.0] - Initial Release - 2023-12

The initial release version for the b-hive machine learning framework documented in DP note [CMS-DP-2024-020](https://cds.cern.ch/record/2896100?ln=de).

#### Added
- **Core Framework**: Law-based task orchestration system
- **Data Processing**: `DatasetConstructorTask` with `coffea_processor` for converting ROOT files to `numpy structured arrays`
- **Training Pipeline**: `TrainingTask` with reweighting and multi-epoch support
- **Inference**: `InferenceTask` for model evaluation on test datasets
- **Evaluation**: `ROCCurveTask` and `WorkingPointTask` for performance assessment
- **Model Architectures**: DeepJet, ParticleNet, ParticleTransformer implementations
- **Configuration System**: YAML-based configs for HLT, offline (and L1T) scenarios
- **Coffea Processors**: ROOT file processors for NanoAOD and DeepNTuple formats
- **Reweighting**: pT/η-based sample reweighting for balanced training


---
---

# How to Write Changelog Entries

When adding a new entry, follow these guidelines:

**What to Include:**
- **New Features**: New models, tasks, utilities, or capabilities
- **Behavior Changes**: Modifications to existing functionality that users should know about
- **Breaking Changes**: Changes that require user action (config updates, API changes, etc.)
- **Moved/Reorganized**: Files or modules relocated to different directories
- **Performance**: Significant speed or memory improvements
- **Bug Fixes**: Only notable fixes that affect user workflows

**What to Exclude:**
- Internal refactoring that doesn't affect users
- Minor code cleanup or formatting
- Documentation typos (unless they fix critical misunderstandings)

**Format:**
Use the following categories as appropriate:
- `#### Added` - New features, models, tasks
- `#### Changed` - Behavior modifications, moved files
- `#### Deprecated` - Features that will be removed in future versions
- `#### Removed` - Features that have been removed
- `#### Fixed` - Bug fixes
- `#### Performance` - Speed or memory improvements
- `#### Breaking Changes` - Changes requiring user action

---

## Template for Future Entries

```markdown
## [X.Y.Z] - Short Description - YYYY-MM

#### Added
- **Feature Name**: Brief description of what was added and how to use it

#### Changed
- **Component Name**: What changed and how it affects users
- **File Location**: If files moved, note old → new location

#### Breaking Changes
- **What broke**: Clear description of what users need to update

#### Fixed
- **Issue**: What bug was fixed and its impact

#### Performance
- **Optimization**: What was improved and expected speedup
```

