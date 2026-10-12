# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

import awkward as ak
import numpy as np
from functools import reduce
from typing import List
import operator
from utils.dataset.dataset_format import (
    resolve_data_format_from_events,
    get_nested_field,
    build_eval_dict_for_format,
)


def join_struct_arrays(*arrs):
    dtype = [(name, d[0]) for arr in arrs for name, d in arr.dtype.fields.items()]
    r = np.empty(arrs[0].shape, dtype=dtype)
    for a in arrs:
        for name in a.dtype.names:
            r[name] = a[name]
    return r


def structured_array_from_event_tree(
    events=None,
    data_slice=None,
    keys: list[str] = None,
    feature_length: int = None,
    precision=np.float32,
) -> np.ndarray:
   
    dtype = np.dtype(
        [
            (
                (name, precision, feature_length)
                if feature_length > 1
                else (name, precision)
            )
            for name in keys
        ]
    )
    
    arr = np.zeros(np.sum(data_slice), dtype=dtype)
    
    data_format = resolve_data_format_from_events(events)
    
    for key, dtype_name in zip(keys, dtype.fields):
        if feature_length == 1:
            field_data = ak.flatten(get_nested_field(events, key, data_format, feature_length),axis=-1)
            field_data=field_data[data_slice]
            arr[key] = np.array(ak.flatten(field_data,axis=-1), dtype=[(dtype_name, precision)])
        else:
            for i in range(feature_length):
                # flat NanoAOD stores candidate i as <key>_i; slots the file doesn't have stay 0,
                if i > 0 and f"{key}_{i}" not in events.fields:
                    break
                field_data = ak.flatten(get_nested_field(events, key+"_"+str(i), data_format, feature_length),axis=-1)
                field_data=field_data[data_slice]
                arr[key][:, i] = np.array(ak.flatten(field_data,axis=-1), dtype=[(dtype_name, precision)])

    return arr


def structured_custom_array_from_event_tree(
    events=None,
    data_slice=None,
    keys: list[str] = None,
    custom_keys: list[str] = None,
    custom_formulas: list[str] = None,
    feature_length: int = None,
    jet_template=None,
    precision=np.float32,
) -> np.ndarray:

    base_arr = structured_array_from_event_tree(
        events=events,
        data_slice=data_slice,
        keys=keys,
        feature_length=feature_length,
        precision=precision,
    )
    n_jets = len(base_arr)
    eval_dict = {"np": np, "numpy": np, "ak": ak, "awkward": ak}
    names = {
        name
        for formula in custom_formulas
        for name in compile(formula, "<custom feature>", "eval").co_names
    }
    for name in names:
        if name in events.fields:
            per_jet = ak.to_numpy(
                ak.flatten(ak.broadcast_arrays(events[name], jet_template)[0], axis=-1)
            )[data_slice]
            eval_dict[name] = per_jet if feature_length == 1 else per_jet[:, np.newaxis]
        elif f"{name}_0" in events.fields:
            eval_dict[name] = np.stack(
                [
                    ak.to_numpy(ak.flatten(events[f"{name}_{i}"], axis=-1))[data_slice]
                    if f"{name}_{i}" in events.fields
                    else np.zeros(n_jets)
                    for i in range(feature_length)
                ],
                axis=1,
            )

    custom_arr = np.zeros(
        n_jets,
        dtype=[
            (name, precision, feature_length) if feature_length > 1 else (name, precision)
            for name in custom_keys
        ],
    )
    with np.errstate(all="ignore"):
        for key, formula in zip(custom_keys, custom_formulas):
            custom_arr[key] = eval(formula, eval_dict)

    # reapply the zero padding to avoid having -inf, Nan values from custom feature computation
    if feature_length > 1 and keys and custom_keys:
        empty_slot = reduce(np.logical_and, [base_arr[key] == 0 for key in keys])
        for key in custom_keys:
            custom_arr[key][empty_slot] = 0

    return join_struct_arrays(base_arr, custom_arr)



def structured_array_from_tree(
    events=None,
    keys: list[str] = None,
    feature_length: int = None,
    precision=np.float32,
) -> np.ndarray:
    dtype = np.dtype(
        [
            (
                (name, precision, feature_length)
                if feature_length > 1
                else (name, precision)
            )
            for name in keys
        ]
    )
    arr = np.empty((len(events),), dtype=dtype)
    
    data_format = resolve_data_format_from_events(events)
    
    for key, dtype_name in zip(keys, dtype.fields):
        field_data = get_nested_field(events, key, data_format, feature_length)
        if feature_length == 1:
            arr[key] = np.array(field_data, dtype=[(dtype_name, precision)])
        else:
            arr[key] = ak.to_numpy(
                ak.values_astype(
                    ak.fill_none(
                        ak.pad_none(field_data, feature_length)[:, :feature_length], 0
                    ),
                    precision,
                )
            )
    return arr


def structured_custom_array_from_tree(
    events=None,
    keys: list[str] = None,
    custom_keys: List[str] = None,
    custom_formulas: List[str] = None,
    feature_length: int = None,
    precision=np.float32,
) -> np.ndarray:
    dtype = np.dtype(
        [
            (
                (name, precision, feature_length)
                if feature_length > 1
                else (name, precision)
            )
            for name in (keys + custom_keys)
        ]
    )

    data_format = resolve_data_format_from_events(events)
    eval_dict = build_eval_dict_for_format(events, data_format)
    
    eval_dict.update({"np": np, "numpy": np, "ak": ak, "awkward": ak})

    arr = np.empty((len(events),), dtype=dtype)

    dtype = np.dtype(
        [
            (
                (name, precision, feature_length)
                if feature_length > 1
                else (name, precision)
            )
            for name in keys
        ]
    )
    for key, dtype_name in zip(keys, dtype.fields):
        field_data = get_nested_field(events, key, data_format, feature_length)
        if feature_length == 1:
            arr[key] = np.array(field_data, dtype=[(dtype_name, precision)])
        else:
            arr[key] = ak.to_numpy(
                ak.values_astype(
                    ak.fill_none(
                        ak.pad_none(field_data, feature_length)[:, :feature_length], 0
                    ),
                    np.float32,
                )
            ).astype(precision)

    dtype = np.dtype(
        [
            (
                (name, precision, feature_length)
                if feature_length > 1
                else (name, precision)
            )
            for name in custom_keys
        ]
    )
    with np.errstate(all="ignore"):
        for key, formula, dtype_name in zip(custom_keys, custom_formulas, dtype.fields):
            if feature_length == 1:
                arr[key] = np.array(
                    eval(formula, eval_dict), dtype=[(dtype_name, precision)]
                )
            else:
                arr[key] = ak.to_numpy(
                    ak.values_astype(
                        ak.fill_none(
                            ak.pad_none(eval(formula, eval_dict), feature_length)[
                                :, :feature_length
                            ],
                            0,
                        ),
                        np.float32,
                    )
                ).astype(precision)
    return arr

# Helper function: interpret a condition (raw scalar or dict like {">": 0})
def matches_condition(branch_values, condition):
    """
    Returns a boolean array specifying which events match the condition.
    """
    # Simple operator lookup
    OPERATORS = {
        "==": operator.eq,
        "!=": operator.ne,
        ">":  operator.gt,
        "<":  operator.lt,
        ">=": operator.ge,
        "<=": operator.le,
    }
    # If condition is just a scalar, do equality check
    if not isinstance(condition, dict):
        return branch_values == condition

    # Otherwise parse operator and threshold
    (op_key, threshold), = condition.items()  # e.g. {">": 0} -> op_key=">", threshold=0
    return OPERATORS[op_key](branch_values, threshold)

def structured_array_from_tree_truth_from_dict(
    events=None,
    truth_dict: dict[str] = None,
    feature_length: int = None,
    precision=np.float32,
) -> np.ndarray:
    dtype = np.dtype([(name, precision) for name in truth_dict.keys()])
    arr = np.empty((len(events),), dtype=dtype)
    """
    this stitches flavour branches together example:

    label_b = (hflav_== 5 && tau_flav == 0)
    label_ud = (tauflav == 0 && hflav == 0 && ( pflav == 0 || pflav == 1 || ... )) 

    """
    for (key, truth_config), dtype_name in zip(truth_dict.items(), dtype.fields):
        if isinstance(truth_config, list):
            # in case of nested structure
            arr[key] = np.array(
                reduce(
                    np.logical_and,
                    (
                        reduce(
                            np.logical_or,
                            (
                                matches_condition(events[flav_branch], value)
                                for value in values
                            ),
                        )
                        for flav_branches in truth_config
                        for flav_branch, values in flav_branches.items()
                    ),
                ),
                dtype=[(dtype_name, precision)],
            )
            # print(
            #     f"flavour select: {key}\n",
            #     " and\n".join(
            #         " or ".join(f"{flav_branch} == {value}" for value in values)
            #         for flav_branches in truth_config
            #         for flav_branch, values in flav_branches.items()
            #     ),
            # )
            # print("#" * 10)
        elif isinstance(truth_config, str):
            # in case for flat array
            arr[key] = np.array(events[key], dtype=[(dtype_name, precision)])
    return arr


def structured_array_from_event_truth_from_dict(
    events=None,
    truth_dict: dict = None,
    jet_template=None,
    precision=bool,
) -> np.ndarray:
    """

    Event-structured input (e.g. BTV NanoAOD): conditions are evaluated on the per-event arrays and broadcast onto the jet lists of jet_template (e.g. events["Jet_pt"]).

    """
    arr = np.empty(
        len(ak.flatten(jet_template, axis=-1)),
        dtype=[(key, precision) for key in truth_dict],
    )
    for key, truth_config in truth_dict.items():
        # items of truth_config are connected with AND, values of one branch with OR
        mask = reduce(
            np.logical_and,
            (
                reduce(
                    np.logical_or,
                    (matches_condition(events[branch], value) for value in values),
                )
                for condition in truth_config
                for branch, values in condition.items()
            ),
        )
        arr[key] = ak.to_numpy(
            ak.flatten(ak.broadcast_arrays(mask, jet_template)[0], axis=-1)
        )
    return arr
