# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

from torch import optim
from inspect import signature


def OptimizerLoader(
    optimizer_name: str,
    learning_rate: float,
    params,
    **kwargs,
) -> object:
    """
    Loads the optimizer based on the specified name and parameters.

    Args:
        optimizer_name (str): The name of the optimizer to use.
        params: Parameters of the model to optimize.
        learning_rate (float, optional): Learning rate for the optimizer. Default depends on the optimizer.
        **kwargs: Additional keyword arguments for the optimizer.

    Returns:
        torch.optim.Optimizer: An instance of the specified optimizer.

    Raises:
        NotImplementedError: If the optimizer name is not recognized.
    """
    # Paper ParT / weaver: Lookahead(k=6, α=0.5) + RAdam (β=(0.95,0.999), ε=1e-5, WD=0)
    if optimizer_name in ("Ranger", "ranger"):
        from utils.optimizer.ranger import Ranger_PAIReD

        ranger_keys = {"betas", "eps", "weight_decay", "alpha", "k"}
        ranger_kwargs = {k: v for k, v in kwargs.items() if k in ranger_keys}
        return Ranger_PAIReD(params, lr=learning_rate, **ranger_kwargs)

    optimizer_dict = {
        "Adam": optim.Adam,
        "AdamW": optim.AdamW,
        "Adamax": optim.Adamax,
        "NAdam": optim.NAdam,
        "RMSprop": optim.RMSprop,
        "Adadelta": optim.Adadelta,
        "Adafactor": optim.Adafactor,
        "Adagrad": optim.Adagrad,
        "ASGD": optim.ASGD,
        "LBFGS": optim.LBFGS,
        "RAdam": optim.RAdam,
        "Rprop": optim.Rprop,
        "SGD": optim.SGD,
    }

    optimizer_class = optimizer_dict.get(optimizer_name)
    if optimizer_class is None:
        raise NotImplementedError(
            f"{optimizer_name} is not implemented. Supported optimizers: "
            f"{list(optimizer_dict.keys()) + ['Ranger']}"
        )

    # Validate kwargs against the optimizer's signature
    valid_params = set(signature(optimizer_class).parameters.keys())
    valid_kwargs = {key: value for key, value in kwargs.items() if key in valid_params}

    # Initialize the optimizer with the specified parameters
    return optimizer_class(params, lr=learning_rate, **valid_kwargs)
