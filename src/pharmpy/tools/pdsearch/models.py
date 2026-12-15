# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import math
from typing import Literal

from pharmpy.internals.df import (
    mean_of_group_means,
    mean_of_group_variances,
    median_of_group_medians,
)
from pharmpy.model import Model
from pharmpy.modeling import (
    get_observations,
    set_description,
    set_initial_estimates,
    set_name,
    set_placebo_model,
)
from pharmpy.modeling.pd import PlaceboTypes
from pharmpy.tools.common import update_initial_estimates
from pharmpy.workflows import ModelEntry


def set_baseline_inits(model: Model) -> Model:
    idc = model.datainfo.id_column.name
    obs = get_observations(model)
    theta_init = median_of_group_medians(obs, by=idc)
    variance = mean_of_group_variances(obs, by=idc)
    mean = mean_of_group_means(obs, by=idc)
    omega_init = math.log(1 + variance / mean**2)
    model = set_initial_estimates(model, {"POP_B": theta_init, "IIV_B": omega_init})
    return model


def create_placebo_model(
    expr: PlaceboTypes, op: Literal['*', '+', 'prop'], i: int, baseme: ModelEntry
) -> ModelEntry:
    base_model = baseme.model

    model = update_initial_estimates(base_model, baseme.modelfit_results)
    model = set_placebo_model(model, expr, op)
    if op == '*':
        txtop = 'mult'
    elif op == '+':
        txtop = 'add'
    else:
        txtop = op

    model = set_name(model, f"placebo_{i}")
    model = set_description(model, model.description + f"; PLACEBO({expr.upper()} {txtop})")
    me = ModelEntry.create(model=model, parent=base_model)
    return me
