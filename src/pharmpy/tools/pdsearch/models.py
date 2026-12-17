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
from pharmpy.mfl import ModelFeature, ModelFeatures
from pharmpy.model import Model
from pharmpy.modeling import (
    add_iiv,
    get_observations,
    set_baseline_effect,
    set_description,
    set_initial_estimates,
    set_name,
    set_placebo_model,
)
from pharmpy.modeling.mfl import generate_transformations
from pharmpy.modeling.pd import PlaceboTypes
from pharmpy.tools.common import update_initial_estimates
from pharmpy.workflows import ModelEntry, ModelfitResults


def set_baseline_inits(model: Model) -> Model:
    idc = model.datainfo.id_column.name
    obs = get_observations(model)
    theta_init = median_of_group_medians(obs, by=idc)
    variance = mean_of_group_variances(obs, by=idc)
    mean = mean_of_group_means(obs, by=idc)
    omega_init = math.log(1 + variance / mean**2)
    model = set_initial_estimates(model, {"POP_B": theta_init, "IIV_B": omega_init})
    return model


def create_pkpd_base_model(model: Model, results: ModelfitResults) -> ModelEntry:
    model = set_baseline_effect(model)
    model = add_iiv(model, ["B"], "exp")
    model = set_baseline_inits(model)
    model = set_name(model, "start")
    model = set_description(model, "BASELINE(CONST)")
    me = ModelEntry.create(model=model)
    return me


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


def create_drug_effect_model(
    treatment_variable: str | None, type: str, feature: ModelFeature, i: int, baseme: ModelEntry
) -> ModelEntry:
    if not treatment_variable and type == 'kpd':
        treatment_variable = 'KPD'
    base_model = baseme.model
    model = update_initial_estimates(base_model, baseme.modelfit_results, max_theta=True)
    mfl = ModelFeatures.create([feature])
    func = generate_transformations(mfl)[0]
    model = func(model, variable=treatment_variable)
    model = set_name(model, f"drug_effect_{i}")
    model = set_description(model, model.description + f"; {feature}")
    me = ModelEntry.create(model=model, parent=base_model)
    return me


def create_placebo_search_space() -> tuple[tuple[str, str], ...]:
    exprs = (
        ("none", "prop"),
        ("linear", "prop"),
        ("linear", "+"),
        ("exp_decrease", "*"),
        ("exp_approach_to_new_SS", "+"),
        ("tmax", "prop"),
        ("tmax", "+"),
        ("inverse_bateman", "*"),
    )
    return exprs
