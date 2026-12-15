# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import Literal

from pharmpy.modeling import set_description, set_name, set_placebo_model
from pharmpy.modeling.pd import PlaceboTypes
from pharmpy.tools.common import update_initial_estimates
from pharmpy.workflows import ModelEntry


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
