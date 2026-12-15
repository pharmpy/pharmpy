# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from pharmpy.mfl import ModelFeatures
from pharmpy.modeling import merge_models_into_mixture
from pharmpy.workflows import ModelEntry

from .models import create_drug_effect_model, create_placebo_model, create_placebo_search_space


def create_ima_models(baseme: ModelEntry) -> list[ModelEntry]:
    exprs = create_placebo_search_space()
    mfl = ModelFeatures.create("DIRECTEFFECT([NONE,STEP,LINEAR,EMAX,SIGMOID,EXP,LOGLIN])")

    mes = []
    i = 1
    for expr, op in exprs:
        placebo_me = create_placebo_model(expr, op, i, baseme)
        for feature in mfl:
            drug_me = create_drug_effect_model("", "pkpd", feature, i, placebo_me)
            mixture_model = merge_models_into_mixture([placebo_me.model, drug_me.model], [0.5, 0.5])
            mixture_me = ModelEntry.create(model=mixture_model)
            mes.append(mixture_me)
            i += 1
    return mes
