# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import Literal

from pharmpy.mfl import ModelFeatures
from pharmpy.model import Model
from pharmpy.modeling import merge_models_into_mixture
from pharmpy.tools.modelfit import create_fit_workflow
from pharmpy.tools.run import run_subtool
from pharmpy.workflows import Context, ModelEntry, ModelfitResults

from .models import (
    create_drug_effect_model,
    create_pkpd_base_model,
    create_placebo_model,
    create_placebo_search_space,
)
from .results import PDSearchResults


def run_ima(
    context: Context,
    model: Model,
    results: ModelfitResults,
    strictness: str,
    parameter_uncertainty_method: Literal['SANDWICH', 'SMAT', 'RMAT', 'EFIM'] | None,
):
    input_me = ModelEntry.create(model, modelfit_results=results)
    context.store_input_model_entry(input_me)
    base = create_pkpd_base_model(model, results)
    fit_base_wf = create_fit_workflow(base)
    context.log_info("Running baseline model")
    base = context.call_workflow(fit_base_wf, "fit-base")

    base_imas = create_ima_models(base)
    fit_imas = create_fit_workflow(base_imas, gather=True)
    context.log_info(f"Running {len(base_imas)} IMA models")
    base_imas = context.call_workflow(fit_imas, "fit-imas")

    ref_model = find_no_effect_model(base_imas)

    rank_base_imas = run_subtool(
        tool_name='modelrank',
        ctx=context,
        models=[me.model for me in base_imas],
        results=[me.modelfit_results for me in base_imas],
        ref_model=ref_model.model,
        rank_type='bic_mixed',
        strictness=strictness,
        parameter_uncertainty_method=parameter_uncertainty_method,
    )

    final_model = rank_base_imas.final_model
    final_results = rank_base_imas.final_results

    res = PDSearchResults(
        final_model=final_model,
        final_results=final_results,
    )

    context.log_info("Finishing pdsearch")
    return res


def find_no_effect_model(mes: list[ModelEntry]) -> ModelEntry:
    for me in mes:
        if "PLACEBO(NONE prop); DIRECTEFFECT(NONE)" in me.model.description:
            return me
    raise ValueError("No effect model not found")


def create_ima_models(baseme: ModelEntry) -> list[ModelEntry]:
    exprs = create_placebo_search_space()
    mfl = ModelFeatures.create("DIRECTEFFECT([NONE,STEP,LINEAR,EMAX,SIGMOID,EXP,LOGLIN])")

    mes = []
    i = 1
    for expr, op in exprs:
        placebo_me = create_placebo_model(expr, op, i, baseme)
        for feature in mfl:
            drug_me = create_drug_effect_model(None, "pkpd", feature, i, placebo_me)
            mixture_model = merge_models_into_mixture([placebo_me.model, drug_me.model], [0.5, 0.5])
            mixture_model = mixture_model.replace(
                name=f"ima{i}", description=drug_me.model.description
            )
            mixture_me = ModelEntry.create(model=mixture_model)
            mes.append(mixture_me)
            i += 1
    return mes
