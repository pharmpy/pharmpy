# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, get_args

from pharmpy.deps import altair as alt
from pharmpy.deps import numpy as np
from pharmpy.deps import pandas as pd
from pharmpy.model import Model
from pharmpy.modeling import (
    calculate_eta_shrinkage,
    get_thetas,
    plot_abs_cwres_vs_ipred,
    plot_cwres_vs_idv,
    plot_dv_vs_ipred,
    plot_dv_vs_pred,
    plot_eta_distributions,
    set_initial_estimates,
)
from pharmpy.tools.run import rank_models
from pharmpy.workflows import ModelEntry, ModelfitResults, Results

DataFrame = Any  # NOTE: Should be pd.DataFrame but we want lazy loading

RANK_TYPES_TYPE_HINT = Literal['ofv', 'lrt', 'aic', 'bic', 'mbic']
RANK_TYPES = frozenset(get_args(RANK_TYPES_TYPE_HINT))


def update_initial_estimates(
    model: Model,
    modelfit_results: ModelfitResults | None,
    move_est_close_to_bounds=True,
    max_theta=False,
):
    if modelfit_results is None:
        return model
    if not modelfit_results.minimization_successful and (
        modelfit_results.termination_cause != 'rounding_errors'
        or np.isnan(modelfit_results.significant_digits)
    ):
        return model

    pe = dict(modelfit_results.parameter_estimates)
    if max_theta:
        for theta in get_thetas(model):
            if theta.name in pe and pe[theta.name] > 1000000:
                pe[theta.name] = 10000

    model = set_initial_estimates(
        model,
        pe,
        move_est_close_to_bounds=move_est_close_to_bounds,
        strict=False,
    )

    return model


@dataclass(frozen=True)
class ToolResults(Results):
    summary_tool: Any | None = None
    summary_models: pd.DataFrame | None = None
    summary_errors: pd.DataFrame | None = None
    final_model: Model | None = None
    final_results: ModelfitResults | None = None
    final_model_dv_vs_ipred_plot: alt.Chart | None = None
    final_model_dv_vs_pred_plot: alt.Chart | None = None
    final_model_cwres_vs_idv_plot: alt.Chart | None = None
    final_model_abs_cwres_vs_ipred_plot: alt.Chart | None = None
    final_model_eta_distribution_plot: alt.Chart | None = None
    final_model_eta_shrinkage: pd.Series | None = None


T = TypeVar('T', bound=ToolResults)


def summarize_tool(
    model_entries: Sequence[ModelEntry],
    start_model_entry: ModelEntry,
    rank_type: str,
    cutoff: float | None,
    bic_type: str = 'mixed',
    strictness: str | None = None,
    penalties=None,
) -> DataFrame:
    start_model_res = start_model_entry.modelfit_results
    models_res = [model_entry.modelfit_results for model_entry in model_entries]

    if rank_type == 'mbic':
        rank_type = 'bic'

    start_model = start_model_entry.model
    models = [model_entry.model for model_entry in model_entries]

    df_rank = rank_models(
        start_model,
        start_model_res,
        models,
        models_res,
        strictness=strictness,
        rank_type=rank_type,
        cutoff=cutoff,
        bic_type=bic_type,
        penalties=penalties,
    )
    rows = {}

    for model_entry in [start_model_entry] + model_entries:
        model = model_entry.model
        parent_model = model_entry.parent if model_entry.parent is not None else model
        description = model.description
        n_params = len(model.parameters.nonfixed)
        if model.name == start_model.name:
            d_params = 0
        else:
            d_params = n_params - len(start_model.parameters.nonfixed)
        rows[model.name] = (description, n_params, d_params, parent_model.name)

    colnames = ['description', 'n_params', 'd_params', 'parent_model']
    index = pd.Index(rows.keys(), name='model')
    df_descr = pd.DataFrame(rows.values(), index=index, columns=colnames)

    df = pd.concat([df_descr, df_rank], axis=1)
    df['parent_model'] = df.pop('parent_model')

    df_sorted = df.reindex(df_rank.index)

    assert df_sorted is not None
    return df_sorted


def create_plots(model: Model | None, results: ModelfitResults | None):
    if model is None:
        return {
            'dv_vs_pred': None,
            'dv_vs_ipred': None,
            'cwres_vs_idv': None,
            'abs_cwres_vs_ipred': None,
            'eta_distribution': None,
        }

    if 'dvid' in model.datainfo.types:
        dvid_name = model.datainfo.typeix['dvid'].names[0]
    else:
        dvid_name = None

    pred = results.predictions
    res = results.residuals

    if pred is not None and 'PRED' in pred.columns:
        dv_vs_pred_plot = plot_dv_vs_pred(model, results.predictions, dvid_name)
    else:
        dv_vs_pred_plot = None

    if pred is not None and ('IPRED' in pred.columns or 'CIPREDI' in pred.columns):
        dv_vs_ipred_plot = plot_dv_vs_ipred(model, results.predictions, dvid_name)
    else:
        dv_vs_ipred_plot = None

    if (
        pred is not None
        and res is not None
        and ('IPRED' in pred.columns or 'CIPREDI' in pred.columns)
        and 'CWRES' in res.columns
    ):
        cwres_vs_idv_plot = plot_cwres_vs_idv(model, results.residuals, dvid_name)
    else:
        cwres_vs_idv_plot = None

    if pred is not None and res is not None and 'CWRES' in res.columns:
        abs_cwres_vs_ipred_plot = plot_abs_cwres_vs_ipred(
            model,
            predictions=results.predictions,
            residuals=results.residuals,
            stratify_on=dvid_name,
        )
    else:
        abs_cwres_vs_ipred_plot = None

    if results.individual_estimates is not None and results.individual_estimates.any(axis=None):
        eta_distribution_plot = plot_eta_distributions(model, results.individual_estimates)
    else:
        eta_distribution_plot = None

    return {
        'dv_vs_pred': dv_vs_pred_plot,
        'dv_vs_ipred': dv_vs_ipred_plot,
        'cwres_vs_idv': cwres_vs_idv_plot,
        'abs_cwres_vs_ipred': abs_cwres_vs_ipred_plot,
        'eta_distribution': eta_distribution_plot,
    }


def table_final_parameter_estimates(parameter_estimates, ses):
    rse = ses / parameter_estimates
    rse.name = "RSE"
    df = pd.concat([parameter_estimates, rse], axis=1)
    return df


def table_final_eta_shrinkage(model, results):
    if results is None:
        return None
    if results.parameter_estimates is not None and results.individual_estimates is not None:
        eta_shrinkage = calculate_eta_shrinkage(
            model, results.parameter_estimates, results.individual_estimates
        )
    else:
        eta_shrinkage = None
    return eta_shrinkage


def flatten_list(lst):
    result = []
    for item in lst:
        if isinstance(item, (list, tuple)):
            result.extend(flatten_list(item))
        else:
            result.append(item)
    return result


def concat_summaries(summaries, keys):
    with warnings.catch_warnings():
        # Needed because of warning in pandas 2.1.1
        warnings.filterwarnings(
            "ignore",
            message="The behavior of DataFrame concatenation with empty or all-NA entries is deprecated",
            category=FutureWarning,
        )

        return pd.concat(summaries, keys=keys, names=['step'])


def add_parent_column(df, model_entries):
    parent_dict = {me.model.name: me.parent.name if me.parent else '' for me in model_entries}
    model_names = df.index.values
    df['parent_model'] = [parent_dict[name] for name in model_names]
    return df
