# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import Sequence

from pharmpy.basic import BooleanExpr, Expr
from pharmpy.internals.iterator.utils import all_equal
from pharmpy.internals.sequence.lcs import merge_multi_diff_sequence
from pharmpy.model import Assignment, FiniteDistribution, Model, Parameter, Statements


def _create_condition(mixtures: list[int]) -> BooleanExpr:
    cond = BooleanExpr.false()
    s = Expr.symbol("MIXNUM")
    for mixture in mixtures:
        cond |= BooleanExpr.eq(s, mixture + 1)
    return cond


def _merge_statements(all_statements: Sequence[Statements]) -> Statements:
    merge_sequence = merge_multi_diff_sequence(all_statements)

    statements = []
    for statement, included_in in merge_sequence:
        if len(included_in) == len(all_statements):
            statements.append(statement)
        else:
            cond = _create_condition(included_in)
            expression = Expr.piecewise((statement.expression, cond))
            assignment = Assignment(statement.symbol, expression)
            statements.append(assignment)
    return Statements.create(statements)


def merge_models_into_mixture(
    models: Sequence[Model], probabilities: Sequence[Expr | str | float] | None = None
) -> Model:
    """Merge multiple models into a single mixture model.

    All names of parameters, random variables, etc will have to match between the models, i.e.
    if there is a parameter named POP_CL in one model, this must be assumed to be the same parameter
    in the other models. The first model in the sequence will be the primary model used for initial estimates
    etc in cases where a tie breaker is needed.

    Parameters
    ----------
    models : Sequence[Model]
        Multiple Pharmpy models
    probabilities : Sequence[Expr | str | float] | None
        Probabilities in order to assign to each mixture. Either give all
        probabilities or leave one out to assign the remaining probability.
        None to set the default.

    Returns
    -------
    Model
        A mixture model

    Examples
    --------
    >>> from pharmpy.modeling import load_example_model, remove_covariate_effect
    >>> from pharmpy.modeling import merge_models_into_mixture
    >>> model1 = load_example_model("pheno")
    >>> model2 = remove_covariate_effect(model1, "CL", "WGT")
    >>> mixture = merge_models_into_mixture([model1, model2])
    >>> mixture.statements.before_odes
    TVCL = {POP_CL⋅WGT  for MIXNUM = 1
    TVCL = {POP_CL  for MIXNUM = 2
    TVV = POP_VC⋅WGT
          ⎧TVV⋅(COVAPGR + 1)  for APGR < 5
          ⎨
    TVV = ⎩       TVV          otherwise
               ETA_CL
    CL = TVCL⋅ℯ
              ETA_VC
    VC = TVV⋅ℯ
    V = VC
    S₁ = VC
    """

    if len(models) == 0:
        raise ValueError("No models specified")
    elif len(models) == 1:
        raise ValueError("Cannot create a mixture model from one single model")
    elif len(models) > 2:
        raise NotImplementedError("Mixture models with more than 2 mixtures not yet supported")

    if probabilities is not None and len(probabilities) not in {len(models), len(models) - 1}:
        raise ValueError(
            "Invalid number of probabilities given. Must be equal to or one less than "
            "the number of models"
        )

    ode_systems = [model.statements.ode_system for model in models]
    if not all_equal(ode_systems):
        raise ValueError("Different ODE systems not supported")
    if not all_equal([model.value_type for model in models]):
        raise ValueError("All models in a mixture must have the same value types")
    if not all_equal([model.observation_transformation for model in models]):
        raise ValueError("All models in a mixture must have the same observation transformations")
    if not all_equal([model.dependent_variables for model in models]):
        raise ValueError("All models in a mixture must have the same dependent variables")

    before_statements = [model.statements.before_odes for model in models]
    merged = _merge_statements(before_statements)

    if ode_systems[0] is not None:
        merged += ode_systems[0]
        error_statements = [model.statements.error for model in models]
        merged += _merge_statements(error_statements)

    mixture_symbols = merged.rhs_symbols - merged.lhs_symbols - {Expr.symbol('t')}
    base_symbols = models[0].statements.rhs_symbols - models[0].statements.lhs_symbols
    new_symbols = mixture_symbols - base_symbols - {Expr.symbol('MIXNUM')}
    new_parameters = models[0].parameters
    new_rvs = models[0].random_variables
    if new_symbols:
        for sym in set(new_symbols):
            if sym not in new_symbols:
                continue
            for model in models[1:]:
                if sym in model.parameters.symbols:
                    new_parameters += model.parameters[sym]
                    new_symbols.remove(sym)
                elif sym in model.random_variables.symbols:
                    dist = model.random_variables[sym]
                    new_rvs += dist
                    new_symbols -= set(dist.symbols)
                elif sym in models[0].datainfo.symbols:
                    new_symbols.remove(sym)
                else:
                    raise ValueError(f"Unknown symbol {sym}")

    if probabilities is None:
        pmix = Parameter.create("PMIX1", init=0.5, lower=0.0, upper=1.0)
        new_parameters += pmix
        probs = {1: pmix.symbol, 2: 1 - pmix.symbol}
    else:
        probs = {}
        for i, prob in enumerate(probabilities, start=1):
            probs[i] = Expr(prob)
        if len(probabilities) < len(models):
            probs[i + 1] = 1 - Expr(prob)  # FIXME: Supporting only 2 mixtures
    mixture = FiniteDistribution.create("MIXNUM", 'iiv', probs)

    model = models[0].replace(
        statements=merged,
        name="mixture",
        description="Mixture model",
        parameters=new_parameters,
        random_variables=new_rvs,
        mixture=mixture,
    )
    model = model.update_source()
    return model
