# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later


from __future__ import annotations

from typing import Literal

from pharmpy.basic import Expr
from pharmpy.basic.expr import remove_variable_impact
from pharmpy.model import (
    Assignment,
    ColumnInfo,
    Compartment,
    CompartmentalSystem,
    CompartmentalSystemBuilder,
    DataVariable,
    Model,
    Statements,
    get_and_check_odes,
    output,
)
from pharmpy.modeling import (
    calculate_summary_statistic,
    create_symbol,
    get_central_volume_and_clearance,
    remove_unused_parameters_and_rvs,
    set_initial_condition,
)

from .error import set_proportional_error_model
from .odes import add_individual_parameter, set_initial_estimates

PDTypes = Literal['linear', 'emax', 'sigmoid', 'step', 'loglin', 'exp', 'none']
PlaceboTypes = Literal[
    'linear', 'exp_decrease', 'tmax', 'exp_approach_to_new_SS', 'inverse_bateman', 'none'
]


def add_effect_compartment(model: Model, expr: PDTypes, variable: str | None = None) -> Model:
    r"""Add an effect compartment.

    Implemented PD models are:


    * Linear:

        .. math:: E = B \cdot (1 + \text{slope} \cdot C)

    * Emax:

        .. math:: E = B \cdot \Bigg(1 + \frac {E_{max} \cdot C } { EC_{50} + C}  \Bigg)

    * Step effect:

        .. math:: E = \Biggl \lbrace {B \quad \text{if C} \leq 0 \atop B \cdot (1+ E_{max}) \quad \text{else}}

    * Sigmoidal:

        .. math::  E=\Biggl \lbrace {B \cdot \Bigl(1+\frac{E_{max} \cdot C^n}{EC_{50}^n+C^n}\Bigl) \quad \
                    \text{if C}>0 \atop B \quad \text{else}}

    * Log-linear:

        .. math:: E = \text{slope} \cdot \text{log}(C + C_0)

    * Exponential:

        .. math:: E = \text{slope} \cdot C^n

    :math:`B` is the baseline effect

    Parameters
    ----------
    model : Model
        Pharmpy model
    expr : {'linear', 'emax', 'sigmoid', 'step', 'loglin'}
        Name of the PD effect function.
    variable : str
        Name of variable to use (if None concentration will be used)

    Returns
    -------
    Model
        Updated Pharmpy model

    Examples
    --------
    >>> from pharmpy.modeling import *
    >>> model = load_example_model("pheno")
    >>> model = add_effect_compartment(model, "linear")
    >>> model.statements.ode_system.find_compartment("EFFECT")
    Compartment(EFFECT, amount=A_EFFECT(t), input=KE0*A_CENTRAL(t)/VC)
    """
    if variable is None:
        vc, _ = get_central_volume_and_clearance(model)
        odes = get_and_check_odes(model)
        central = odes.central_compartment
        variable_symb = central.amount / vc
        concentration = True
    else:
        odes = None
        variable_symb = Expr.symbol(variable)
        concentration = False

    ke0 = Expr.symbol("KE0")
    met = Expr.symbol('MET')
    model = add_individual_parameter(model, met.name)
    ke0_ass = Assignment.create(ke0, 1 / met)

    if odes is not None:
        cb = CompartmentalSystemBuilder(odes)
    else:
        cb = CompartmentalSystemBuilder()

    effect = Compartment.create("EFFECT", input=ke0 * variable_symb)
    cb.add_compartment(effect)
    cb.add_flow(effect, output, ke0)

    model = model.replace(
        statements=Statements(
            model.statements.before_odes
            + ke0_ass
            + CompartmentalSystem(cb)
            + model.statements.after_odes
        )
    )

    model = _add_effect(
        model, expr, effect.amount if variable is None else variable_symb, concentration
    )
    return model.update_source()


def set_direct_effect(model: Model, expr: PDTypes, variable: str | None = None) -> Model:
    r"""Add an effect to a model.

    Effects are by default using concentratrion, but any user specified
    variable in the model can be used. Implemented PD models are:


    * Linear:

        .. math:: E = B \cdot (1 + \text{slope} \cdot C)

    * Emax:

    .. math:: E = B \cdot \Bigg(1 + \frac {E_{max} \cdot C } { EC_{50} + C}  \Bigg)

    * Step effect:

        .. math::  E=\Biggl \lbrace {B \cdot (1+ E_{max}) \quad \text{if C}>0 \atop B \quad \text{else}}

    * Sigmoidal:

        .. math::  E=\Biggl \lbrace {B \cdot \Bigl(1+\frac{E_{max} \cdot C^n}{EC_{50}^n+C^n}\Bigl) \quad \
                    \text{if C}>0 \atop B \quad \text{else}}

    * Log-linear:

        .. math:: E = \text{slope} \cdot \text{log}(C + C_0)

    * Exponential:

        .. math:: E = \text{slope} \cdot C^n

    * No effect:

        .. math: E = 0

    :math:`B` is the baseline effect

    Parameters
    ----------
    model : Model
        Pharmpy model
    expr : {'linear', 'emax', 'sigmoid', 'step', 'loglin', 'none'}
        Name of PD effect function.
    variable : str
        Name of variable to use (if None concentration will be used)

    Returns
    -------
    Model
        Updated Pharmpy model

    Examples
    --------
    >>> from pharmpy.modeling import *
    >>> model = load_example_model("pheno")
    >>> model = set_direct_effect(model, "linear")
    >>> model.statements.find_assignment("E")
        SLOPE⋅A_CENTRAL(t)
        ──────────────────
    E =         VC

    """
    if variable is None:
        vc, _ = get_central_volume_and_clearance(model)
        odes = get_and_check_odes(model)
        conc_expr = odes.central_compartment.amount / vc
        variable_symb = conc_expr
        for s in model.statements.after_odes:
            if s.expression == conc_expr:
                variable_symb = s.symbol
                break
        concentration = True
    else:
        variable_symb = Expr.symbol(variable)
        if (
            variable not in model.datainfo.names
            and variable_symb not in model.statements.free_symbols
        ):
            raise ValueError(f'Variable {variable} could not be found')
        concentration = False
    model = _add_effect(model, expr, variable_symb, concentration)

    return model.update_source()


def _add_baseline_effect(model: Model) -> Model:
    b = model.statements.find_assignment("B")
    if b is None:
        model = add_individual_parameter(model, "B")
    return model


def _handle_zero(model: Model, expr: Expr) -> Expr:
    idv = model.datainfo.idv_column.symbol
    if expr.is_piecewise():
        args = expr.piecewise_args
        non_zero_arg = args[0] if args[0][0] != 0 else args[1]
        condition = (idv <= 0) | (~non_zero_arg[1])
        expr = non_zero_arg[0]
        expr = Expr.piecewise((Expr.integer(0), condition), (expr, True))
    else:
        expr = Expr.piecewise((Expr.integer(0), idv <= 0), (expr, True))
    return expr


def _add_drug_effect(model: Model, expr: str, conc, zero_handled=True) -> Model:
    if expr == "linear":
        s = create_symbol(model, "SLOPE")
        model = add_individual_parameter(model, s.name, lower=-float("inf"))
        effect = s * conc
        if not zero_handled:
            effect = _handle_zero(model, effect)
    elif expr == "exp":
        s = create_symbol(model, "SLOPE")
        model = add_individual_parameter(model, s.name, lower=-float("inf"))
        n = create_symbol(model, "N")
        model = add_individual_parameter(model, n.name, lower=-float("inf"))
        effect = s * (conc**n)
        if not zero_handled:
            effect = _handle_zero(model, effect)
    elif expr == "emax":
        emax = Expr.symbol("E_MAX")
        model = add_individual_parameter(model, emax.name, lower=-1.0)
        x50 = _get_x50(model, conc)
        model = add_individual_parameter(model, x50.name)
        effect = emax * conc / (x50 + conc)
        if not zero_handled:
            effect = _handle_zero(model, effect)
    elif expr == "step":
        emax = Expr.symbol("E_MAX")
        model = add_individual_parameter(model, emax.name, lower=-1.0)
        effect = Expr.piecewise((emax, conc > 0), (Expr.integer(0), True))
        if not zero_handled:
            effect = _handle_zero(model, effect)
    elif expr == "sigmoid":
        emax = Expr.symbol("E_MAX")
        model = add_individual_parameter(model, emax.name, lower=-1.0)
        x50 = _get_x50(model, conc)
        model = add_individual_parameter(model, x50.name)
        n = Expr.symbol("N")  # Hill coefficient
        model = add_individual_parameter(model, n.name)
        model = set_initial_estimates(model, {"POP_N": 1})
        effect = Expr.piecewise(
            ((emax * conc**n / (x50**n + conc**n)), conc > 0), (Expr.integer(0), True)
        )
        if not zero_handled:
            effect = _handle_zero(model, effect)
    elif expr == "loglin":
        s = Expr.symbol("SLOPE")
        e0 = Expr.symbol("B")
        model = add_individual_parameter(model, s.name, lower=-float("inf"))
        effect = s * (conc + (e0 / s).exp()).log()
        if not zero_handled:
            effect = _handle_zero(model, effect)
    elif expr == "none":
        effect = Expr.integer(0)

    else:
        raise ValueError(f'Unknown model "{expr}".')

    model = _add_E(model, effect)

    return model


def _add_E(model: Model, effect: Expr) -> Model:
    E = Assignment(Expr.symbol("E"), effect)
    e_index = model.statements.find_assignment_index("E")
    if e_index is None:
        r_index = model.statements.find_assignment_index("R")
        if r_index is None:
            model = model.replace(statements=model.statements + E)
        else:
            statements = model.statements[0:r_index] + E + model.statements[r_index:]
            model = model.replace(statements=statements)
    else:
        old_E = model.statements[e_index]
        removed_symbols = old_E.rhs_symbols
        statements = model.statements[0:e_index] + E + model.statements[e_index + 1 :]
        statements = statements.remove_symbol_definitions(removed_symbols, E)
        model = model.replace(statements=statements)
        model = remove_unused_parameters_and_rvs(model)
    return model


def _get_x50(model: Model, conc) -> Expr:
    x50_name = "EC_50"
    conc_assign = model.statements.find_assignment(conc)
    if conc_assign and model.statements.ode_system is not None:
        central = model.statements.ode_system.central_compartment
        elimination_rate = model.statements.ode_system.get_flow(central, output)
        amount = central.amount
        if conc_assign.expression == amount * elimination_rate:
            x50_name = "EDK_50"
        elif conc_assign.expression == amount:
            x50_name = "A_50"
        else:
            x50_name = "EC_50"
    return Expr.symbol(x50_name)


def _add_response(model: Model, expr: str):
    r_index = model.statements.find_assignment_index("R")
    E = Expr.symbol("E")
    if r_index is not None:
        assignment = model.statements[r_index]
        assert isinstance(assignment, Assignment)
        expression = remove_variable_impact(assignment.expression, E)
        expression = expression * (Expr.integer(1) + E)
        assignment = Assignment(Expr.symbol("R"), expression)
        statements = model.statements[0:r_index] + assignment + model.statements[r_index + 1 :]
    else:
        b = Expr.symbol("B")
        assignment = Assignment(Expr.symbol("R"), b * (Expr.integer(1) + E))
        statements = model.statements + assignment
    model = model.replace(statements=statements)
    return model


def _add_dependent_variable(model: Model, expr: str):
    R = Expr.symbol("R")
    found_dv_with_R = False
    for dv in model.dependent_variables:
        a = model.statements.get_assignment(dv)
        if R in a.expression.free_symbols:
            found_dv_with_R = True
            break

    if not found_dv_with_R:
        # Add dependent variable Y_2
        y_2 = Expr.symbol('Y_2')
        y = Assignment.create(y_2, R)
        dvs = model.dependent_variables.replace(y_2, 2)
        dvcol = model.datainfo.dv_column
        if len(dvcol) == 1 and model.dataset is None:
            # Adds new DV and DVID if needed into datainfo only if have no dataset
            # (cannot create a DVID column in data)
            di = model.datainfo
            pkvar = dvcol.variable_mapping
            pdvar = DataVariable.create("PD", type="dv")
            new_map = {1: pkvar, 2: pdvar}
            try:
                di.typeix['dvid']
            except IndexError:
                dvid_var = DataVariable.create("DVID", type="dvid")
                dvid_col = ColumnInfo.create("DVID", variable_mapping=dvid_var)
                di = di + dvid_col

            new_col = dvcol.replace(variable_mapping=new_map, variable_id="DVID")
            di = di.set_column(new_col)
            model = model.replace(datainfo=di)

        model = model.replace(statements=model.statements + y, dependent_variables=dvs)

        # Add error model
        model = set_proportional_error_model(model, dv=2, zero_protection=False)
    return model


def _add_effect(model: Model, expr: str, conc: Expr, zero_handled: bool = True):
    model = _add_baseline_effect(model)
    model = _add_drug_effect(model, expr, conc, zero_handled)
    model = _add_response(model, expr)
    model = _add_dependent_variable(model, expr)
    return model


def add_indirect_effect(
    model: Model,
    expr: Literal['linear', 'emax', 'sigmoid'],
    prod: bool = True,
    variable: str | None = None,
) -> Model:
    r"""Add indirect (turnover) effect.

    The concentration :math:`C_c` has an impact on the production or degradation rate of the response  R:

    * Production:

        .. math:: \frac {dR}{dt} = k_{in} \cdot (1 + f(C_c)) - k_{out} \cdot R

    * Degradation:

        .. math:: \frac {dR}{dt} = k_{in} - k_{out} \cdot (1 + f(C_c)) \cdot R

    :math:`k_{in}` and :math:`k_{out}` can either be inhibited or stimulated.
    Baseline :math:`B = R(0) = R_0 = k_{in}/k_{out}`.

    Models:

    * Linear:

        .. math:: f(C_c) = \text{slope} \cdot C_c

    * Emax:

        .. math:: f(C_c) = \frac {E_{max} \cdot C_c } { EC_{50} + C_c }

    * Sigmoidal:

        .. math::  f(C_c) = \frac{E_{max} \cdot C_c^n}{EC_{50}^n+C^n}


    Parameters
    ----------
    model : Model
        Pharmpy model
    expr : {'linear', 'emax', 'sigmoid'}
        Name of PD effect function.
    prod : bool
        Production (True) (default) or degradation (False)
    variable : str
        Name of variable to use (if None concentration will be used)

    Returns
    -------
    Model
        Updated Pharmpy model

    Examples
    --------
    >>> from pharmpy.modeling import *
    >>> model = load_example_model("pheno")
    >>> model = add_indirect_effect(model, expr='linear', prod=True)

    """
    if variable is None:
        vc, _ = get_central_volume_and_clearance(model)
        odes = get_and_check_odes(model)
        central = odes.central_compartment
        variable_symb = central.amount / vc
    else:
        odes = None
        variable_symb = Expr.symbol(variable)

    response = Compartment.create("RESPONSE")
    a_response = response.amount

    kin = Expr.symbol("K_IN")
    kout = Expr.symbol("K_OUT")
    met = Expr.symbol('MET')
    model = add_individual_parameter(model, met.name)
    b = Expr.symbol("B")  # baseline
    if b not in model.statements.lhs_symbols:
        model = add_individual_parameter(model, b.name)

    kout_ass = Assignment.create(kout, 1 / met)

    r_assignment = model.statements.find_assignment("R")
    if r_assignment is not None:
        r_expression = r_assignment.expression
        kin_expr = r_expression * kout
    else:
        kin_expr = kout * b
    kin_ass = Assignment.create(kin, kin_expr)

    if expr == 'linear':
        s = Expr.symbol("SLOPE")
        model = add_individual_parameter(model, s.name, lower=-float("inf"))
        E = Expr.symbol("SLOPE") * variable_symb
    elif expr == 'emax':
        emax = Expr.symbol("E_MAX")
        model = add_individual_parameter(model, emax.name, lower=-1.0)
        ec50 = Expr.symbol("EC_50")
        model = add_individual_parameter(model, ec50.name)
        E = emax * variable_symb / (ec50 + variable_symb)
    elif expr == 'sigmoid':
        emax = Expr.symbol("E_MAX")
        ec50 = Expr.symbol("EC_50")
        n = Expr.symbol("N")
        model = add_individual_parameter(model, n.name)
        model = set_initial_estimates(model, {"POP_N": 1})
        model = add_individual_parameter(model, ec50.name)
        model = add_individual_parameter(model, emax.name, lower=-1.0)
        E = emax * variable_symb**n / (ec50**n + variable_symb**n)
    else:
        raise ValueError(f'Unknown model "{expr}".')

    if odes is not None:
        cb = CompartmentalSystemBuilder(odes)
    else:
        cb = CompartmentalSystemBuilder()
    if prod:
        response = Compartment.create("RESPONSE", input=kin * (1 + E))
        cb.add_compartment(response)
        cb.add_flow(response, output, kout)
    elif not prod:
        response = Compartment.create("RESPONSE", input=kin)
        cb.add_compartment(response)
        cb.add_flow(response, output, kout * (1 + E))

    new_statements = Statements(
        model.statements.before_odes
        + kout_ass
        + kin_ass
        + CompartmentalSystem(cb)
        + model.statements.after_odes
    )
    model = model.replace(statements=new_statements)

    model = set_initial_condition(model, "RESPONSE", b)

    r_index = model.statements.find_assignment_index("R")
    if r_index is not None:
        new_r = Assignment(Expr("R"), a_response)
        y_index = model.statements.find_assignment_index("Y")
        assert y_index is not None
        model = model.replace(
            statements=model.statements[:r_index]
            + model.statements[r_index + 1 : y_index]
            + model.statements[y_index + 1 :]
            + new_r
            + model.statements[y_index]
        )

    if odes is not None:
        # Add dependent variable Y_2
        y_2 = Expr.symbol('Y_2')
        y = Assignment(y_2, a_response)
        dvs = model.dependent_variables.replace(y_2, 2)
        model = model.replace(statements=model.statements + y, dependent_variables=dvs)

        # Add error model
        model = set_proportional_error_model(model, dv=2, zero_protection=False)
    else:
        model = model.update_source()

    return model


def set_baseline_effect(model: Model, expr: str = 'const') -> Model:
    r"""Create baseline effect model.

    Currently implemented baseline effects are:

    Constant baseline response (const):

        .. math:: R = B

    Parameters
    ----------
    model : Model
        Pharmpy model
    expr : str
        Name of baseline function.

    Returns
    -------
    Model
        Updated Pharmpy model

    Examples
    --------
    >>> from pharmpy.modeling import *
    >>> model = load_example_model("pheno")
    >>> model = set_baseline_effect(model, expr='const')
    >>> model.statements.find_assignment("R")
    R = B
    """
    B = Expr.symbol("B")
    model = add_individual_parameter(model, B.name)

    R = Assignment(Expr.symbol('R'), B)

    # Add dependent variable Y_2
    y_2 = Expr.symbol('Y_2')
    y = Assignment.create(y_2, R.symbol)
    dvs = model.dependent_variables.replace(y_2, 2)
    model = model.replace(statements=model.statements + R + y, dependent_variables=dvs)

    # Add error model
    model = set_proportional_error_model(model, dv=2, zero_protection=False)

    return model


def set_placebo_model(
    model: Model,
    expr: PlaceboTypes,
    operator: Literal['*', '+', 'prop'] = '*',
) -> Model:
    r"""Add a placebo or disease progression effect to a model.

    .. warning:: This function is under development.

    * linear

        .. math:: R = B + \text{slope} \cdot \text{TIME}

    * exp_decrease

        .. math:: R = B \cdot e^{\frac{-t}{t_D}}

    * tmax

        .. math:: R = B \cdot \frac{t_{max} \cdot t}{t_{50} + t}

    * exp_approach_to_new_SS

        .. math:: R = B + (PDPSS - B) \cdot (1 - e^{-TIME / TD})

    * inverse_bateman

        .. math:: E = B \cdot (e^{-\frac{t}{t_{rec}}} - e^{-\frac{t}{t_{on}}})

    * no placebo-disease progression

        .. math:: R = B + 0

    :math:`B` is the baseline effect

    Parameters
    ----------
    model : Model
        Pharmpy model
    expr : str
        Name of placebo/disease progression effect function.
    operator : str
        Operator to use for combining the baseline with the placebo/disease progression

    Returns
    -------
    Model
        Updated Pharmpy model

    Examples
    --------
    >>> from pharmpy.modeling import *
    >>> model = create_basic_pd_model()
    >>> model = set_placebo_model(model, "linear")
    >>> model.statements.find_assignment("PDP")
    PDP = SLOPE⋅TIME

    """

    r_index = model.statements.find_assignment_index("R")
    if r_index is None:
        raise ValueError("Cannot find response variable R. Is this a PD model?")

    P = Expr.symbol("PDP")

    idv = Expr.symbol(model.datainfo.idv_column.name)
    old_rassign = model.statements.get_assignment("R")
    old_rassign_expr = remove_variable_impact(old_rassign.expression, P)

    def operate(lhs, rhs, operator):
        if operator == '*':
            return lhs * rhs
        elif operator == '+':
            return lhs + rhs
        elif operator == 'prop':
            return lhs * (1 + rhs)
        else:
            raise ValueError(f"Unknown operator {operator}")

    if expr == 'linear':
        slope = create_symbol(model, "SLOPE")
        model = add_individual_parameter(model, slope.name, lower=-float("inf"))
        passign_expr = slope * idv
        rassign_expr = operate(old_rassign_expr, P, operator)
    elif expr == 'exp_decrease':
        if operator != '*':
            raise ValueError('Only * is supported for exp')
        td = create_symbol(model, "TD")
        td_init = 2.0 * calculate_summary_statistic(model, "max", idv.name, default=1.0)
        model = add_individual_parameter(model, td.name, init=td_init)
        passign_expr = (-idv / td).exp()
        rassign_expr = old_rassign_expr * P
    elif expr == 'exp_approach_to_new_SS':
        if operator != '+':
            raise ValueError('Only + is supported for exp_approach_to_new_SS')
        td = create_symbol(model, "TD")
        td_init = 2.0 * calculate_summary_statistic(model, "max", idv.name, default=1.0)
        model = add_individual_parameter(model, td.name, init=td_init)
        pdp_ss = create_symbol(model, "PDP_SS")
        pdp_ss_init = model.parameters['POP_B'].init / 2.0
        model = add_individual_parameter(model, pdp_ss.name, init=pdp_ss_init)
        passign_expr = (pdp_ss - Expr.symbol("B")) * (1 - (-idv / td).exp())
        rassign_expr = old_rassign_expr + P
    elif expr == 'tmax':
        t50 = create_symbol(model, "T50")
        t50_init = 2.0 * calculate_summary_statistic(model, "max", idv.name, default=1.0)
        model = add_individual_parameter(model, t50.name, init=t50_init)
        tmax = create_symbol(model, "TMAX")
        model = add_individual_parameter(model, tmax.name, lower=-1.0)
        passign_expr = tmax * idv / (t50 + idv)
        rassign_expr = operate(old_rassign_expr, P, operator)
    elif expr == 'inverse_bateman':
        if operator != '*':
            raise ValueError('Only * is supported for inverse_bateman')
        t_on = create_symbol(model, "T_ON")
        model = add_individual_parameter(model, t_on.name, init=0.1)
        t_rec = create_symbol(model, "T_REC")
        model = add_individual_parameter(model, t_rec.name, init=0.1)
        passign_expr = (-idv / t_rec).exp() - (-idv / t_on).exp()
        rassign_expr = old_rassign_expr * P
    elif expr == 'none':
        if operator == '*':
            passign_expr = Expr.integer(1)
        else:
            passign_expr = Expr.integer(0)
        rassign_expr = operate(old_rassign_expr, P, operator)
    else:
        raise ValueError(f"Unknown placebo model {expr}")

    passign = Assignment(P, passign_expr)
    new_rassign = Assignment(old_rassign.symbol, rassign_expr)

    p_index = model.statements.find_assignment_index("PDP")
    have_old_pdp_model = p_index is not None

    if p_index is not None:
        statements = model.statements[:p_index] + model.statements[p_index + 1 :]
    else:
        statements = model.statements

    r_index = statements.get_assignment_index("R")
    statements = statements[:r_index] + passign + new_rassign + statements[r_index + 1 :]
    if have_old_pdp_model:
        old_p_deps = model.statements[p_index].rhs_symbols
        statements = statements.remove_symbol_definitions(old_p_deps, passign)

    model = model.replace(statements=statements)
    if have_old_pdp_model:
        model = remove_unused_parameters_and_rvs(model)
    else:
        model = model.update_source()

    return model
