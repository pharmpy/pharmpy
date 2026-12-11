# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from pharmpy.basic import Expr
from pharmpy.model import Assignment
from pharmpy.modeling import merge_models_into_mixture, remove_covariate_effect


def test_merge_models_into_mixture(load_example_model_for_test):
    model1 = load_example_model_for_test("pheno")
    mix1 = merge_models_into_mixture([model1, model1])
    assert mix1.statements == model1.statements

    model2 = remove_covariate_effect(model1, "CL", "WGT")
    mix2 = merge_models_into_mixture([model1, model2])
    assert mix2.statements[0] == Assignment.create(
        "TVCL", Expr.piecewise(("POP_CL*WGT", "MIXNUM==1"))
    )
    assert mix2.statements[1] == Assignment.create("TVCL", Expr.piecewise(("POP_CL", "MIXNUM==2")))
