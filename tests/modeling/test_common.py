# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import os.path
from functools import partial
from pathlib import Path

import pytest

from pharmpy.basic import BooleanExpr, Expr
from pharmpy.model import ColumnInfo, DataVariable, Ignore
from pharmpy.model import Model as BaseModel
from pharmpy.model.external.nlmixr.model import Model as nlmixrModel
from pharmpy.model.external.nonmem import Model as NMModel
from pharmpy.modeling import (
    add_covariate_effect,
    add_peripheral_compartment,
    convert_model,
    create_basic_pd_model,
    create_basic_pk_model,
    create_joint_distribution,
    filter_dataset,
    fix_parameters,
    get_config_path,
    get_model_code,
    get_model_covariates,
    get_nested_model,
    load_example_dataset,
    load_example_model,
    read_model,
    read_model_from_string,
    remove_iiv,
    remove_unused_parameters_and_rvs,
    rename_symbols,
    set_additive_error_model,
    set_dataset,
    set_description,
    set_direct_effect,
    set_iiv_on_ruv,
    set_instantaneous_absorption,
    set_name,
    split_joint_distribution,
    write_model,
)
from pharmpy.tools.external.results import parse_modelfit_results


def test_get_config_path():
    with pytest.warns(UserWarning):
        assert get_config_path() is None


def test_read_model_path(testdata):
    path = testdata / 'nonmem' / 'minimal.mod'
    model = read_model(path)
    assert model.parameters['THETA_1'].init == 0.1


def test_read_model_str(testdata):
    path = str(testdata / 'nonmem' / 'minimal.mod')
    model = read_model(path)
    assert model.parameters['THETA_1'].init == 0.1


def test_read_model_expanduser(testdata):
    model_path = testdata / "nonmem" / "minimal.mod"
    model_path_relative_to_home = ''
    try:
        model_path_relative_to_home = model_path.relative_to(Path.home())
    except ValueError:  # pragma: no cover
        pytest.skip(
            f'{model_path} is not a descendant of home directory ({Path.home()})'
        )  # pragma: no cover
    path = os.path.join('~', model_path_relative_to_home)
    model = read_model(path)
    assert model.parameters['THETA_1'].init == 0.1


def test_read_model_from_string():
    model = read_model_from_string("""$PROBLEM base model
$INPUT ID DV TIME
$DATA file.csv IGNORE=@

$PRED
Y = THETA(1) + ETA(1) + ERR(1)

$THETA 0.1
$OMEGA 0.01
$SIGMA 1
$ESTIMATION METHOD=1 INTER MAXEVALS=9990 PRINT=2 POSTHOC
""")
    assert model.parameters['THETA_1'].init == 0.1


# NOTE: Will warn on GHA for Windows due to different drives
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_write_model(testdata, load_model_for_test, tmp_path):
    model = load_model_for_test(testdata / 'nonmem' / 'minimal.mod')
    write_model(model, tmp_path / 'run1.mod')
    assert Path(tmp_path / 'run1.mod').is_file()


def test_write_nonmem_model_without_dataset(tmp_path):
    model = convert_model(create_basic_pd_model(), 'nonmem')
    path = tmp_path / 'run1.mod'
    written = write_model(model, path)
    assert path.read_text(encoding='latin-1') == written.code
    assert '$DATA file.csv' in written.code
    assert list(tmp_path.iterdir()) == [path]


def test_generate_model_code(testdata, load_model_for_test):
    model = load_model_for_test(testdata / 'nonmem' / 'minimal.mod')
    model = fix_parameters(model, ['THETA_1'])
    assert get_model_code(model).split('\n')[7] == '$THETA 0.1 FIX'


def test_load_example_model_pheno():
    model = load_example_model("pheno")
    assert len(model.parameters) == 6


def test_load_example_model_moxo():
    model = load_example_model("moxo")
    assert len(model.parameters) == 11


def test_load_example_model_error():
    with pytest.raises(ValueError):
        load_example_model("grekztalb23=")


def test_load_example_dataset_pheno():
    df = load_example_dataset("pheno")
    assert len(df) == 744


def test_load_example_dataset_moxo():
    df = load_example_dataset("moxo")
    assert len(df) == 1148


def test_load_example_dataset_error():
    with pytest.raises(ValueError):
        load_example_model("x")


def test_get_model_covariates_pheno(pheno):
    assert set(get_model_covariates(pheno)) == {
        Expr.symbol('APGR'),
        Expr.symbol('WGT'),
    }


def test_get_model_covariates_minimal(testdata, load_model_for_test):
    minimal = load_model_for_test(testdata / 'nonmem' / 'minimal.mod')
    assert set(get_model_covariates(minimal)) == set()


def test_set_name(pheno):
    model = set_name(pheno, "run1")
    assert model.name == "run1"


def test_set_description(pheno):
    model = set_description(pheno, "run1")
    assert model.description == "run1"


def test_convert_model_nonmem_nlmixr():
    model = load_example_model("pheno")

    run1 = convert_model(model, "nlmixr")
    run2 = convert_model(run1, "nonmem")

    assert model.name == run2.name == run1.name
    assert model.parameters == run1.parameters == run2.parameters
    assert model.statements == run1.statements == run2.statements
    assert isinstance(run1, nlmixrModel)
    assert isinstance(run2, NMModel)


def test_convert_model_base_nonmem():
    base = create_basic_pk_model('iv')

    assert isinstance(base, BaseModel)

    run3 = convert_model(base, 'nonmem')

    assert base.name == run3.name
    # Only checking parameters due to NONMEM parametrizations
    assert base.parameters == run3.parameters
    assert isinstance(run3, NMModel)


def test_remove_unused_parameters_and_rvs(load_model_for_test, pheno_path):
    pheno = load_model_for_test(pheno_path)
    res = parse_modelfit_results(pheno, pheno_path)
    model = remove_unused_parameters_and_rvs(pheno)
    model = create_joint_distribution(model, individual_estimates=res.individual_estimates)
    statements = model.statements
    i = statements.index(statements.find_assignment('CL'))
    model = rename_symbols(model, {"CL": model.parameters[0].symbol})
    model = model.replace(statements=model.statements[0:i] + model.statements[i + 1 :])
    model = remove_unused_parameters_and_rvs(model)
    assert len(model.random_variables['ETA_2'].names) == 1


def test_filter_dataset(load_model_for_test, testdata):
    model = load_model_for_test(testdata / 'nonmem/pheno_pd.mod')
    assert 2 in model.dataset['DVID'].values
    model_filtered = filter_dataset(model, 'DVID == 1')
    assert 2 not in model_filtered.dataset['DVID'].values
    assert model_filtered.datainfo.provenance[-1] == Ignore(BooleanExpr.ne(Expr.symbol('DVID'), 1))
    with pytest.raises(ValueError):
        filter_dataset(model, 'dummy_col == 1')


def test_dvid_column(testdata, load_model_for_test):
    model = load_model_for_test(testdata / 'nonmem' / 'pheno_pd.mod')
    assert model.datainfo.typeix['dvid'][0].name == 'DVID'

    pkpd_model = set_direct_effect(model, 'linear')
    assert "IF (DVID.EQ.1) Y = Y" in pkpd_model.code
    assert "IF (DVID.EQ.2) Y = Y_2" in pkpd_model.code

    # Replace name of DVID column
    dataset2 = model.dataset.rename({'DVID': 'FLAG'}, axis=1)
    model2 = set_dataset(model, dataset2, 'nonmem')
    dvid_col = ColumnInfo.create("FLAG", DataVariable.create("FLAG", type='dvid'))
    datainfo2 = model2.datainfo.set_column(dvid_col)
    model2 = model2.replace(datainfo=datainfo2)
    assert model2.datainfo.typeix['dvid'][0].name == 'FLAG'

    pkpd_model = set_direct_effect(model2, 'linear')
    assert "IF (FLAG.EQ.1) Y = Y" in pkpd_model.code
    assert "IF (FLAG.EQ.2) Y = Y_2" in pkpd_model.code


@pytest.mark.parametrize(
    'funcs, model',
    [
        ([], None),
        ([add_peripheral_compartment, partial(remove_iiv, to_remove='ETA_VC')], None),
        (
            [
                partial(
                    add_covariate_effect,
                    parameter='CL',
                    covariate='WGT',
                    effect='exp',
                    operation='+',
                )
            ],
            None,
        ),
        ([set_instantaneous_absorption, partial(add_peripheral_compartment)], None),
        (
            [
                partial(add_peripheral_compartment),
                partial(split_joint_distribution, rvs=['ETA_CL', 'ETA_VC']),
            ],
            None,
        ),
        ([set_additive_error_model], None),
        ([add_peripheral_compartment], 'model_1'),
        ([partial(remove_iiv, to_remove=['ETA_MAT'])], 'model_2'),
        ([partial(remove_iiv, to_remove='ETA_VC')], 'model_2'),
        ([partial(create_joint_distribution)], 'model_1'),
        ([partial(set_iiv_on_ruv)], 'model_1'),
        ([partial(add_covariate_effect, parameter='CL', covariate='WGT', effect='exp')], 'model_1'),
        (
            [
                partial(add_covariate_effect, parameter='CL', covariate='WGT', effect='exp'),
                partial(add_covariate_effect, parameter='CL', covariate='TIME', effect='exp'),
            ],
            'model_1',
        ),
        # ([set_combined_error_model], 'model_1'), Uncomment when equivalence can be assessed
    ],
)
def test_get_nested_model(testdata, funcs, model):
    model_base = create_basic_pk_model('oral', input=testdata / 'nonmem' / 'pheno_pd.csv')
    model_1 = set_name(model_base, 'model_1')
    model_2 = set_name(model_base, 'model_2')
    for func in funcs:
        model_2 = func(model=model_2)
    nested_model = get_nested_model(model_1, model_2)
    if nested_model:
        assert nested_model.name == model
    else:
        assert nested_model == model
