# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import shutil
from itertools import combinations
from pathlib import Path

import pytest

from pharmpy.basic import BooleanExpr, Expr
from pharmpy.deps import numpy as np
from pharmpy.deps import pandas as pd
from pharmpy.internals.df import reset_index
from pharmpy.internals.fs.cwd import chdir
from pharmpy.model import AddColumn, AddRows, Drop, Ignore, ReadDataset
from pharmpy.modeling import (
    add_admid,
    add_cmt,
    add_effect_compartment,
    add_time_after_dose,
    add_time_of_last_dose,
    bin_observations,
    binarize_dataset,
    calculate_summary_statistic,
    check_dataset,
    convert_model,
    create_basic_pk_model,
    deidentify_data,
    drop_columns,
    drop_dropped_columns,
    expand_additional_doses,
    filter_dataset,
    get_cmt,
    get_column_name,
    get_concentration_parameters_from_data,
    get_covariate_baselines,
    get_doseid,
    get_doses,
    get_evid,
    get_ids,
    get_mdv,
    get_number_of_individuals,
    get_number_of_observations,
    get_number_of_observations_per_individual,
    get_observations,
    infer_datatypes,
    is_binary,
    list_time_varying_covariates,
    load_dataset,
    read_datainfo,
    read_dataset,
    remove_loq_data,
    remove_unused_columns,
    reset_dataset,
    set_covariates,
    set_dataset,
    set_dvid,
    set_lloq_data,
    set_reference_values,
    translate_nmtran_time,
    undrop_columns,
    unload_dataset,
    write_datainfo,
)
from pharmpy.modeling.data import get_observations_and_exclusion_criteria
from pharmpy.modeling.datainfo import create_datainfo


def test_read_dataset(load_model_for_test, testdata):
    model = load_model_for_test(testdata / 'nonmem' / 'pheno_real.mod')
    dataset_path = testdata / 'nonmem' / 'pheno.dta'
    df_nonmem = read_dataset(dataset_path, format='nonmem')
    assert df_nonmem.equals(model.dataset)
    df_csv = read_dataset(dataset_path, format=None)
    assert df_csv.astype(df_nonmem.dtypes).equals(df_nonmem)

    with pytest.raises(ValueError):
        read_dataset(dataset_path, 'x')

    with pytest.raises(FileNotFoundError):
        read_dataset('x')


def test_get_ids(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    assert get_ids(model) == list(range(1, 60))


def test_get_doseid(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    doseid = get_doseid(model)
    assert len(doseid) == 744
    assert doseid[1] == 1
    assert doseid[744] == 13

    # Same timepoint for dose and observation
    df = model.dataset.copy()
    df.loc[743, 'TIME'] = df.loc[744, 'TIME']
    model = model.replace(dataset=df)
    doseid = get_doseid(model)
    assert len(doseid) == 744
    assert doseid[744] == 12
    assert doseid[743] == 13


def test_get_number_of_individuals(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    assert get_number_of_individuals(model) == 59


def test_get_observations(load_example_model_for_test, testdata):
    model = load_example_model_for_test('pheno')
    ser = get_observations(model)
    assert ser.loc[2, 2.0] == 9.7
    assert ser.loc[3, 83.5] == 23.8
    assert len(ser) == 155
    s2 = get_observations(model, keep_index=True)
    assert s2.loc[2] == 17.3
    assert s2.loc[12] == 31.0
    path = testdata / 'nonmem' / 'models' / 'pheno_dvid.csv'
    model = set_dataset(model, path, format='nonmem')
    model = add_effect_compartment(model, 'linear')
    ser1 = get_observations(model, keep_index=True, dv=1)
    ser2 = get_observations(model, keep_index=True, dv=2)
    assert len(ser1.index) != len(ser2.index)
    ser3 = get_observations(model, keep_index=True, dv=None)
    assert len(ser3.index) == len(ser1.index) + len(ser2.index)
    assert set(ser3.index) == set(ser1.index) | set(ser2.index)


def test_get_observations_and_ignores(load_example_model_for_test, testdata):
    model = load_example_model_for_test('pheno')
    _, ignore = get_observations_and_exclusion_criteria(model)
    amt_expr = BooleanExpr.ne(Expr.symbol('AMT'), 0)
    assert ignore == Ignore.create(amt_expr)
    path = testdata / 'nonmem' / 'models' / 'pheno_dvid.csv'
    model = set_dataset(model, path, format='nonmem')
    model = add_effect_compartment(model, 'linear')
    _, ignore = get_observations_and_exclusion_criteria(model, dv=1)
    dvid_symb = Expr.symbol('DVID')
    assert ignore == Ignore.create(BooleanExpr.ne(dvid_symb, 1) & amt_expr)
    _, ignore = get_observations_and_exclusion_criteria(model, dv=2)
    assert ignore == Ignore.create(BooleanExpr.ne(dvid_symb, 2) & amt_expr)
    _, ignore = get_observations_and_exclusion_criteria(model, dv=None)
    assert ignore == Ignore.create(amt_expr)


def test_number_of_observations(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    assert get_number_of_observations(model) == 155
    assert list(get_number_of_observations_per_individual(model)) == [
        2,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        4,
        3,
        1,
        3,
        2,
        4,
        2,
        3,
        3,
        4,
        3,
        3,
        3,
        2,
        3,
        3,
        6,
        2,
        2,
        1,
        1,
        2,
        1,
        3,
        2,
        2,
        2,
        3,
        2,
        4,
        3,
        2,
        3,
        2,
        1,
        3,
        3,
        1,
        1,
        5,
        3,
        4,
        3,
        3,
        2,
        4,
        1,
        1,
        2,
        3,
        3,
    ]


def test_covariate_baselines(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    covs = model.datainfo[['WGT', 'APGR']].set_types('covariate')
    model = model.replace(datainfo=model.datainfo[0:3] + covs + model.datainfo[5:])
    df = get_covariate_baselines(model)
    assert len(df) == 59
    assert list(df.columns) == ['WGT', 'APGR']
    assert df.index.name == 'ID'
    assert df['WGT'].loc[2] == 1.5
    assert df['APGR'].loc[11] == 7.0


def test_doses(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    ser = get_doses(model)
    assert len(ser) == 589
    assert ser.loc[1, 0.0] == 25.0


def test_timevarying_covariates(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    a = list_time_varying_covariates(model)
    assert a == []


def test_get_mdv(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    mdv = get_mdv(model)
    label_test = model.datainfo.typeix['dose'][0].name
    data_test = model.dataset[label_test].astype('float64').squeeze()
    mdv_test = data_test.where(data_test == 0, other=1).astype('int32')
    result = mdv.equals(other=mdv_test)
    assert result is True


def test_get_evid(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    evid = get_evid(model)
    assert evid.sum() == 589


def test_add_admid(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    assert 'ADMID' not in model.dataset.columns
    with pytest.raises(IndexError):
        model.datainfo.typeix['admid']
    model = add_admid(model)
    assert 'ADMID' in model.dataset.columns
    assert model.datainfo.typeix['admid']
    assert model.datainfo.provenance[-1] == AddColumn.create('ADMID')


def test_get_cmt(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    cmt = get_cmt(model)
    assert cmt.sum() == 589


def test_add_cmt(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    assert 'CMT' not in model.dataset.columns
    with pytest.raises(IndexError):
        model.datainfo.typeix['compartment']
    model = add_cmt(model)
    assert 'CMT' in model.dataset.columns
    assert model.datainfo.typeix['compartment']
    assert model.datainfo.provenance[-1] == AddColumn.create('CMT')


def test_add_time_after_dose(load_model_for_test, load_example_model_for_test, testdata):
    m = load_example_model_for_test("pheno")
    m = add_time_after_dose(m)
    tad = m.dataset['TAD']

    assert tad[1] == 0.0
    assert tad[2] == 2.0
    assert tad[744] == 2.0
    assert m.datainfo.provenance[-1] == AddColumn.create('TAD')

    m = load_model_for_test(testdata / 'nonmem' / 'models' / 'pef.mod')
    m = add_time_after_dose(m)
    tad = list(m.dataset['TAD'].iloc[0:21])
    assert tad == [
        0.0,
        0.0,
        0.0,
        1.5,
        3.0,
        10.719999999999999,
        0.0,
        0.0,
        0.0,
        1.4500000000000028,
        3.0,
        10.980000000000004,
        0.0,
        0.0,
        2.25,
        3.770000000000003,
        12.0,
        0.0,
        0.0,
        1.4700000000000273,
        2.9700000000000273,
    ]
    assert m.dataset.loc[103, 'TAD'] == 0.0
    assert m.dataset.loc[104, 'TAD'] == pytest.approx(1.17)
    assert m.datainfo.provenance[-1] == AddColumn.create('TAD')

    m = load_model_for_test(testdata / 'nonmem' / 'models' / 'mox1.mod')
    m = add_time_after_dose(m)
    tad = list(m.dataset['TAD'].iloc[0:16])
    assert tad == [0.0, 1.0, 1.5, 2.0, 4.0, 6.0, 8.0, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 4.0, 6.0, 8.0]
    assert m.datainfo.provenance[-1] == AddColumn.create('TAD')


def test_add_time_of_last_dose(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    model = add_time_of_last_dose(model)
    a = model.statements[0]
    assert a.symbol.name == 'TDOSE'
    assert a.expression.is_function


def test_get_concentration_parameters_from_data(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    df = get_concentration_parameters_from_data(model)
    assert df['Cmax'].loc[1, 1] == 17.3


def test_drop_columns(load_example_model_for_test):
    m = load_example_model_for_test('pheno')
    m = drop_columns(m, "APGR")
    correct = ('ID', 'TIME', 'AMT', 'WGT', 'DV', 'FA1', 'FA2')
    assert m.datainfo.names == correct
    assert tuple(m.dataset.columns) == correct
    assert m.datainfo.provenance[-1] == Drop.create('APGR')
    assert len(m.datainfo.provenance) == 2
    m = drop_columns(m, ['DV', 'ID'])  # DV still in because NONMEM model
    assert m.datainfo.names == ('TIME', 'AMT', 'WGT', 'FA1', 'FA2', 'DV')
    assert list(m.dataset.columns) == ['TIME', 'AMT', 'WGT', 'FA1', 'FA2', 'DV']
    assert all(Drop.create(col) in m.datainfo.provenance for col in ['ID', 'APGR', 'DV'])
    assert AddColumn.create('DV') in m.datainfo.provenance
    assert len(m.datainfo.provenance) == 5
    m = drop_columns(m, ['TIME'], mark=True)
    assert m.datainfo['TIME'].drop
    assert list(m.dataset.columns) == ['TIME', 'AMT', 'WGT', 'FA1', 'FA2', 'DV']
    assert Drop.create('TIME') not in m.datainfo.provenance
    assert len(m.datainfo.provenance) == 5


def test_drop_dropped_columns(load_example_model_for_test):
    m = load_example_model_for_test('pheno')
    m = drop_dropped_columns(m)
    correct = ['ID', 'TIME', 'AMT', 'WGT', 'APGR', 'DV', 'FA1', 'FA2']
    assert list(m.dataset.columns) == correct
    assert not any(isinstance(op, Drop) for op in m.datainfo.provenance)
    assert len(m.datainfo.provenance) == 1
    m = drop_columns(m, ['ID', 'TIME', 'AMT'], mark=True)
    m = drop_dropped_columns(m)
    assert list(m.dataset.columns) == ['WGT', 'APGR', 'DV', 'FA1', 'FA2']
    assert all(Drop.create(col) in m.datainfo.provenance for col in ['ID', 'AMT', 'TIME'])
    assert len(m.datainfo.provenance) == 4


def test_undrop_columns(load_example_model_for_test):
    m = load_example_model_for_test('pheno')
    m = drop_columns(m, ["APGR", "WGT"], mark=True)
    assert not any(isinstance(op, Drop) for op in m.datainfo.provenance)
    assert len(m.datainfo.provenance) == 1
    m = undrop_columns(m, "WGT")
    assert not m.datainfo["WGT"].drop
    assert m.datainfo["APGR"].drop
    assert not any(isinstance(op, Drop) for op in m.datainfo.provenance)
    assert len(m.datainfo.provenance) == 1


def test_remove_loq_data(load_example_model_for_test):
    m = load_example_model_for_test('pheno')
    m2 = remove_loq_data(m, lloq=10, uloq=40)
    assert len(m2.dataset) == 736
    assert len(m2.datainfo.provenance) == 3

    df = m.dataset.copy()
    df['LQ'] = [1, 1] + [0] * 742
    m3 = m.replace(dataset=df)
    m3 = remove_loq_data(m3, alq="LQ")
    assert len(m3.dataset) == 743
    assert len(m3.datainfo.provenance) == 2

    m4 = remove_loq_data(m3, blq="LQ")
    assert len(m4.dataset) == 743
    assert len(m4.datainfo.provenance) == 2

    df['LLOQ'] = 10
    m5 = m.replace(dataset=df)
    m5 = remove_loq_data(m5, lloq="LLOQ")
    assert len(m5.dataset) == 742
    assert len(m5.datainfo.provenance) == 2


@pytest.mark.usefixtures('load_example_model_for_test')
@pytest.mark.parametrize(
    'd,expected,keep',
    [
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 0, 0, 1, 1, 0, 0],
                'BLQ': [0, 0, 1, 1, 0, 0, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 4, 5],
            0,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 0, 0, 1, 1, 0, 0],
                'BLQ': [1, 1, 1, 1, 1, 1, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 4, 5],
            0,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 1, 1, 1, 1, 1, 1],
                'BLQ': [1, 1, 1, 1, 1, 1, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 2, 3, 4, 5, 6, 7],
            0,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 0, 0, 1, 1, 0, 0],
                'BLQ': [0, 0, 1, 1, 0, 0, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 2, 4, 5, 6],
            1,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 0, 0, 1, 1, 0, 0],
                'BLQ': [0, 0, 1, 1, 0, 0, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 2, 3, 4, 5, 6, 7],
            2,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [0, 0, 0, 0, 0, 0, 0, 0],
                'BLQ': [1, 0, 0, 0, 1, 1, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 2, 3, 4],
            1,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [0, 0, 0, 0, 0, 0, 0, 0],
                'BLQ': [1, 1, 0, 0, 1, 1, 0, 0],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 2, 3, 4, 6, 7],
            1,
        ),
    ],
)
def test_remove_blq(load_example_model_for_test, d, expected, keep):
    m = load_example_model_for_test('pheno')
    df = pd.DataFrame(d)
    m = m.replace(dataset=df, datainfo=create_datainfo(df))
    new = remove_loq_data(m, blq='BLQ', keep=keep)
    assert list(new.dataset['DV']) == expected


@pytest.mark.usefixtures('load_example_model_for_test')
@pytest.mark.parametrize(
    'd,expected,value,prov_changed',
    [
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 0, 0, 1, 1, 0, 0],
                'BLQ': [0, 0, 1, 1, 0, 0, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 0, 0, 4, 5, 0, 0],
            0,
            True,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 0, 0, 1, 1, 0, 0],
                'BLQ': [1, 1, 1, 1, 1, 1, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 1, 1, 4, 5, 1, 1],
            1,
            True,
        ),
        (
            {
                'ID': [1, 1, 1, 1, 2, 2, 2, 2],
                'MDV': [1, 1, 1, 1, 1, 1, 1, 1],
                'BLQ': [1, 1, 1, 1, 1, 1, 1, 1],
                'DV': [0, 1, 2, 3, 4, 5, 6, 7],
            },
            [0, 1, 2, 3, 4, 5, 6, 7],
            0,
            False,
        ),
    ],
)
def test_set_lloq_value(load_example_model_for_test, d, expected, value, prov_changed):
    m = load_example_model_for_test('pheno')
    df = pd.DataFrame(d)
    m = m.replace(dataset=df, datainfo=create_datainfo(df))
    new = set_lloq_data(m, value, blq='BLQ')
    assert list(new.dataset['DV']) == expected
    if prov_changed:
        assert len(new.datainfo.provenance) == 2
    else:
        assert len(new.datainfo.provenance) == 0


def test_check_dataset(load_example_model_for_test):
    m = load_example_model_for_test('pheno')
    check_dataset(m)

    df = check_dataset(m, verbose=True, dataframe=True)
    assert df is not None
    assert df['result'].iloc[0] == 'OK'

    df = m.dataset.copy()
    df.loc[743, 'WGT'] = -1
    m = m.replace(dataset=df)
    df = check_dataset(m, verbose=True, dataframe=True)
    assert df is not None
    # FIXME: Fails with new DataVariable system
    # assert df[df['code'] == 'A3']['result'].iloc[0] == 'FAIL'


def test_nmtran_time(load_example_model_for_test):
    m = load_example_model_for_test("pheno_linear")
    translate_nmtran_time(m)

    m_nodata = m.replace(dataset=None)
    m2 = translate_nmtran_time(m_nodata)
    assert m2.dataset is None


@pytest.mark.parametrize(
    'column,dates',
    [
        ('DATE', ['07/31/2026', '08/01/2026']),
        ('DAT1', ['31/07/2026', '01/08/2026']),
        ('DAT2', ['2026/07/31', '2026/08/01']),
        ('DAT3', ['2026/31/07', '2026/01/08']),
    ],
)
def test_infer_nmtran_date_across_midnight(column, dates):
    df = pd.DataFrame({'ID': [1, 1], 'TIME': ['23:30', '00:30'], column: dates, 'DV': [1, 2]})
    model = set_dataset(create_basic_pk_model('iv'), df, annotate_using='infer')
    assert model.datainfo[column].datatype == 'nmtran-date'
    translated = translate_nmtran_time(model)
    assert translated.dataset['TIME'].tolist() == [0, 1]


def test_nmtran_time_with_seconds(load_example_model_for_test):
    model = load_example_model_for_test('pheno')
    df = model.dataset.iloc[:3].copy()
    df['TIME'] = ['08:00:00', '08:00:30', '09:15']
    di = model.datainfo
    di = di.set_column(di['TIME'].replace(datatype='nmtran-time'))
    model = model.replace(dataset=df, datainfo=di)

    translated = translate_nmtran_time(model)
    assert translated.dataset['TIME'].tolist() == pytest.approx([0, 30 / 3600, 1.25])


def test_expand_additional_doses(load_model_for_test, testdata):
    model = load_model_for_test(testdata / 'nonmem' / 'models' / 'pef.mod')
    model = expand_additional_doses(model)
    df = model.dataset
    assert len(df) == 1494
    assert len(df.columns) == 5
    assert df.loc[1, 'AMT'] == 400.0
    assert df.loc[2, 'AMT'] == 400.0
    assert df.loc[3, 'AMT'] == 400.0
    assert df.loc[4, 'AMT'] == 400.0
    assert df.loc[5, 'AMT'] == 200.0
    assert df.loc[1, 'TIME'] == 0.0
    assert df.loc[2, 'TIME'] == 12.0
    assert df.loc[3, 'TIME'] == 24.0
    assert df.loc[4, 'TIME'] == 36.0
    assert df.loc[5, 'TIME'] == 48.0
    assert isinstance(model.datainfo.provenance[-1], AddRows)
    assert len(model.datainfo.provenance) == 2

    model = load_model_for_test(testdata / 'nonmem' / 'models' / 'pef.mod')
    model = expand_additional_doses(model, flag=True)
    df = model.dataset
    assert len(df) == 1494
    assert len(df.columns) == 8
    assert not df.loc[1, 'EXPANDED']
    assert df.loc[2, 'EXPANDED']
    assert df.loc[3, 'EXPANDED']
    assert df.loc[4, 'EXPANDED']
    assert not df.loc[5, 'EXPANDED']
    assert isinstance(model.datainfo.provenance[-1], AddColumn)
    assert len(model.datainfo.provenance) == 3


def test_deidentify_data():
    example = pd.DataFrame(
        {'ID': [1, 1, 2, 2], 'DATE': ["2012-05-25", "2013-04-02", "2011-12-23", "2005-02-28"]}
    )
    df = deidentify_data(example, date_columns=['DATE'])
    correct = pd.to_datetime(
        pd.Series(["1908-05-25", "1909-04-02", "1907-12-23", "1901-02-28"], name='DATE')
    )
    correct = reset_index(correct)
    pd.testing.assert_series_equal(df['DATE'], correct)

    example = pd.DataFrame(
        {
            'ID': [1, 1, 2, 2],
            'DATE': ["2012-05-25", "2013-04-02", "2011-12-23", "2005-02-28"],
            'BIRTH': ["1980-07-07", "1980-07-07", "1956-10-12", "1956-10-12"],
        }
    )
    df = deidentify_data(example, date_columns=['DATE', 'BIRTH'])
    correct_date = reset_index(
        pd.to_datetime(
            pd.Series(["1960-05-25", "1961-04-02", "1959-12-23", "1953-02-28"], name='DATE')
        )
    )
    correct_birth = reset_index(
        pd.to_datetime(
            pd.Series(["1928-07-07", "1928-07-07", "1904-10-12", "1904-10-12"], name='BIRTH')
        )
    )
    pd.testing.assert_series_equal(df['DATE'], correct_date)
    pd.testing.assert_series_equal(df['BIRTH'], correct_birth)


def test_set_dvid(load_example_model_for_test):
    m = load_example_model_for_test('pheno')
    m = set_dvid(m, 'FA1')
    col = m.datainfo['FA1']
    assert col.type == 'dvid'
    assert col.variable.scale == 'nominal'
    assert col.variable.properties['categories'] == (0, 1)
    assert Drop.create('FA1') in m.datainfo.provenance
    assert AddColumn.create('FA1') in m.datainfo.provenance
    assert len(m.datainfo.provenance) == 3
    m = set_dvid(m, 'FA1')
    assert m.datainfo['FA1'].type == 'dvid'
    assert len(m.datainfo.provenance) == 3
    m = set_dvid(m, 'FA2')
    assert m.datainfo['FA1'].type == 'unknown'
    assert m.datainfo['FA2'].type == 'dvid'
    assert len(m.datainfo.provenance) == 5
    with pytest.raises(ValueError):
        set_dvid(m, 'WGT')


def test_set_reference_values(load_example_model_for_test):
    m = load_example_model_for_test('pheno')
    m2 = set_reference_values(m, {'WGT': 0.5, 'AMT': 4})
    df = m2.dataset
    assert list(df['WGT'].unique()) == [0.5]
    assert df['AMT'][1] == 4.0
    assert df['AMT'][2] == 0.0
    prov = m2.datainfo.provenance
    assert all(Drop.create(col) in prov for col in ['WGT', 'AMT'])
    assert all(AddColumn.create(col) in prov for col in ['WGT', 'AMT'])
    assert len(prov) == 5


def test_unload_dataset(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    assert model.dataset is not None
    model = unload_dataset(model)
    assert model.dataset is None


def test_load_dataset(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    model = unload_dataset(model)
    assert model.dataset is None
    assert len(model.datainfo.provenance) == 0
    model = load_dataset(model)
    assert model.dataset is not None
    assert len(model.datainfo.provenance) == 1


def test_set_dataset(load_example_model_for_test, testdata):
    model = load_example_model_for_test("pheno")
    mox_path = testdata / 'nonmem' / 'models' / 'mox_simulated_normal.csv'
    pheno_path = testdata / 'nonmem' / 'pheno.dta'

    assert model.datainfo.path.name == 'pheno.dta'
    model = set_dataset(model, path_or_df=mox_path, format=None, annotate_using='skip')
    assert 'mox_simulated_normal.csv' in model.code
    assert model.dataset is not None
    assert all(col_type == 'unknown' for col_type in model.datainfo.types)
    assert len(model.datainfo.provenance) == 1

    model = set_dataset(model, path_or_df=mox_path, format='nonmem', annotate_using='infer')
    assert 'id' in model.datainfo.types
    assert len(model.datainfo.provenance) == 1

    model = load_example_model_for_test("pheno")
    assert model.datainfo.path.name == 'pheno.dta'
    dataset = pd.read_csv(pheno_path, sep='\\s+')

    model = set_dataset(model, path_or_df=dataset, format=None, annotate_using='skip')
    assert model.datainfo.path is None
    assert model.dataset is not None
    assert all(col_type == 'unknown' for col_type in model.datainfo.types)
    assert len(model.datainfo.provenance) == 0

    model = load_example_model_for_test("pheno")
    model = set_dataset(model, path_or_df=dataset, format=None, annotate_using='infer')
    assert model.datainfo.path is None
    assert model.dataset is not None
    assert 'id' in model.datainfo.types
    assert len(model.datainfo.provenance) == 0

    model = load_example_model_for_test("pheno")
    pheno_filtered_path = testdata / 'nonmem' / 'pheno_no_obs_1stID.dta'
    model = set_dataset(model, path_or_df=pheno_filtered_path, format='nonmem')
    assert len(model.datainfo.provenance) == 2

    with pytest.deprecated_call():
        set_dataset(model, pheno_filtered_path, datatype='nonmem')


@pytest.mark.parametrize(
    'dataset, format, covariate',
    [
        (
            'nonmem/models/mox_simulated_normal.csv',
            None,
            'WT',
        ),
        (
            'nonmem/pheno.dta',
            'nonmem',
            'WGT',
        ),
    ],
)
def test_set_dataset_from_path(testdata, tmp_path, dataset, format, covariate):
    model_start = create_basic_pk_model('iv')
    model_start = convert_model(model_start, 'nonmem')
    dataset_path = testdata / dataset
    model = set_dataset(model_start, path_or_df=dataset_path, format=format, annotate_using='skip')
    assert model.datainfo.path == dataset_path
    assert all(col_type == 'unknown' for col_type in model.datainfo.types)

    model = set_dataset(model_start, path_or_df=dataset_path, format=format, annotate_using='infer')
    assert model.datainfo.path == dataset_path
    assert model.datainfo.typeix['dv'][0].name == 'DV'
    assert model.datainfo[covariate].type == 'unknown'

    model = set_dataset(model_start, path_or_df=dataset_path, format=format, annotate_using=None)
    assert model.datainfo.path == dataset_path
    assert model.datainfo.typeix['dv'][0].name == 'DV'
    assert len(model.datainfo.typeix['covariate']) > 0
    assert model.datainfo[covariate].type == 'covariate'

    with chdir(tmp_path):
        shutil.copy2(dataset_path, 'data.csv')
        model = set_dataset(model_start, path_or_df='data.csv', format=format, annotate_using=None)
        assert model.datainfo.path == tmp_path / 'data.csv'
        assert model.datainfo.typeix['dv'][0].name == 'DV'
        assert model.datainfo[covariate].type == 'unknown'


def test_set_dataset_from_df(load_model_for_test, testdata, tmp_path):
    model_start = create_basic_pk_model('iv')
    model_start = convert_model(model_start, 'nonmem')
    d = {
        'ID': [1, 1, 2, 2, 3, 3],
        'TIME': [0.0, 1.0] * 3,
        'AMT': [5.0, 0.0] * 3,
        'X': [1, 3, 2, 2, 1, 3],
        'DV': [1.1, 3.1, 2.5, 2.7, 2.1, 6.0],
    }
    df = pd.DataFrame(d)

    model = set_dataset(model_start, path_or_df=df, format=None, annotate_using='skip')
    assert model.datainfo.path is None
    assert all(col_type == 'unknown' for col_type in model.datainfo.types)

    model = set_dataset(model_start, path_or_df=df, format=None, annotate_using='infer')
    assert model.datainfo.path is None
    assert model.datainfo.typeix['dv'][0].name == 'DV'
    assert model.datainfo['X'].type == 'unknown'

    model = set_dataset(model_start, path_or_df=df, format=None, annotate_using=None)
    assert model.datainfo.path is None
    assert model.datainfo.typeix['dv'][0].name == 'DV'
    assert model.datainfo['X'].type == 'unknown'


def test_set_dataset_after_filtering(load_model_for_test, testdata):
    model = load_model_for_test(testdata / 'nonmem' / 'pheno_pd.mod')
    model = set_covariates(model, ['WGT'])
    model_filtered = filter_dataset(model, 'DVID == 1')
    model = set_dataset(model, model_filtered.dataset, annotate_using=None)
    assert model.datainfo.path is None
    assert model_filtered.datainfo == model.datainfo


def test_set_dataset_from_basic(load_example_model_for_test, testdata):
    model = create_basic_pk_model('iv')
    model = convert_model(model, 'nonmem')
    model = set_dataset(model, testdata / 'nonmem' / 'pheno.dta', format="nonmem")
    assert model.datainfo.path == testdata / 'nonmem' / 'pheno.dta'
    rel_path = Path('tests/testdata/nonmem/pheno.dta')
    assert str(rel_path) in model.code


def test_set_dataset_reset_ignore(load_example_model_for_test, testdata):
    model = load_example_model_for_test("pheno")
    pheno_path = model.datainfo.path
    model = filter_dataset(model, 'ID != 1')
    assert model.datainfo.path.name == 'pheno.dta'
    assert model.datainfo.provenance[-1] == Ignore.create('ID == 1')
    model = set_dataset(model, path_or_df=pheno_path, format='nonmem')
    assert model.datainfo.provenance[-1] == ReadDataset.create(pheno_path)


def test_bin_observations(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    ser, bin_edges = bin_observations(model, method="equal_width", nbins=10)
    assert ser.iloc[0] == 0
    assert ser[268] == 9
    assert ser.iloc[153] == 1
    assert len(ser) == 155
    assert bin_edges[0] == 0
    assert bin_edges[1] == 39.88
    assert bin_edges[-1] == 389.8
    ser, bin_edges = bin_observations(model, method="equal_number", nbins=8)
    assert bin_edges[0] == 0
    assert bin_edges[1] == 1.8
    assert bin_edges[2] == 5.5


def test_infer_datatypes(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    m2 = infer_datatypes(model, columns=("APGR",))
    assert m2.datainfo['APGR'].datatype == 'int32'
    assert m2.datainfo['FA1'].datatype == 'float64'
    assert m2.dataset['APGR'].dtype == np.int32
    assert m2.dataset['FA1'].dtype == np.float64
    assert Drop.create('APGR') in m2.datainfo.provenance
    assert AddColumn.create('APGR') in m2.datainfo.provenance
    assert len(m2.datainfo.provenance) == 3

    m2 = infer_datatypes(model)
    assert m2.datainfo['APGR'].datatype == 'int32'
    assert m2.datainfo['FA1'].datatype == 'int32'
    assert m2.datainfo['FA2'].datatype == 'int32'
    assert m2.dataset['APGR'].dtype == np.int32
    assert m2.dataset['FA1'].dtype == np.int32
    assert m2.dataset['FA2'].dtype == np.int32
    assert Drop.create('FA1') in m2.datainfo.provenance
    assert AddColumn.create('FA1') in m2.datainfo.provenance
    assert Drop.create('FA2') in m2.datainfo.provenance
    assert AddColumn.create('FA2') in m2.datainfo.provenance
    assert len(m2.datainfo.provenance) == 7


def _setup_binarize_test():
    d = {
        'ID': [1, 1, 2, 2, 3, 3],
        'TIME': [0.0, 1.0] * 3,
        'AMT': [5.0, 0.0] * 3,
        'X': [1.0, 3.0, 2.0, 2.0, 1.0, 3.0],
        'Z': ['cat1', 'cat2', 'cat1', 'cat2', 'cat1', 'cat2'],
        'DV': [1.1, 3.1, 2.5, 2.7, 2.1, 6.0],
    }
    dataset = pd.DataFrame(d)
    model = create_basic_pk_model('iv')
    model = set_dataset(model, dataset, format='nonmem')
    return model


def test_binarize_dataset():
    model = _setup_binarize_test()
    model = binarize_dataset(model, columns=['X'], keep=False, all_levels=False)
    df = model.dataset
    new_cols = {'X_1', 'X_2'}
    assert new_cols <= set(df.columns.values)
    assert 'X' not in df.columns
    assert df['X_1'].tolist() == [1, 0, 0, 0, 1, 0]
    assert all(df[col1].equals(df[col2]) is False for col1, col2 in combinations(new_cols, 2))

    di = model.datainfo
    assert all(di[col].variable.is_categorical() for col in new_cols)
    assert all(di[col].type == 'covariate' for col in new_cols)
    assert all(AddColumn.create(col) in di.provenance for col in new_cols)
    assert Drop.create('X') in di.provenance


@pytest.mark.parametrize('keep', [True, False])
def test_binarize_dataset_keep(keep):
    model = _setup_binarize_test()
    model = binarize_dataset(model, columns=['X'], keep=keep, all_levels=False)
    df = model.dataset
    new_cols = {'X_1', 'X_2'}
    assert ('X' in df.columns) == keep
    assert new_cols <= set(df.columns.values)

    di = model.datainfo
    assert all(AddColumn.create(col) in di.provenance for col in new_cols)
    expected_no_of_drop = 1 if keep else 2
    assert list(di.provenance).count(Drop.create('X')) == expected_no_of_drop


@pytest.mark.parametrize('all_levels', [True, False])
def test_binarize_dataset_all_levels(all_levels):
    model = _setup_binarize_test()
    model = binarize_dataset(model, columns=['X'], keep=False, all_levels=all_levels)
    df = model.dataset
    new_cols = {'X_1', 'X_2', 'X_3'} if all_levels else {'X_1', 'X_2'}
    assert new_cols <= set(df.columns.values)

    di = model.datainfo
    assert all(di[col].variable.is_categorical() for col in new_cols)
    assert all(di[col].type == 'covariate' for col in new_cols)
    assert all(AddColumn.create(col) in di.provenance for col in new_cols)


def test_binarize_dataset_multiple_columns():
    model = _setup_binarize_test()
    model = binarize_dataset(model, columns=['X', 'Z'], keep=False, all_levels=False)
    df = model.dataset
    new_cols = {'X_1', 'X_2', 'Z_cat1'}
    assert new_cols <= set(df.columns.values)

    di = model.datainfo
    assert all(di[col].variable.is_categorical() for col in new_cols)
    assert all(di[col].type == 'covariate' for col in new_cols)
    assert all(AddColumn.create(col) in di.provenance for col in new_cols)


def test_binarize_dataset_annotated():
    model = _setup_binarize_test()
    ci = model.datainfo['X']
    var = ci.variable.replace(type='covariate', scale='ordinal', count=False)
    ci = ci.replace(variable_mapping=var)
    di = model.datainfo.set_column(ci)
    model = model.replace(datainfo=di)
    model = binarize_dataset(model, columns=None, keep=False, all_levels=False)
    df = model.dataset
    new_cols = {'X_1', 'X_2'}
    assert new_cols <= set(df.columns.values)

    di = model.datainfo
    assert all(di[col].variable.is_categorical() for col in new_cols)
    assert all(di[col].type == 'covariate' for col in new_cols)
    assert all(AddColumn.create(col) in di.provenance for col in new_cols)


def test_binarize_dataset_raises():
    d = {
        'ID': [1, 1, 2, 2, 3, 3],
        'TIME': [0.0, 1.0] * 3,
        'AMT': [5.0, 0.0] * 3,
        'X': [1, 3, 2, 2, 1, 3],
        'DV': [1.1, 3.1, 2.5, 2.7, 2.1, 6.0],
    }
    dataset = pd.DataFrame(d)
    model = create_basic_pk_model('iv')
    model = set_dataset(model, dataset, format='nonmem')

    with pytest.raises(ValueError):
        binarize_dataset(model, columns=None)


def test_get_column_name(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    di = model.datainfo
    assert "AMT" == get_column_name(model, "dose")
    assert "ID" == get_column_name(model, "id")
    assert None is get_column_name(model, "blq")
    model = set_covariates(model, ["FA1", "FA2"])
    with pytest.raises(IndexError):
        get_column_name(model, "covariate")

    di = set_covariates(di, ("FA1", "FA2"))
    assert di == model.datainfo


def test_remove_unused_columns(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    model = remove_unused_columns(model)
    assert model.datainfo.names == ('ID', 'TIME', 'AMT', 'WGT', 'APGR', 'DV')
    assert all(Drop.create(col) in model.datainfo.provenance for col in ['FA1', 'FA2'])
    assert len(model.datainfo.provenance) == 3


@pytest.mark.parametrize(
    "stat,expr,default,correct",
    [
        ("mean", "WGT", None, 1.4903225806451612),
        ("median", "WGT", None, 1.3),
        ("max", "APGR", None, 10.0),
        ("min", "APGR", None, 1.0),
        ("median", "WGT*2", None, 2.6),
        ("median", "TVCL", None, 0.006100991),
        ("median", "NOAVAIL", 2.0, 2.0),
    ],
)
def test_calculate_summary_statistic(load_example_model_for_test, stat, expr, default, correct):
    model = load_example_model_for_test("pheno")
    res = calculate_summary_statistic(model, stat, expr, default)
    assert res == correct


@pytest.mark.parametrize(
    "expr,correct",
    [
        ("WGT", False),
        ("2*WGT", False),
        ("FA1", True),
        ("2*FA1", False),
        ("A_CENTRAL(t)", False),
        ("TVCL", False),
        ("F", False),
    ],
)
def test_is_binary(load_example_model_for_test, expr, correct):
    model = load_example_model_for_test("pheno")
    res = is_binary(model, expr)
    assert res is correct


def test_reset_dataset(load_example_model_for_test):
    model = load_example_model_for_test("pheno")
    assert isinstance(model.datainfo.provenance[-1], ReadDataset)
    model = reset_dataset(model)
    assert len(model.datainfo.provenance) == 0


def test_read_datainfo(testdata):
    path = Path(testdata / 'nonmem/models/mox_simulated_normal.datainfo')
    di = read_datainfo(path)
    assert di['SEX'].datatype == 'int32'
    path = Path(testdata / 'nonmem/models/nosuchfile.datainfo')
    with pytest.raises(FileNotFoundError):
        read_datainfo(path)


def test_write_datainfo(load_example_model_for_test, tmp_path):
    model = load_example_model_for_test("pheno")
    path = tmp_path / "mydata.datainfo"
    write_datainfo(model.datainfo, path=path)
    di = read_datainfo(path)
    assert di == model.datainfo
    with pytest.raises(FileExistsError):
        write_datainfo(model.datainfo, path=path)
