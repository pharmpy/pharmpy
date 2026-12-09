# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

# The NONMEM Model class
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from pharmpy.basic import Expr
from pharmpy.deps import pandas as pd
from pharmpy.internals.fs.path import path_absolute, path_relative_to
from pharmpy.internals.immutable import frozenmapping
from pharmpy.model import (
    AddColumn,
    AddRows,
    Assignment,
    DataInfo,
    Distribution,
    EstimationStep,
    ExecutionSteps,
    Ignore,
    NormalDistribution,
    Parameter,
    Parameters,
    RandomVariables,
    ReadDataset,
    Statements,
)
from pharmpy.model import Model as BaseModel
from pharmpy.model.model import ModelInternals, update_datainfo
from pharmpy.modeling.write_dataset import write_dataset

from .nmtran_parser import NMTranControlStream, NMTranParser
from .parsing import (
    convert_dvs,
    parse_datainfo,
    parse_dataset,
    parse_description,
    parse_execution_steps,
    parse_initial_individual_estimates,
    parse_parameters,
    parse_statements,
    parse_value_type,
)
from .update import (
    abbr_translation,
    add_dummy_dv,
    create_name_map,
    update_ccontra,
    update_description,
    update_estimation,
    update_initial_individual_estimates,
    update_input,
    update_mixture,
    update_name_of_tables,
    update_random_variables,
    update_sizes,
    update_statements,
    update_thetas,
)


@dataclass(frozen=True)
class NONMEMModelInternals(ModelInternals):
    control_stream: NMTranControlStream
    old_name: str
    old_description: str
    old_execution_steps: ExecutionSteps
    old_observation_transformation: frozenmapping[Expr, Expr] | None
    old_parameters: Parameters
    old_random_variables: RandomVariables
    old_statements: Statements
    old_initial_individual_estimates: pd.DataFrame | None
    old_datainfo: DataInfo
    old_dependent_variables: frozenmapping[Expr, int]
    old_mixture: Distribution | None
    compartment_map: dict[str, int] | None
    name_map: dict[str, str]


def convert_model(model):
    """Convert any model into a NONMEM model."""
    if isinstance(model, Model):
        return model

    code = '$PROBLEM\n'
    code += (
        '$INPUT '
        + ' '.join(
            f'{column.name}=DROP' if column.drop else column.name for column in model.datainfo
        )
        + '\n'
    )
    code += '$DATA file.csv IGNORE=@\n'
    if model.statements.ode_system is None:
        code += '$PRED\nY=1\n'
    else:
        code += '$SUBROUTINES ADVAN1\n'
        code += '$PK\nK=1\n'
        code += '$ERROR\nY=1\n'
    nm_model = parse_model(
        code, dataset=model.dataset, missing_data_token=model.datainfo.missing_data_token
    )
    assert isinstance(nm_model, Model)
    nm_model._datainfo = model.datainfo
    nm_model._parameters = model.parameters
    nm_model._dataset = model.dataset
    nm_model._execution_steps = model.execution_steps
    nm_model._initial_individual_estimates = model.initial_individual_estimates
    new_obs_trans = frozenmapping({dv: dv for dv in model.dependent_variables})
    internals = nm_model.internals.replace(old_parameters=Parameters())
    nm_model = nm_model.replace(
        name=model.name,
        value_type=model.value_type,
        observation_transformation=new_obs_trans,
        dependent_variables=model.dependent_variables,
        random_variables=model.random_variables,
        statements=model.statements,
        description=model.description,
        internals=internals,
    )
    nm_model = nm_model.update_source()
    if model.statements.ode_system:
        nm_model = nm_model.replace(
            internals=nm_model.internals.replace(
                compartment_map={
                    name: i
                    for i, name in enumerate(model.statements.ode_system.compartment_names, start=1)
                }
            )
        )
    return nm_model


class Model(BaseModel):
    filename_extension = '.ctl'

    def __init__(
        self,
        internals: NONMEMModelInternals,
        **kwargs,
    ):
        super().__init__(
            **kwargs,
        )
        assert isinstance(internals, NONMEMModelInternals)
        self._internals = internals

    def update_source(self) -> Model:
        """Update the source.

        path - path to modelfile
        nofiles - Set to not write any files (i.e. dataset, phi input etc)
        """
        model = self

        if not model.random_variables.etas:
            omega = Parameter('DUMMYOMEGA', init=0, fix=True)
            eta = NormalDistribution.create('eta_dummy', 'iiv', 0, omega.symbol)
            statement = Assignment(Expr.symbol('DUMMYETA'), Expr.symbol(eta.names[0]))
            model = model.replace(
                statements=statement + model.statements,
                random_variables=model.random_variables + eta,
                parameters=Parameters.create(list(model.parameters) + [omega]),
            )

        control_stream = update_random_variables(
            model, model.internals.old_random_variables, model._random_variables
        )

        control_stream = update_thetas(
            model, control_stream, model.internals.old_parameters, model._parameters
        )

        model = model.replace(
            internals=model.internals.replace(
                old_parameters=model._parameters,
                old_random_variables=model._random_variables,
                control_stream=control_stream,
            )
        )

        # Parameters that needs to be renamed in statements
        trans = create_name_map(model)

        # RVs that need $ABBR (either has proper names or have been renumbered
        rv_trans = {}
        i = 1
        for dist in model._random_variables.etas:
            for name in dist.names:
                nonmem_pattern = re.match(r'ETA[_(]([0-9]+)\)*', name)
                if not nonmem_pattern or nonmem_pattern.group(1) != str(i):
                    rv_trans[name] = f'ETA({i})'
                i += 1

        if model._random_variables.etas.names != ('eta_dummy',):
            model, abbr_map = abbr_translation(model, rv_trans)
            trans = {key: value for key, value in trans.items() if key not in abbr_map.values()}

        trans = {Expr.symbol(key): Expr.symbol(value) for key, value in trans.items()}
        model, updated_dataset = update_statements(
            model, model.internals.old_statements, model._statements, trans
        )
        # model = update_dependent_variables(model, trans)

        cs = model.internals.control_stream

        if model.dataset is None:
            pass
        elif (
            updated_dataset
            or (model.datainfo.path is None and model.dataset is not None)
            or model.datainfo != model.internals.old_datainfo
            or model.datainfo.path != model.internals.old_datainfo.path
        ):
            data_record = control_stream.get_records('DATA')[0]
            label = model.datainfo.names[0]
            newdata = data_record.set_ignore_character_from_header(label)
            model = add_dummy_dv(model)
            keep_dataset = keep_original_dataset(model)
            cs = update_input(cs, model, keep_dataset)

            has_new_path = (
                model.datainfo.path and model.datainfo.path != model.internals.old_datainfo.path
            )
            if keep_dataset:
                if has_new_path:
                    newdata = update_data_filename(newdata, model.datainfo.path)
                else:
                    model = set_original_dataset_path(model)
                ignores = [op for op in model.datainfo.provenance if isinstance(op, Ignore)]
                newdata = newdata.update_filters(ignores)
            elif (
                model.datainfo.path is None
                or (model.datainfo.path is None and model.dataset is not None)
                or updated_dataset
            ):
                # Remove IGNORE/ACCEPT. Could do diff between old dataset and find simple
                # IGNOREs to add i.e. for filter out certain ID.
                newdata = newdata.remove_ignore().remove_accept()
                newdata = newdata.set_filename('DUMMYPATH')

            cs = cs.replace_records([data_record], [newdata])

        cs = update_sizes(cs, model)
        cs, new_statements = update_estimation(cs, model)
        cs = update_description(cs, model.internals.old_description, model.description)

        if model._name != model.internals.old_name:
            cs = update_name_of_tables(cs, model._name)

        if model._mixture != model.internals.old_mixture:
            cs = update_mixture(cs, model._mixture, trans)

        new_internals = model.internals.replace(
            control_stream=cs,
            old_description=model._description,
            old_execution_steps=model._execution_steps,
            old_datainfo=model._datainfo,
            old_statements=model._statements,
            old_mixture=model._mixture,
        )
        model = model.replace(internals=new_internals)

        if new_statements != model.statements:
            model = model.replace(statements=new_statements)
            model, updated_dataset = update_statements(
                model, model.internals.old_statements, model._statements, trans
            )

        if (
            model.initial_individual_estimates
            is not model.internals.old_initial_individual_estimates
        ):
            cs = update_initial_individual_estimates(model, path='DUMMYPATH', nofiles=True)
            model = model.replace(
                internals=model.internals.replace(
                    control_stream=cs,
                    old_initial_individual_estimates=model.initial_individual_estimates,
                )
            )

        return model

    def write_files(self, path=None, force=False):
        if path is not None:
            path = Path(path)
        model = self.update_source()

        etas_record = model.internals.control_stream.get_records('ETAS')
        if etas_record and str(etas_record[0].path) == 'DUMMYPATH':
            cs = update_initial_individual_estimates(model, path)
            model = model.replace(
                internals=model.internals.replace(
                    control_stream=cs,
                )
            )

        replace_dict = {}

        data_record = model.internals.control_stream.get_records('DATA')[0]
        datapath = model.datainfo.path
        if (data_record.filename == 'DUMMYPATH' or force) and (
            datapath is not None or model.dataset is not None
        ):
            if datapath is None:
                dir_path = Path(model.name + ".csv") if path is None else path.parent
                model = write_dataset(model, path=dir_path, force=force)
                datapath = model.datainfo.path
                assert datapath is not None
                replace_dict['datainfo'] = model.datainfo.replace(path=datapath)
            assert not datapath.exists() or datapath.is_file(), (
                f'input path change, but no file exists at target {datapath}'
            )
            filename = get_relative_dataset_path(
                datapath=model.datainfo.path, newpath=path, warn=True
            )
            newdata = data_record.set_filename(filename)
            internals = model.internals
            assert isinstance(internals, NONMEMModelInternals)
            newcs = internals.control_stream.replace_records([data_record], [newdata])
            internals = internals.replace(control_stream=newcs)

            if (
                len(model.execution_steps) > 0
                and isinstance(model.execution_steps[-1], EstimationStep)
                and model.execution_steps[-1].parameter_uncertainty_method == "EFIM"
            ):
                data_record = internals.control_stream.get_records('DATA', 1)[0]
                if data_record.filename == 'DUMMYPATH' or force:
                    newdata = data_record.set_filename(filename)
                    newcs = internals.control_stream.replace_records([data_record], [newdata])
                    internals = internals.replace(control_stream=newcs)
            replace_dict['internals'] = internals
            model = model.replace(**replace_dict)

        internals = model.internals
        assert isinstance(internals, NONMEMModelInternals)
        if model.observation_transformation != internals.old_observation_transformation:
            update_ccontra(model, path, force)

        return model

    @property
    def code(self):
        return str(self.internals.control_stream)

    def read_raw_dataset(self, parse_columns: tuple[str, ...] = ()):
        _, df = parse_dataset(
            self.datainfo, self.internals.control_stream, raw=True, parse_columns=parse_columns
        )
        return df

    @property
    def internals(self) -> NONMEMModelInternals:
        # NOTE: Overload for type hinting
        return self._internals


def parse_model(
    code: str,
    path: Path | None = None,
    dataset: pd.DataFrame | None = None,
    missing_data_token: str | None = None,
    **_,
):
    parser = NMTranParser()

    control_stream = parser.parse(code)
    di = parse_datainfo(control_stream, path)
    old_datainfo = di
    # FIXME: Temporary workaround remove when changing constructor
    # NOTE: Inputting the dataset is needed for IV models when using convert_model, since it needs to read the
    # RATE column to decide dosing, meaning it needs the dataset before parsing statements
    if dataset is not None:
        di = update_datainfo(di.replace(path=None), dataset)

    if missing_data_token is not None:
        di = di.replace(missing_data_token=missing_data_token)

    try:
        if di.path is not None:
            di, dataset = parse_dataset(di, control_stream, raw=False)
    except FileNotFoundError:
        pass

    return make_model(control_stream, di, old_datainfo, path, dataset)


def make_model(
    control_stream: NMTranControlStream,
    di: DataInfo,
    old_datainfo: DataInfo,
    path: Path | None,
    dataset: pd.DataFrame | None,
):
    if path is None:
        name = 'run1'
    else:
        name = path.stem

    statements, comp_map = parse_statements(di, dataset, control_stream)
    try:
        dvid_name = di.typeix['dvid'][0].name
    except IndexError:
        dvid_name = 'DVID'
    statements, dependent_variables, obs_trans = convert_dvs(statements, control_stream, dvid_name)

    parameters, rvs, name_map = parse_parameters(control_stream, statements, di)

    abbr_subs = {
        Expr.symbol(key): Expr.symbol(name_map[val])
        for key, val in control_stream.abbreviated.replace.items()
    }
    subs_map = {Expr.symbol(key): Expr.symbol(val) for key, val in name_map.items()} | abbr_subs
    # FIXME: Special case for DV synonym in $INPUT
    try:
        dv_symbol = di.dv_column.symbol
    except IndexError:
        pass
    else:
        if dv_symbol.name != "DV":
            subs_map[Expr.symbol("DV")] = dv_symbol
    statements = statements.subs(subs_map)

    # FIXME: Handle by creation of new model object
    if not rvs.validate_parameters(parameters.inits):
        nearest = rvs.nearest_valid_parameters(parameters.inits)
        parameters = parameters.set_initial_estimates(nearest)

    execution_steps = parse_execution_steps(control_stream, rvs)

    description = parse_description(control_stream)

    init_etas = parse_initial_individual_estimates(
        control_stream, name_map, None if path is None else path.parent
    )

    value_type = parse_value_type(control_stream, statements)

    di, dataset, statements = handle_case(di, dataset, statements)

    internals = NONMEMModelInternals(
        control_stream=control_stream,
        old_name=name,
        old_description=description,
        old_execution_steps=execution_steps,
        old_observation_transformation=obs_trans,
        old_parameters=parameters,
        old_random_variables=rvs,
        old_statements=statements,
        old_initial_individual_estimates=init_etas,
        old_datainfo=old_datainfo,
        old_dependent_variables=dependent_variables,
        old_mixture=None,
        compartment_map=comp_map,
        name_map=name_map,
    )

    return Model(
        name=name,
        parameters=parameters,
        random_variables=rvs,
        statements=statements,
        dataset=dataset,
        datainfo=di,
        dependent_variables=dependent_variables,
        observation_transformation=obs_trans,
        execution_steps=execution_steps,
        initial_individual_estimates=init_etas,
        value_type=value_type,
        description=description,
        internals=internals,
    )


def handle_case(datainfo, dataset, statements):
    # Handle mismatching case in datainfo and statements
    # Keep case if not mismatch (regardless of case)
    # Change to uppercase if mismatch
    used_symbols = statements.rhs_symbols - statements.lhs_symbols
    data_symbols = {Expr.symbol(name) for name in datainfo.names}
    statements_subs = {}
    datainfo_subs = {}
    for col in data_symbols:
        uc_col = Expr.symbol(col.name.upper())
        for used_symb in used_symbols:
            if used_symb == col:
                break
            uc_used_symb = Expr.symbol(used_symb.name.upper())
            if uc_used_symb == uc_col:
                if col != uc_col:
                    datainfo_subs[col] = uc_col
                if used_symb != uc_used_symb:
                    statements_subs[used_symb] = uc_used_symb
    if statements_subs:
        statements = statements.subs(statements_subs)
    if datainfo_subs:
        new_cols = []
        for column in datainfo:
            if Expr.symbol(column.name) in datainfo_subs:
                new_name = datainfo_subs[Expr.symbol(column.name)].name
                new_column = column.replace(name=new_name)
                new_cols.append(new_column)
            else:
                new_cols.append(column)
        datainfo = datainfo.replace(columns=new_cols)
        if dataset is not None:
            dataset.columns = datainfo.names
    return datainfo, dataset, statements


def keep_original_dataset(model):
    if len(model.datainfo.provenance) == 0 or not isinstance(
        model.datainfo.provenance[0], ReadDataset
    ):
        return False
    for op in model.datainfo.provenance:
        if isinstance(op, (AddRows, AddColumn)) or (
            isinstance(op, Ignore)
            and not op.expression.is_relational()  # & is not supported in $DATA update
        ):
            return False
    return True


def get_relative_dataset_path(datapath, newpath, warn=True):
    parent_path = Path.cwd() if newpath is None else newpath.parent
    try:
        filename = str(path_relative_to(parent_path, datapath))
    except ValueError:
        # NOTE: If parent path and datapath are in different drives absolute path
        # needs to be used
        filename = str(path_absolute(datapath))
        if warn:
            warnings.warn('Cannot resolve relative path, falling back to absolute path')
    return filename


def update_data_filename(newdata, path):
    filename = get_relative_dataset_path(datapath=path, newpath=None, warn=False)
    return newdata.set_filename(filename)


def set_original_dataset_path(model):
    read_op = model.datainfo.provenance[0]
    assert isinstance(read_op, ReadDataset)
    di = model.datainfo.replace(path=read_op.path)
    return model.replace(datainfo=di)
