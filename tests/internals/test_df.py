# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from pharmpy.deps import numpy as np
from pharmpy.deps import pandas as pd
from pharmpy.internals.df import (
    canonicalize_dataframe_for_hashing,
    pandas_from_dict,
    pandas_to_dict,
)


@pytest.mark.parametrize(
    'obj',
    [
        pd.DataFrame({'DV': [1.0, 2.0]}),
        pd.Series(
            [1, 2, 3, 4, 5],
            name="MYSER",
            index=pd.Index([4, 8, 16, 32, 64], dtype='int32', name="MYIND"),
        ),
        pd.DataFrame(
            {"metric": [10.5, 20.3]},
            index=pd.MultiIndex.from_arrays(
                [
                    np.array([1.1, 2.2], dtype="float64"),
                    np.array([100, 200], dtype="int32"),
                ],
                names=["float_level", "int_level"],
            ),
        ),
        pd.Series(
            [100, 200],
            index=pd.MultiIndex.from_arrays(
                [
                    np.array([0.5, 1.5], dtype="float64"),
                    np.array([10, 20], dtype="int64"),
                ],
                names=["float_lvl", "int_lvl"],
            ),
            name="my_series",
        ),
        pd.Series([float("inf")], name="ABC"),
    ],
)
def test_round_trip(obj):
    d = pandas_to_dict(obj)
    out_obj = pandas_from_dict(d)
    if isinstance(obj, pd.DataFrame):
        func = assert_frame_equal
    else:
        func = assert_series_equal
    func(out_obj, obj, check_exact=True)


@pytest.mark.parametrize(
    'tp_in,a_in,tp_out,a_out',
    [
        ('int8', (-128, 2, 127), 'float64', (-128.0, 2.0, 127.0)),
        ('uint8', (2, 3, 255), 'float64', (2.0, 3.0, 255.0)),
        ('int16', (-32768, 0, 1, 32767), 'float64', (-32768.0, 0.0, 1.0, 32767.0)),
        ('uint16', (0, 56, 65535), 'float64', (0.0, 56.0, 65535.0)),
        (
            'int32',
            (-2147483648, 2147483647, 0, -1),
            'float64',
            (-2147483648.0, 2147483647.0, 0.0, -1.0),
        ),
        ('uint32', (0, 4294967295), 'float64', (0.0, 4294967295.0)),
        ('int64', (-1, 0, 1), 'float64', (-1.0, 0, 1.0)),
        ('int64', (2**53 + 1,), 'int64', (2**53 + 1,)),
        ('int64', (-(2**53) - 1,), 'int64', (-(2**53) - 1,)),
        ('int64', (-(2**53),), 'float64', (float(-(2**53)),)),
        ('uint64', (0, 1, 2), 'float64', (0, 1.0, 2.0)),
        ('uint64', (2**53 + 1,), 'int64', (2**53 + 1,)),
        ('uint64', (2**53,), 'float64', (float(2**53),)),
        ('uint64', (2**63 - 1,), 'int64', (2**63 - 1,)),
        ('uint64', (2**63,), 'uint64', (2**63,)),
        ('uint64', (2**64 - 1,), 'uint64', (2**64 - 1,)),
        ('float16', (1.5, 2.25, -1.0), 'float64', (1.5, 2.25, -1.0)),
        ('float32', (1.5, 2.25, -1.0), 'float64', (1.5, 2.25, -1.0)),
        ('float64', (1.5, 2.25, -1.0), 'float64', (1.5, 2.25, -1.0)),
    ],
)
def test_canonicalize_dataframe_for_hashing(tp_in, a_in, tp_out, a_out):
    df = pd.DataFrame({'col': a_in}, dtype=tp_in)
    df2 = canonicalize_dataframe_for_hashing(df)
    correct = pd.DataFrame({'col': a_out}, dtype=tp_out)
    pd.testing.assert_frame_equal(df2, correct, check_dtype=True, check_exact=True)
