# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from pharmpy.internals.iterator.utils import all_equal


@pytest.mark.parametrize(
    'array,correct',
    (
        (("a", "b", "c"), False),
        (("a", "a", "a"), True),
        ([], True),
        ((1, 1), True),
        ((1, 1, 1, 2), False),
    ),
)
def test_sort_alphanum(array, correct):
    assert all_equal(array) == correct
