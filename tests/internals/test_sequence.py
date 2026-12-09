# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest

from pharmpy.internals.sequence.lcs import merge_multi_diff_sequence


@pytest.mark.parametrize(
    'lists,correct',
    (
        ([["a", "b"], ["a", "b"]], [('a', [0, 1]), ('b', [0, 1])]),
        ([["a", "b"], ["b", "a"]], [('a', [0]), ('b', [0, 1]), ('a', [1])]),
        ([["a", "b"], ["a", "c"], ["b", "c"]], [('a', [0, 1]), ('b', [0, 2]), ('c', [1, 2])]),
        ([["a", "b"], ["a", "c"], ["b"]], [('a', [0, 1]), ('b', [0, 2]), ('c', [1])]),
        (
            [["a", "b", "c", "a"], ["a", "b", "c", "a"], ["a", "b", "d", "b"], ["a", "b", "d"]],
            [
                ('a', [0, 1, 2, 3]),
                ('b', [0, 1, 2, 3]),
                ('c', [0, 1]),
                ('a', [0, 1]),
                ('d', [2, 3]),
                ('b', [2]),
            ],
        ),
    ),
)
def test_merge_multi_diff_sequence(lists, correct):
    assert merge_multi_diff_sequence(lists) == correct
