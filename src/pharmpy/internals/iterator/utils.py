# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import Iterable


def all_equal(items: Iterable) -> bool:
    it = iter(items)
    try:
        first = next(it)
    except StopIteration:
        return True
    return all(x == first for x in it)
