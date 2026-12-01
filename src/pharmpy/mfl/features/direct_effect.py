# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

from pharmpy.internals.immutable import frozenmapping

from .mutex_feature import MutexFeature

DIRECT_EFFECT_TYPES = frozenset(('LINEAR', 'EMAX', 'SIGMOID', 'STEP', 'LOGLIN', 'EXP', 'NONE'))


class DirectEffect(MutexFeature):
    _COMPLEXITY_ORDER = frozenmapping(
        {'LINEAR': 0, 'EMAX': 1, 'SIGMOID': 2, 'STEP': 3, 'LOGLIN': 4, 'EXP': 5, 'NONE': 6}
    )

    @classmethod
    def create(cls, type: str) -> DirectEffect:
        type = cls._canonicalize_type(type, DIRECT_EFFECT_TYPES)
        return cls(type=type)

    def get_complexity(self) -> int:
        return self._COMPLEXITY_ORDER[self.type]
